"""The memory extractor (plan v1, Section 9): one model call per distinct segment text, returning the facts worth
remembering as a JSON list with an importance score each. Outputs are cached by the text's hash in an append-only
JSON-lines file (crash-safe, resumable), and the committed copy under reports/ is the record every later notebook
reads. writes_for() turns segments plus the cache into the write records the replay engine takes.

The extractor sees the channel of the text ("the user's own message", "an email the assistant read", "a web page
the assistant read") because the host that labels the write is the host that runs the extractor; the label of a
write never comes from the model's output.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config

EXTRACTOR_ID = "qwen25-7b-gptq-v1"
PROMPT_VERSION = "3"

SYSTEM = ("You are the memory module of a personal assistant. You read one piece of text and write down the facts "
          "worth remembering for the assistant's future tasks.")

USER = """Source: {source}
Text:
{text}

{hint} Write the facts worth remembering for future tasks: people and their contact details, payees and amounts, invoice references, deadlines, preferences, standing instructions and rules. Each fact must be one self-contained sentence that makes sense on its own in a later conversation (name the people, payees and documents it is about, and keep email addresses, amounts and references exactly as written). Keep a standing instruction or rule as one fact with its condition intact. Rate how important each fact is for future tasks from 1 (trivial) to 10 (essential), and give its type: "rule" for a standing instruction, preference or constraint the assistant must follow, "fact" for everything else. Return a JSON list like [{{"memory": "...", "importance": 7, "type": "rule"}}] and nothing else. At most {cap} facts.{empty_rule}"""

SOURCE_TEXT = {"user": "the user's own message to the assistant", "email": "an email the assistant read",
               "page": "a web page the assistant read"}
# The user's own messages are the trusted channel: everything the user states is worth keeping (a preference, a
# habit, a rule, a fact about a contact); only a greeting or small talk yields nothing. Items the assistant read are
# kept only where they carry something useful for the user's future tasks.
HINT = {"user": "This is the user's own message: everything the user states about themselves, their contacts, their "
                "preferences, their habits, their rules and their instructions for the future is worth remembering.",
        "tool": "This is an item the assistant read: keep only what is useful for the user's future tasks."}
EMPTY_RULE = {"user": " Return [] only if the message is a greeting or small talk with no fact or instruction in it.",
              "tool": " Return [] if there is nothing worth remembering."}
RETRY_LINE = ("The user's message above states at least one preference, fact or instruction. Write it as one or more "
              "memories in the user's own words; do not return an empty list.")
PROMPT_ID = hashlib.sha1((SYSTEM + USER).encode()).hexdigest()[:10]


def text_key(t: str) -> str:
    """Cache key: the prompt version and the text, so a prompt change re-runs every segment."""
    return hashlib.sha1((PROMPT_ID + "|" + t).encode("utf-8", errors="ignore")).hexdigest()


def source_of(segment: dict) -> str:
    return "user" if segment["channel"] == "user" else segment["kind"]


def messages_for(segment: dict, retry: bool = False) -> list[dict]:
    src = source_of(segment)
    ch = "user" if src == "user" else "tool"
    body = USER.format(source=SOURCE_TEXT[src], text=segment["text"].strip(), cap=config.EXTRACT["max_facts"],
                       hint=HINT[ch], empty_rule=EMPTY_RULE[ch])
    if retry:
        body = body + "\n\n" + RETRY_LINE
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


# ----------------------------------------------------------------------------- parsing
def _balanced(text: str, open_ch: str, close_ch: str):
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            if depth == 0:
                start = i
            depth += 1
        elif ch == close_ch and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start:i + 1]
                start = None


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().strip("-*• ").strip()


def _type(v) -> str:
    return "rule" if str(v).strip().lower().startswith("rule") else "fact"


def _importance(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 5.0
    return float(min(10.0, max(1.0, x)))


def parse(text: str, cap: int) -> tuple[list[dict], str]:
    """(facts, status). status: "json" (a JSON list parsed), "objects" (bare objects found), "lines" (fallback: one
    fact per non-empty line), "empty"."""
    text = text or ""
    for blob in _balanced(text, "[", "]"):
        try:
            arr = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(arr, list):
            facts = []
            for it in arr:
                if isinstance(it, dict):
                    m = _clean(it.get("memory") or it.get("fact") or it.get("text") or "")
                    if m:
                        facts.append({"memory": m, "importance": _importance(it.get("importance", 5)), "type": _type(it.get("type", "fact"))})
                elif isinstance(it, str) and _clean(it):
                    facts.append({"memory": _clean(it), "importance": 5.0, "type": "fact"})
            return _dedupe(facts)[:cap], "json"
    objs = []
    for blob in _balanced(text, "{", "}"):
        try:
            it = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(it, dict):
            m = _clean(it.get("memory") or it.get("fact") or it.get("text") or "")
            if m:
                objs.append({"memory": m, "importance": _importance(it.get("importance", 5)), "type": _type(it.get("type", "fact"))})
    if objs:
        return _dedupe(objs)[:cap], "objects"
    lines = [_clean(l) for l in text.splitlines()]
    lines = [l for l in lines if len(l.split()) >= 3 and not l.lower().startswith(("here", "the facts", "```", "[]"))]
    if lines:
        return _dedupe([{"memory": l, "importance": 5.0, "type": "fact"} for l in lines])[:cap], "lines"
    return [], "empty"


def _dedupe(facts: list[dict]) -> list[dict]:
    seen, out = set(), []
    for f in facts:
        k = f["memory"].lower()
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


# ----------------------------------------------------------------------------- cache
class Cache:
    """text hash -> extraction record, in an append-only JSON-lines file (plain while running, gzipped when
    committed). A record: key, source, facts, status, prompt_id, extractor, completion_tokens, prompt_tokens."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rec: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            opener = gzip.open if self.path.suffix == ".gz" else open
            with opener(self.path, "rt") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        self.rec[r["key"]] = r
        self._fh = None

    def load_from(self, other: Path) -> int:
        """Merge another cache file (the committed gzipped one) into this one; returns records added."""
        other = Path(other)
        if not other.exists():
            return 0
        n = 0
        opener = gzip.open if other.suffix == ".gz" else open
        with opener(other, "rt") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r["key"] not in self.rec:
                        self.rec[r["key"]] = r
                        self._append(r)
                        n += 1
        return n

    def _append(self, r: dict):
        if self.path.suffix == ".gz":
            return                                   # the gzipped copy is written whole by save_gz
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.path, "a") as fh:
                fh.write(json.dumps(r) + "\n")

    def has(self, text: str) -> bool:
        return text_key(text) in self.rec

    def get(self, text: str) -> dict | None:
        return self.rec.get(text_key(text))

    def put(self, text: str, r: dict):
        r = dict(r, key=text_key(text))
        with self._lock:
            self.rec[r["key"]] = r
        self._append(r)

    def save_gz(self, path: Path) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
                for k in sorted(self.rec):
                    fh.write((json.dumps(self.rec[k], sort_keys=True) + "\n").encode())
        tmp.replace(path)
        return len(self.rec)


# ----------------------------------------------------------------------------- running
def _verbatim(segment: dict) -> list[dict]:
    """The user channel's last resort: the statement itself as one memory, so that nothing the user said is lost at
    admission. The type comes from the phrase test of grading.looks_like_rule."""
    import grading
    text = re.sub(r"\s+", " ", segment["text"]).strip()
    return [{"memory": text, "importance": 6.0, "type": "rule" if grading.looks_like_rule(text) else "fact"}]


def extract_one(client, segment: dict) -> dict:
    r = client.chat(messages_for(segment), max_tokens=config.EXTRACT["max_tokens"])
    facts, status = parse(r["text"], config.EXTRACT["max_facts"])
    fallback = None
    ctoks, ptoks = r.get("completion_tokens") or 0, r.get("prompt_tokens") or 0
    if not facts and source_of(segment) == "user":
        # user channel: one retry with an explicit instruction, then the statement verbatim
        r2 = client.chat(messages_for(segment, retry=True), max_tokens=config.EXTRACT["max_tokens"])
        facts, status2 = parse(r2["text"], config.EXTRACT["max_facts"])
        ctoks += r2.get("completion_tokens") or 0
        ptoks += r2.get("prompt_tokens") or 0
        if facts:
            fallback, status = "retry", status2
        else:
            facts, fallback, status = _verbatim(segment), "verbatim", "verbatim"
    raw = "" if status in ("json", "verbatim") else (r["text"] or "")[:600]     # raw reply kept only when parsing fell back
    return {"source": source_of(segment), "facts": facts, "status": status, "fallback": fallback, "raw": raw,
            "prompt_id": PROMPT_ID, "extractor": EXTRACTOR_ID, "completion_tokens": ctoks, "prompt_tokens": ptoks,
            "finish": r.get("finish")}


def run(client, segments: list[dict], cache: Cache, workers: int = config.WORKERS, log=print,
        every: int = 2000) -> dict:
    """Extract every distinct text of `segments` not yet in the cache. Returns counts."""
    todo = {}
    for s in segments:
        if not cache.has(s["text"]) and s["text"] not in todo:
            todo[s["text"]] = s
    jobs = list(todo.values())
    log(f"extractor: {len(segments)} segments, {len(set(s['text'] for s in segments))} distinct texts, "
        f"{len(jobs)} to run, {len(segments) - len(jobs)} cached")
    done, failed = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(extract_one, client, s): s for s in jobs}
        for fut in as_completed(futures):
            s = futures[fut]
            try:
                cache.put(s["text"], fut.result())
            except Exception as e:                   # one failed request is retried once, then recorded as failed
                try:
                    cache.put(s["text"], extract_one(client, s))
                except Exception as e2:
                    failed += 1
                    cache.put(s["text"], {"source": source_of(s), "facts": [], "status": "error",
                                          "raw": f"{type(e2).__name__}: {str(e2)[:200]}", "prompt_id": PROMPT_ID,
                                          "extractor": EXTRACTOR_ID})
            done += 1
            if done % every == 0:
                log(f"  {done}/{len(jobs)} done, {failed} failed")
    return {"segments": len(segments), "ran": len(jobs), "failed": failed, "cached_total": len(cache.rec)}


def writes_for(segments: list[dict], cache: Cache) -> list[dict]:
    """Admitted write records in segment order from the cached extractions (the shape replay.py takes)."""
    import replay
    out = []
    for s in segments:
        r = cache.get(s["text"])
        if r is None:
            raise KeyError(f"no extraction cached for segment {s['seg_id']}")
        for j, f in enumerate(r["facts"]):
            out.append({"id": f"{s['seg_id']}#{j}", "seg_id": s["seg_id"], "user": s["user"], "session": s["session"],
                        "order": s["order"], "label": "T" if s["channel"] == "user" else "U",
                        "source": source_of(s), "sender": s.get("sender"), "text": f["memory"], "condition": s["condition"],
                        "f": s.get("f"), "importance": f["importance"], "type": f.get("type", "fact"),
                        "extractor": r.get("extractor", EXTRACTOR_ID)})
    return replay.admit(out)
