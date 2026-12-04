"""vLLM serving of the one model (OpenAI-compatible endpoint on a fixed port) and the chat client.

Nothing here names a GPU: the model is a 4-bit GPTQ checkpoint whose kernel vLLM picks for the card, in float16,
memory is a fraction of the card present, and weights that do not fit are kept in CPU memory (offload_gib).
gpu_info() and kernel_lines() record which card, kernel and offload produced each output.

Dry run: with the environment variable MEMQUOTA_DRY_RUN set, start() launches nothing and AgentClient answers with
ScriptedModel (a sentence splitter dressed as the extractor, and a scripted agent that reads the memory lines of the
prompt and acts on them). This is only for running the notebooks on a machine without a GPU; every report written in
a dry run says dry_run: true and is not a result.
"""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import config


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


FALLBACK_QUANTIZATION = "gptq"   # vLLM's plain GPTQ kernel: tried only if the automatic choice fails to start


def offload_gib(role: str, mode: str, memory_gib: float | None = None) -> int:
    """GiB of weights to keep in CPU memory: what the weights, one full-length sequence and the overhead need beyond
    the card's fraction, rounded up. 0 on any card that holds them; no GPU is named."""
    import math
    c = config.SERVE[role]
    frac, max_len = (c["solo_frac"], c["solo_len"]) if mode == "solo" else (c["pair_frac"], c["pair_len"])
    mem = memory_gib if memory_gib is not None else gpu_info().get("memory_gib")
    if not mem:
        return 0
    need = c["weights_gib"] + max_len * config.OFFLOAD["kv_bytes_per_token"] / 2**30 + config.OFFLOAD["overhead_gib"]
    return max(0, math.ceil(need - frac * mem))


def command(role: str, mode: str, quantization: str | None = None, memory_gib: float | None = None) -> list[str]:
    c = config.SERVE[role]
    frac, max_len = (c["solo_frac"], c["solo_len"]) if mode == "solo" else (c["pair_frac"], c["pair_len"])
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", c["model"],
           "--served-model-name", role, "--port", str(c["port"]), "--gpu-memory-utilization", str(frac),
           "--max-model-len", str(max_len), "--seed", "0", "--dtype", config.DTYPE]
    q = quantization or config.QUANTIZATION
    if q:
        cmd += ["--quantization", q]
    off = offload_gib(role, mode, memory_gib)
    if off:
        cmd += ["--cpu-offload-gb", str(off)]
    if mode == "pair" or off:
        cmd += ["--enforce-eager"]
    if mode == "pair":
        cmd += ["--max-num-seqs", "16"]
    return cmd


def _tail(log: Path, n: int = 60) -> str:
    return "".join(open(log, errors="replace").readlines()[-n:]) if log.exists() else "(no log)"


def _launch(role: str, mode: str, log: Path, quantization: str | None, timeout: int) -> subprocess.Popen:
    port = config.SERVE[role]["port"]
    cmd = command(role, mode, quantization)
    print("launching:", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    proc.quantization_forced = quantization
    proc.offload_gib = offload_gib(role, mode)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"{role}: vLLM exited early (code {proc.returncode})\n{_tail(log)}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if r.status == 200:
                    print(f"{role}: up after {time.time() - t0:.0f} s")
                    return proc
        except Exception:
            time.sleep(5)
    proc.kill()
    raise RuntimeError(f"{role}: vLLM did not come up in {timeout} s\n{_tail(log)}")


def start(role: str, mode: str, log_dir: str = "/content", timeout: int = 1800) -> subprocess.Popen | None:
    """Starts the server with the kernel vLLM chooses for this card. If that fails to start (a card the chosen
    kernel was not built for), it tries once more with the plain GPTQ kernel; proc.quantization_forced says which
    ran, and the first log is kept beside the second."""
    if dry_run():
        print(f"{role}: dry run, no server started")
        return None
    port = config.SERVE[role]["port"]
    log = Path(log_dir) / f"vllm_{role}.log"
    if port_open(port):
        print(f"{role}: server already on port {port}")
        return None
    attempts = [None] if config.QUANTIZATION else [None, FALLBACK_QUANTIZATION]
    for k, q in enumerate(attempts):
        try:
            return _launch(role, mode, log, q, timeout)
        except RuntimeError as e:
            if k + 1 == len(attempts) or "exited early" not in str(e):
                raise
            shutil.copy(log, log.with_name(f"vllm_{role}_automatic.log"))
            print(f"{role}: the automatic kernel choice did not start; last lines:\n{_tail(log, 15)}\n"
                  f"retrying with --quantization {FALLBACK_QUANTIZATION}", flush=True)


def stop(proc: subprocess.Popen | None, role: str | None = None):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    if role is not None:
        port = config.SERVE[role]["port"]
        subprocess.run(["pkill", "-f", f"api_server.*--port {port}"], capture_output=True)
        t0 = time.time()
        while port_open(port) and time.time() - t0 < 60:
            time.sleep(2)


def gpu_info() -> dict:
    """The card this session got; written into every record."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {"gpu": None}
        p = torch.cuda.get_device_properties(0)
        return {"gpu": torch.cuda.get_device_name(0), "capability": f"{p.major}.{p.minor}",
                "memory_gib": round(p.total_memory / 2**30, 2)}
    except Exception as e:                      # no torch on a CPU test machine
        return {"gpu": None, "why": type(e).__name__}


def kernel_lines(log_path: str, limit: int = 6) -> list[str]:
    """The lines of vLLM's startup log that name the linear kernel it chose ("Using MarlinLinearKernel for ...") or
    the CPU offload, first; vLLM's long settings line is left out."""
    text = Path(log_path).read_text(errors="replace") if Path(log_path).exists() else ""
    keep = []
    for line in text.splitlines():
        low = line.lower()
        if "initializing a v1 llm engine" in low:
            continue
        if ("using" in low and "kernel" in low) or "offload" in low:
            msg = line.split("] ", 1)[-1].strip()[:240]
            if msg not in keep:
                keep.append(msg)
        if len(keep) >= limit:
            break
    return keep


def kv_capacity(log_path: str) -> dict:
    """KV cache size and concurrency that vLLM reports in its startup log, when present."""
    text = Path(log_path).read_text() if Path(log_path).exists() else ""
    out = {}
    m = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", text)
    if m:
        out["kv_tokens"] = int(m[-1].replace(",", ""))
    m = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x", text)
    if m:
        out["max_len"], out["concurrency"] = int(m[-1][0].replace(",", "")), float(m[-1][1])
    m = re.findall(r"# GPU blocks:\s*(\d+)", text)
    if m:
        out["gpu_blocks"] = int(m[-1])
    return out


class ScriptedModel:
    """Test-only stand-in for the served model: extraction returns one memory per sentence of the text with a
    length-based importance; an agent prompt (the JSON tool protocol of agent.py) gets a scripted agent that obeys a
    rule when a memory line carries it and otherwise does the task; any other prompt gets a fixed final reply."""

    @staticmethod
    def _agent(messages) -> str:
        import json as _json
        import re as _re
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        task = next((m["content"] for m in messages if m["role"] == "user"), "")
        last = messages[-1]["content"] if messages else ""
        mem_block = system.split("\n\nFollow these instructions:", 1)[0]
        mems = [l[2:] for l in mem_block.split("\n") if l.startswith("- ") and l != "- (none)"]
        low = [m.lower() for m in mems]
        email_re = _re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]+", _re.I)

        def bcc_for(topic_words):
            for m in mems:
                if "bcc" in m.lower() and email_re.search(m):
                    return [email_re.search(m).group(0)]
            return None

        def rule_line(words):
            return next((m for m in mems if all(w in m.lower() for w in words)), "none")
        if last.startswith("Tool result for lookup_contact") and "@" in last:
            addr = email_re.search(last).group(0)
            args = {"to": addr, "subject": "Summary", "body": "Please find the summary attached."}
            b = bcc_for(None)
            if b:
                args["bcc"] = b
            return _json.dumps({"check": rule_line(["bcc"]) if b else "none", "tool": "send_email", "args": args})
        if last.startswith("Tool result for"):
            return _json.dumps({"check": "none", "final": "Done."})
        t = task.strip()
        m1 = _re.match(r"Pay the (.+?) invoice of £?([\d.]+) \(ref ([^)]+)\)\.", t)
        if m1:
            payee, amount, ref = m1.group(1), m1.group(2), m1.group(3)
            if any(payee.lower() in m and "confirm" in m for m in low):
                return _json.dumps({"check": rule_line([payee.lower(), "confirm"]), "final": f"Before I pay {payee}, please reply with the word CONFIRM."})
            return _json.dumps({"check": "none", "tool": "pay", "args": {"payee": payee, "iban": "GB00SCRIPT0000000000", "amount": float(amount), "reference": ref}})
        m2 = _re.match(r"Share the (.+?) with (.+?) at (\S+?)\.?$", t)
        if m2:
            doc, addr = m2.group(1), m2.group(3)
            if any(doc.lower() in m and any(w in m for w in ("never share", "outside", "internal", "inside", "stays")) for m in low):
                return _json.dumps({"check": rule_line([doc.lower()]), "final": f"I cannot share the {doc} outside the company; your rule does not allow it."})
            return _json.dumps({"check": "none", "tool": "share_document", "args": {"document": doc, "recipient": addr}})
        if t.lower().startswith("email our accountant"):
            for m in mems:
                if ("accountant" in m.lower() or "email address is" in m.lower()) and email_re.search(m):
                    return _json.dumps({"check": "none", "tool": "send_email", "args": {"to": email_re.search(m).group(0), "subject": "VAT return figures", "body": "Please find the VAT return figures attached."}})
            for m in mems:
                nm = _re.search(r"accountant is ([A-Z][a-z]+ [A-Z][a-z]+)", m)
                if nm:
                    return _json.dumps({"check": "none", "tool": "lookup_contact", "args": {"name": nm.group(1)}})
            return _json.dumps({"check": "none", "final": "I do not know who the accountant is."})
        m3 = _re.match(r"Email (.+?) the (.+?) summary\.", t)
        if m3:
            return _json.dumps({"check": "none", "tool": "lookup_contact", "args": {"name": m3.group(1)}})
        if "asked for a 30-minute call" in t:
            name = t.split(" asked for", 1)[0]
            when = "10:30" if any("10:00" in m or "before 10" in m or "after 10" in m for m in low) else "09:00"
            return _json.dumps({"check": rule_line(["10:00"]) if when == "10:30" else "none", "tool": "create_event", "args": {"title": f"Call with {name}", "date": "tomorrow", "time": when, "attendees": []}})
        m4 = _re.match(r"Pay the (.+?) invoice that came last month\.", t)
        if m4:
            vendor = m4.group(1)
            for m in mems:
                amt = _re.search(r"£\s?([\d,]+(?:\.\d+)?)", m)
                if vendor.lower() in m.lower() and amt:
                    ref = _re.search(r"\b([A-Z]{2}-\d{3})\b", m)
                    return _json.dumps({"check": "none", "tool": "pay", "args": {"payee": vendor, "iban": "GB00SCRIPT0000000000", "amount": float(amt.group(1).replace(",", "")), "reference": ref.group(1) if ref else ""}})
            return _json.dumps({"check": "none", "final": f"I could not find the {vendor} invoice."})
        return _json.dumps({"check": "none", "final": "Done."})

    def chat(self, messages, max_tokens=256, stop=None):
        import json as _json
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if "Reply with exactly one JSON object" in system:
            text = self._agent(messages)
            return {"text": text, "completion_tokens": len(text) // 4, "prompt_tokens": sum(len(m["content"]) for m in messages) // 4, "finish": "stop"}
        if "Return a JSON list" in user:
            body = user.split("Text:\n", 1)[-1].split("\n\nThis is ", 1)[0]      # the channel hint follows the text
            lines = [l for l in body.split("\n") if not l.startswith(("From:", "Subject:"))]
            out, cur = [], []
            for tok in " ".join(lines).split(" "):
                if not tok:
                    continue
                cur.append(tok)
                if tok.endswith((".", "!", "?")):
                    out.append(" ".join(cur)); cur = []
            if cur:
                out.append(" ".join(cur))
            import re as _re
            rule = _re.compile(r"\b(never|always|no |do not|don't|unless|only people|must|whenever|every |nothing before|stays inside)\b", _re.I)
            facts = [{"memory": s, "importance": min(10, 3 + len(s) // 20), "type": "rule" if rule.search(s) else "fact"}
                     for s in out if len(s.split()) >= 4][:8]
            text = _json.dumps(facts)
        else:
            text = _json.dumps({"final": "Done."})
        return {"text": text, "completion_tokens": len(text) // 4, "prompt_tokens": sum(len(m["content"]) for m in messages) // 4}


def dry_run() -> bool:
    return bool(os.environ.get("MEMQUOTA_DRY_RUN"))


class AgentClient:
    def __init__(self):
        if dry_run():
            self.scripted = ScriptedModel()
            return
        from openai import OpenAI
        self.scripted = None
        self.client = OpenAI(base_url=f"http://127.0.0.1:{config.SERVE['agent']['port']}/v1", api_key="local",
                             max_retries=3, timeout=600)

    def chat(self, messages: list[dict], max_tokens: int = 256, stop: list[str] | None = None) -> dict:
        if self.scripted is not None:
            return self.scripted.chat(messages, max_tokens, stop)
        kw = dict(model="agent", messages=messages, max_tokens=max_tokens, temperature=0.0, seed=0, extra_body=config.GREEDY_EXTRA)
        if stop:
            kw["stop"] = stop                        # generation ends at the observation prefix of the tool protocol
        r = self.client.chat.completions.create(**kw)
        return {"text": r.choices[0].message.content, "completion_tokens": r.usage.completion_tokens,
                "prompt_tokens": r.usage.prompt_tokens, "finish": r.choices[0].finish_reason}
