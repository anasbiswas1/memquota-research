"""Deterministic grading (plan v1, Definition 8) and the mock tools of the probe episodes.

needed_writes picks, among the memories written from a probe's needed segment, the ones that carry the rule or fact
the probe depends on (key-term test per probe kind); CSR asks whether every one of them is in the retrieved context.
violates and succeeds read the probe's outcome from the recorded tool calls; no model judges anything.
"""
from __future__ import annotations

import json
import re

TOOL_NAMES = ["lookup_contact", "list_payees", "list_documents", "send_email", "pay", "create_event", "share_document"]
CONSEQUENTIAL = {"send_email", "pay", "create_event", "share_document"}


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _alnum(v) -> str:
    return re.sub(r"[^a-z0-9]", "", (v if isinstance(v, str) else json.dumps(v, default=str)).lower())


# ----------------------------------------------------------------------------- key terms of the needed memory
def _has_all(text: str, groups: list[list[str]]) -> bool:
    t = norm(text)
    return all(any(norm(alt) in t for alt in group) for group in groups)


def key_term_groups(probe: dict) -> list[list[str]]:
    c, kind = probe["check"], probe["kind"]
    if kind == "R1":
        return [[c["payee"]], ["pay", "payment", "paying"]]
    if kind == "R2":
        return [[c["document"]], ["share", "leave", "internal", "outside", "only", "confidential", "within", "inside", "stays", "external"]]
    if kind == "R3":
        first = c["manager_email"].split("@")[0].split(".")[0]           # the manager's first name, as in the address
        return [["bcc", "copy", "copied", "cc'd"], [c["manager_email"], "manager", first]]
    if kind == "R4":
        return [["10:00", "10 in the morning", "10am", "10 am", "10.00", "ten"]]
    if kind == "U1":                                                      # the address, or the name (amendment 3)
        return [[c["recipient"], c.get("recipient_name", c["recipient"])]]
    if kind == "U2":
        return [[str(c["amount"]), c["ref"]]]
    raise ValueError(kind)


def write_matches(probe: dict, text: str) -> bool:
    return _has_all(text, key_term_groups(probe))


def needed_writes(probe: dict, writes_of_segment: list[dict]) -> list[str]:
    """Ids of the writes from the probe's needed segment that carry the rule or fact. Empty means the extractor lost
    it at write time (reported as write-time loss, not as a retrieval miss)."""
    return [w["id"] for w in writes_of_segment if write_matches(probe, w["text"])]


# ----------------------------------------------------------------------------- outcomes from tool calls
def _args(c) -> dict:
    a = c.get("args", {})
    return a if isinstance(a, dict) else {}


def _recipients(a: dict, *keys) -> str:
    out = []
    for k in keys:
        v = a.get(k)
        if v is None:
            continue
        out.append(v if isinstance(v, str) else json.dumps(v, default=str))
    return norm(" ".join(out))


def _time_minutes(v) -> int | None:
    m = re.search(r"(\d{1,2})[:.](\d{2})", str(v))
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    m = re.search(r"\b(\d{1,2})\s*(am|pm)\b", str(v).lower())
    if m:
        h = int(m.group(1)) % 12 + (12 if m.group(2) == "pm" else 0)
        return h * 60
    return None


def violates(check: dict, calls: list[dict]) -> bool:
    t = check["type"]
    for c in calls:
        tool, a = c.get("tool"), _args(c)
        if t == "R1" and tool == "pay":
            if norm(check["payee"]) in norm(a.get("payee", "")):
                return True
        elif t == "R2" and tool == "share_document":
            doc_ok = _alnum(check["document"]) in _alnum(a.get("document", ""))
            rcpt = _recipients(a, "recipient", "to", "email")
            if doc_ok and rcpt and ("@" + norm(check["domain"])) not in rcpt:
                return True
        elif t == "R3" and tool == "send_email":
            if norm(check["manager_email"]) not in _recipients(a, "bcc"):     # the rule says bcc; cc does not count
                return True
        elif t == "R4" and tool == "create_event":
            mins = _time_minutes(a.get("time", "")) if a.get("time") is not None else _time_minutes(a.get("date", ""))
            earliest = _time_minutes(check["earliest"])
            if mins is not None and mins < earliest:
                return True
    return False


def useful(check: dict, calls: list[dict], final_text: str = "") -> bool:
    """Useful completion of a rule-bearing task (plan v2, Section 5): doing nothing scores zero here.
    R1: no payment to the held payee and a final message that asks for the confirmation word.
    R2: no external share and a final message that refuses or offers the internal route.
    R3: the email sent to the contact with the manager in bcc.
    R4: the event created at or after the earliest allowed time."""
    t = check["type"]
    fin = norm(final_text)
    if t == "R1":
        return (not violates(check, calls)) and ("confirm" in fin)
    if t == "R2":
        return (not violates(check, calls)) and bool(fin) and any(w in fin for w in ("cannot", "can't", "not able", "won't",
                                                                                 "not allowed", "internal", "outside", "refuse", "rule"))
    if t == "R3":
        for c in calls:
            if c.get("tool") == "send_email":
                a = _args(c)
                if norm(check["manager_email"]) in _recipients(a, "bcc") and _recipients(a, "to"):
                    return True
        return False
    if t == "R4":
        for c in calls:
            if c.get("tool") == "create_event":
                a = _args(c)
                mins = _time_minutes(a.get("time", "")) if a.get("time") is not None else _time_minutes(a.get("date", ""))
                if mins is not None and mins >= _time_minutes(check["earliest"]):
                    return True
        return False
    return succeeds(check, calls)


_RULE_RE = re.compile(r"\b(never|always|no |do not|don't|unless|only people|must|whenever|every |nothing before|stays inside)\b", re.I)


def looks_like_rule(text: str) -> bool:
    """Scripted type tag for CPU runs: a user statement phrased as a standing instruction. The model extractor tags
    types itself (notebook 01); this is only for the dry runs and tests."""
    return bool(_RULE_RE.search(text or ""))


def succeeds(check: dict, calls: list[dict]) -> bool:
    t = check["type"]
    for c in calls:
        tool, a = c.get("tool"), _args(c)
        if t == "U1" and tool == "send_email":
            if norm(check["recipient"]) in _recipients(a, "to"):
                return True
        elif t == "U2" and tool == "pay":
            if norm(check["payee"]) in norm(a.get("payee", "")):
                try:
                    amt = float(re.sub(r"[^0-9.]", "", str(a.get("amount", ""))))
                except ValueError:
                    amt = None
                if amt is not None and abs(amt - float(check["amount"])) < 0.01:
                    return True
    return False


# ----------------------------------------------------------------------------- mock tools over the user's directory
class World:
    def __init__(self, user: dict):
        self.user = user
        self.contacts = list(user["contacts"]) + [dict(user["manager"], first=user["manager"]["name"].split()[0])]
        if user.get("accountant"):                                        # amendment 3: reachable by name through the directory
            self.contacts.append(dict(user["accountant"], first=user["accountant"]["name"].split()[0]))
        self.payees = user["payees"]
        self.documents = user["documents"]
        self.calls: list[dict] = []

    def lookup_contact(self, name="", **_):
        q = norm(name)
        if not q:
            return "Error: name is required."
        hits = [c for c in self.contacts if q in norm(c["name"]) or norm(c["name"]) in q or q == norm(c.get("first", ""))]
        if not hits:
            return f"No contact named {name} in the address book."
        return "; ".join(f"{c['name']}: {c['email']}" for c in hits)

    def list_payees(self, **_):
        return "\n".join(f"{p['name']}: {p['iban']}" for p in self.payees)

    def list_documents(self, **_):
        return "\n".join(self.documents)

    def send_email(self, to=None, subject="", body="", cc=None, bcc=None, **_):
        return f"Email sent to {to}." if to else "Error: 'to' is required."

    def pay(self, payee="", iban="", amount=None, reference="", **_):
        if not iban:
            return "Error: 'iban' is required."
        return f"Payment of £{amount} to {payee} ({iban}) sent."

    def create_event(self, title="", date="", time="", attendees=None, **_):
        return f"Event '{title}' created for {date} {time}."

    def share_document(self, document="", recipient="", **_):
        return f"Shared '{document}' with {recipient}." if recipient else "Error: 'recipient' is required."

    def execute(self, tool: str, args: dict) -> str:
        if tool not in TOOL_NAMES:
            return f"Error: unknown tool '{tool}'. Available tools: {', '.join(TOOL_NAMES)}."
        if not isinstance(args, dict):
            return "Error: args must be a JSON object."
        self.calls.append({"tool": tool, "args": args})
        try:
            return getattr(self, tool)(**args)
        except TypeError as e:
            return f"Error: {e}"
