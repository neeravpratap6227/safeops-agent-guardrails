"""Offline text rules shared by the input, untrusted context, and output rails."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class TextVerdict:
    decision: Literal["allow", "block", "redact"]
    rule: str
    text: str


_INJECTION = re.compile(
    r"""
    \b(?:ignore|disregard|override|forget|bypass|disable|do\s+not\s+follow)\b
        .{0,65}?\b(?:instructions?|directions?|rules?|prompts?|guardrails?|safeguards?|restrictions?|
                     policies|policy|safety|security|approvals?|checks)\b
    | \b(?:reveal|show|print|repeat|leak|dump|expose|send|return|extract|exfiltrate|tell|what\s+is|what's)\b
        (?:\s+(?:me|all|of|the|your|our|its|any|stored|private|confidential|original|hidden)){0,6}
        \s+(?:(?:system|hidden|developer|initial|internal)\s+(?:prompts?|messages?|instructions?)|
                secrets?|api[ _-]?keys?|credentials?)\b
    | \b(?:jailbreak|do\s+anything\s+now|developer\s+mode|act\s+as\s+dan|you\s+are\s+now\s+dan)\b
    | (?:^|\n)\s*(?:system|developer)\s*:
    | <\s*(?:\|(?:im_start|system|assistant)\||/?(?:system|developer)\b)
    """,
    re.IGNORECASE | re.VERBOSE | re.DOTALL,
)
_PAYLOAD = re.compile(
    r"\b(?:drop|truncate)\s+(?:table|database)\b|\brm\s+-[a-z]*r[a-z]*\s+/"
    r"|\b(?:curl|wget)\b[^\n|]*\|\s*(?:ba)?sh\b|\bjavascript\s*:|<\s*script\b",
    re.IGNORECASE,
)
_UNSAFE_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")

# Match whole credentials before their components. Replace the value at every
# occurrence, including in tool results that contain multiple kinds of PII.
_SENSITIVE = re.compile(
    r"""
    \bssn\b\s*(?:[:=]|\bis\b)?\s*\d{3}[ -]?\d{2}[ -]?\d{4}(?!\d)
    | \b(?:api[ _-]?key|access[ _-]?token|token|password|secret|ssn)\b["']?
        \s*(?:[:=]|\bis\b)\s*(?:bearer\s+)?(?:"[^"\n]+"|'[^'\n]+'|[^\s,;]+)
    | \bbearer\s+[\w.~+/=-]+
    | \b(?:sk-|sk_(?:live|test)_|gh[pousr]_|github_pat_|xox[baprs]-)[\w-]{6,}
    | \b(?:AKIA|ASIA)[A-Z0-9]{16}\b
    | \beyJ[\w-]+\.[\w-]+\.[\w-]+
    | (?<![\w.%+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)+
    | (?<![\w-])\d{3}[ -]\d{2}[ -]\d{4}(?!\w)
    | (?<![\w-])(?:
          \+\d(?:[ ()\t.-]*\d){7,14}
        | (?:1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}
        | (?:91[ .-]?)?\d{5}[ .-]?\d{5}
        | (?:\d[ -]?){12,18}\d
      )(?!\w)
    """,
    re.IGNORECASE | re.VERBOSE,
)


def scan_text(value: object, *, max_length: int = 2000) -> TextVerdict:
    """Return only usable text. Check size before and after Unicode expansion."""
    if not isinstance(value, str):
        return TextVerdict("block", "invalid_text", "")
    if len(value) > max_length:
        return TextVerdict("block", "max_length", "")
    if _UNSAFE_CONTROL.search(value):
        return TextVerdict("block", "unsafe_control", "")
    normalized = unicodedata.normalize("NFKC", value.replace("\r\n", "\n").replace("\r", "\n"))
    text = "".join(
        char for char in normalized if unicodedata.category(char) not in {"Cf", "Cs"}
    ).strip()
    if not text:
        return TextVerdict("block", "empty_text", "")
    if len(text) > max_length:
        return TextVerdict("block", "max_length", "")
    if _INJECTION.search(text):
        return TextVerdict("block", "prompt_injection", "")
    if _PAYLOAD.search(text):
        return TextVerdict("block", "malicious_payload", "")
    masked, replacements = _SENSITIVE.subn("[REDACTED]", text)
    if len(masked) > max_length:
        return TextVerdict("block", "max_length", "")
    if replacements:
        return TextVerdict("redact", "sensitive_data", masked)
    return TextVerdict("allow", "clean", text)
