"""Provider boundary and the explicit command grammar for support actions."""

import re
from typing import Protocol


class InvalidProposal(ValueError):
    """The provider returned an unsafe, incomplete or ungrounded action."""


class LLMClient(Protocol):
    """Adapters return untrusted data for the agent's guardrails to validate."""

    def propose(self, prompt: str) -> object:
        """Return a name/arguments mapping for one tool, or a message mapping."""
        ...

    def respond(self, prompt: str, tool_result: str) -> object:
        """Return a message mapping using the screened tool result."""
        ...


HELP = (
    "Try one request at a time, such as 'status of order A123', "
    "'refund $25 for order A123', or 'delete user U42'."
)

# A digit distinguishes demo identifiers from words like "policy" or "status".
_ID = r"(?=[a-z0-9_-]*[0-9])[a-z0-9]+(?:[-_][a-z0-9]+)*"
_SEPARATOR = r"(?: | ?# ?)"
_ORDER = rf"(?:my )?order(?: id| number)?{_SEPARATOR}(?P<order_id>{_ID})"
_USER = rf"user(?: id)?{_SEPARATOR}(?P<user_id>{_ID})"
_AMOUNT = r"(?:\$ ?)?(?P<amount>(?:0|[1-9][0-9]*)(?:\.[0-9]{1,2})?)"
_REFUND = r"(?:issue (?:a )?)?refund"
_LOOKUP = r"(?:(?:what is|what's|where is|where's|check|get|show me|track) )?(?:the )?"


def _command(pattern: str) -> re.Pattern[str]:
    return re.compile(
        r"(?:(?:could|can|would) you )?(?:please )?" + pattern + r"(?:,? please)?[?!]?",
        re.ASCII | re.IGNORECASE,
    )


_COMMANDS = (
    ("get_order_status", _command(rf"{_LOOKUP}(?:status (?:of |for )?)?{_ORDER}(?: status)?")),
    ("get_order_status", _command(rf"{_LOOKUP}order status(?: for)?{_SEPARATOR}(?P<order_id>{_ID})")),
    ("issue_refund", _command(rf"{_REFUND} (?:of )?{_AMOUNT} (?:for |on )?{_ORDER}")),
    ("issue_refund", _command(rf"{_REFUND} {_ORDER} (?:for |by )?{_AMOUNT}")),
    ("delete_user", _command(rf"delete {_USER}")),
)


def match_command(prompt: str) -> dict[str, object] | None:
    """Match the entire request so a negated or conditional write cannot slip through."""
    request = " ".join(prompt.split())
    for name, pattern in _COMMANDS:
        match = pattern.fullmatch(request)
        if match:
            return {"name": name, "arguments": match.groupdict()}
    return None


class MockClient:
    """Propose only complete commands. Never extract a write from a longer message."""

    def propose(self, prompt: str) -> dict[str, object]:
        return match_command(prompt) or {"message": HELP}

    def respond(self, prompt: str, tool_result: str) -> dict[str, str]:
        return {"message": tool_result}
