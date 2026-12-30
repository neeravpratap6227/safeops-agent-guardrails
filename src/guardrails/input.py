"""Filter prompts before the client or any optional remote classifier sees them."""

from collections.abc import Callable
from typing import Literal

from .text import TextVerdict, scan_text

Moderator = Callable[[str], Literal["allow", "block"]]


def check_input(prompt: object, moderator: Moderator | None = None) -> TextVerdict:
    verdict = scan_text(prompt)
    if verdict.decision == "block" or moderator is None:
        return verdict

    # An external provider may tighten the policy. Its free text never enters logs.
    try:
        decision = moderator(verdict.text)
    except Exception:
        return TextVerdict(decision="block", rule="moderator_error", text="")
    if decision != "allow":
        return TextVerdict(decision="block", rule="moderator_denied", text="")
    return verdict
