"""Validate model content separately from trusted application status fields."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .text import TextVerdict, scan_text


class Message(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    message: str = Field(min_length=1, max_length=2000)


class Response(Message):
    status: Literal["ok", "pending_approval", "rejected", "blocked", "error"]
    approval_id: str | None = None


def check_output(candidate: object) -> TextVerdict:
    """Only a message can come from the client. It cannot grant itself approval."""
    try:
        message = Message.model_validate(candidate)
    except ValidationError:
        return TextVerdict(decision="block", rule="invalid_response", text="")
    return scan_text(message.message)
