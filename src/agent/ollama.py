"""Local Ollama adapter. Inference proposes one action. The host verifies and executes it."""

import json
import re
from contextlib import closing
from http.client import HTTPConnection
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.guardrails.audit import AuditLog

from .client import HELP, InvalidProposal, match_command

MODEL = "qwen2.5:1.5b"
MAX_RESPONSE = 64 * 1024
SYSTEM = """Classify a single customer support request. Return a JSON object.
Use get_order_status for order tracking, delivery, or shipping questions.
Use issue_refund only for an explicit refund request with a USD amount and order ID.
Use delete_user only for an explicit deletion request with a user ID.
Use clarify for help, missing data, negations, multiple requests, or anything else.
Copy the identifier exactly, preserving letters, digits and case. Omit the # prefix.
Copy the refund amount exactly as a string without the dollar sign. Use "" for other actions.
Examples:
Where is order B712? -> {"name":"get_order_status","identifier":"B712","amount":""}
Refund $18.25 for order R91 -> {"name":"issue_refund","identifier":"R91","amount":"18.25"}
Delete user U61 -> {"name":"delete_user","identifier":"U61","amount":""}
Help -> {"name":"clarify","identifier":"","amount":""}
"""


class Intent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: Literal["get_order_status", "issue_refund", "delete_user", "clarify"]
    identifier: str = Field(max_length=32)
    amount: str = Field(max_length=12)

    def proposal(self, prompt: str) -> dict[str, object]:
        if self.name == "clarify":
            return {"message": HELP}
        if self.name == "get_order_status":
            # A free-form lookup must still refer to the exact ID supplied by the user.
            ids = [word for word in re.findall(r"[\w-]+", prompt) if any(c.isdigit() for c in word)]
            if ids != [self.identifier] or self.amount:
                raise InvalidProposal
            return {"name": self.name, "arguments": {"order_id": self.identifier}}

        if self.name == "issue_refund":
            arguments = {"order_id": self.identifier, "amount": self.amount}
        else:
            if self.amount:
                raise InvalidProposal
            arguments = {"user_id": self.identifier}
        action = {"name": self.name, "arguments": arguments}
        # A model guess alone must never authorize a mutation, even under $50.
        if match_command(prompt) != action:
            raise InvalidProposal
        return action


def _chat(prompt: str) -> bytes:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "format": Intent.model_json_schema(),
        "stream": False,
        "options": {"temperature": 0, "num_predict": 128, "num_ctx": 4096},
    }
    # Fixed loopback connection with no proxies, redirects, downloads, or retries.
    with closing(HTTPConnection("127.0.0.1", 11434, timeout=60)) as connection:
        connection.request(
            "POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ConnectionError("Ollama request failed")
        data = response.read(MAX_RESPONSE + 1)
        if len(data) > MAX_RESPONSE:
            raise InvalidProposal
        return data


class OllamaClient:
    def __init__(self, audit: AuditLog) -> None:
        self.audit = audit

    def propose(self, prompt: str) -> dict[str, object]:
        started = perf_counter()
        data = _chat(prompt)
        try:
            result = json.loads(data)
            tokens = result["eval_count"]
            message = result["message"]
            if (
                result["model"] != MODEL
                or result["done"] is not True
                or result["done_reason"] != "stop"
                or type(tokens) is not int
                or tokens <= 0
                or message["role"] != "assistant"
                or message.get("tool_calls")
            ):
                raise InvalidProposal
            intent = Intent.model_validate_json(message["content"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidProposal from exc
        action = intent.proposal(prompt)
        self.audit.record(
            "model", "allow", "ollama_proposal", started, model=MODEL, eval_count=tokens
        )
        return action

    def respond(self, prompt: str, tool_result: str) -> dict[str, str]:
        # Preserve the exact state and amount from the screened tool receipt.
        return {"message": tool_result}
