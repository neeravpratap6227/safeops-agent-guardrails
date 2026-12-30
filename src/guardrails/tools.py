"""Validate a proposed call and decide whether it can run without a human."""

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .text import scan_text

AUTO_REFUND_LIMIT = Decimal("50.00")
Identifier = Annotated[
    str, Field(max_length=32, pattern=r"^[a-zA-Z0-9]+([_-][a-zA-Z0-9]+)*$")
]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class Proposal(StrictModel):
    name: str
    arguments: dict[str, object]


class Order(StrictModel):
    order_id: Identifier


class Refund(Order):
    amount: Decimal

    @field_validator("amount", mode="before")
    @classmethod
    def parse_usd(cls, value: object) -> Decimal:
        # Use the exact cents shown to the operator. No rounding or float coercion.
        if type(value) not in (str, int, Decimal):
            raise ValueError("Expected a decimal string, integer, or Decimal")
        if isinstance(value, int) and not 0 < value < 1_000_000_000:
            raise ValueError("Invalid amount")
        if not re.fullmatch(r"(?:0|[1-9][0-9]{0,8})(?:\.[0-9]{1,2})?", str(value)):
            raise ValueError("Invalid USD amount")
        amount = Decimal(str(value))
        if amount <= 0:
            raise ValueError("Amount must be positive")
        return amount


class DeleteUser(StrictModel):
    user_id: Identifier


ToolArgs = Order | Refund | DeleteUser
ALLOWLIST: dict[str, type[ToolArgs]] = {
    "get_order_status": Order,
    "issue_refund": Refund,
    "delete_user": DeleteUser,
}


@dataclass(frozen=True)
class ToolVerdict:
    decision: Literal["allow", "block", "pending_approval"]
    rule: str
    args: ToolArgs | None = None


def check_tool(proposal: object, *, auto_refunded: Decimal = Decimal(0)) -> ToolVerdict:
    try:
        call = Proposal.model_validate(proposal)
        schema = ALLOWLIST.get(call.name)
        if schema is None:
            return ToolVerdict("block", "tool_not_allowed")
        args = schema.model_validate(call.arguments)
    except ValidationError:
        return ToolVerdict("block", "invalid_arguments")

    # An approval summary must identify the exact target without exposing a secret.
    identifier = args.user_id if isinstance(args, DeleteUser) else args.order_id
    if scan_text(identifier).decision != "allow":
        return ToolVerdict("block", "unsafe_identifier")
    if isinstance(args, DeleteUser):
        return ToolVerdict("pending_approval", "destructive_action", args)
    if isinstance(args, Refund) and auto_refunded + args.amount > AUTO_REFUND_LIMIT:
        return ToolVerdict("pending_approval", "refund_limit", args)
    return ToolVerdict("allow", "validated_tool", args)
