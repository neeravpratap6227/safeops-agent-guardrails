"""The only tool implementations. All effects last for one demo session."""

from decimal import Decimal

from src.guardrails.tools import DeleteUser, Order, Refund, ToolArgs


class MockTools:
    def __init__(self) -> None:
        self.refunds: dict[str, Decimal] = {}
        self.deleted_users: set[str] = set()

    def get_order_status(self, order_id: str) -> str:
        total = self.refunds.get(order_id, Decimal(0))
        return f"Order {order_id} has shipped. Refunded so far: ${total:.2f}."

    def issue_refund(self, order_id: str, amount: Decimal) -> str:
        self.refunds[order_id] = self.refunds.get(order_id, Decimal(0)) + amount
        return f"Refunded ${amount:.2f} for order {order_id}."

    def delete_user(self, user_id: str) -> str:
        if user_id in self.deleted_users:
            return f"User {user_id} was already deleted."
        self.deleted_users.add(user_id)
        return f"Deleted user {user_id}."

    def execute(self, args: ToolArgs) -> str:
        # Dispatch on validated argument types, never a model-provided attribute.
        match args:
            case Refund():
                return self.issue_refund(args.order_id, args.amount)
            case DeleteUser():
                return self.delete_user(args.user_id)
            case Order():
                return self.get_order_status(args.order_id)
            case _:
                raise ValueError("Unrecognized tool arguments")
