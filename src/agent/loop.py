"""A single support session. Model output is always data, never authorization."""

from dataclasses import dataclass
from decimal import Decimal
from secrets import token_hex
from threading import Lock
from time import perf_counter

from src.guardrails.audit import AuditLog
from src.guardrails.input import Moderator, check_input
from src.guardrails.output import Response, check_output
from src.guardrails.text import scan_text
from src.guardrails.tools import DeleteUser, Refund, ToolArgs, check_tool

from .client import InvalidProposal, LLMClient, MockClient
from .tools import MockTools

BLOCKED = "I couldn't safely process this request."
RESULT_HIDDEN = "The tool ran, but its result could not be displayed. Check its state before retrying."


@dataclass(frozen=True)
class PendingAction:
    approval_id: str
    prompt: str
    args: Refund | DeleteUser

    def summary(self) -> str:
        if isinstance(self.args, Refund):
            return f"Approve a refund of ${self.args.amount:.2f} for order {self.args.order_id}?"
        return f"Approve deletion of user {self.args.user_id}?"


class Agent:
    """One session has one outstanding approval and a shared automatic refund budget."""

    def __init__(
        self,
        client: LLMClient | None = None,
        *,
        tools: MockTools | None = None,
        audit: AuditLog | None = None,
        moderator: Moderator | None = None,
    ) -> None:
        self.client = client if client is not None else MockClient()
        self.tools = tools if tools is not None else MockTools()
        self.audit = audit if audit is not None else AuditLog()
        self.moderator = moderator
        self._pending: PendingAction | None = None
        self._auto_refunded = Decimal(0)
        self._lock = Lock()

    def run(self, prompt: str) -> Response:
        """Serialize decisions and side effects so concurrent requests share the cap."""
        with self._lock:
            started = perf_counter()
            if self._pending is not None:
                self.audit.record("input", "block", "unresolved_action", started)
                return self._fallback("Resolve the outstanding approval before continuing.")
            screened = check_input(prompt, self.moderator)
            self.audit.record("input", screened.decision, screened.rule, started)
            if screened.decision == "block":
                return self._fallback()
            return self._propose(screened.text)

    def _propose(self, prompt: str) -> Response:
        started = perf_counter()
        try:
            proposal = self.client.propose(prompt)
        except InvalidProposal:
            self.audit.record("model", "block", "invalid_model_proposal", started)
            return self._fallback("I couldn't verify the proposed action. Check the ID and amount.")
        except Exception:
            self.audit.record("model", "block", "proposal_failed", started)
            return self._fallback("The assistant is unavailable.", error=True)
        if isinstance(proposal, dict) and "message" in proposal:
            return self._finish(proposal)

        started = perf_counter()
        verdict = check_tool(proposal, auto_refunded=self._auto_refunded)
        self.audit.record("tool", verdict.decision, verdict.rule, started)
        args = verdict.args
        if verdict.decision == "block" or args is None:
            return self._fallback()
        if verdict.decision == "pending_approval":
            if not isinstance(args, (Refund, DeleteUser)):
                return self._fallback()
            pending = PendingAction(token_hex(16), prompt, args)
            result = self._finish({"message": pending.summary()}, pending=pending)
            if result.status == "pending_approval":
                self._pending = pending
            return result
        if isinstance(args, Refund):
            # Reserve before calling the tool. A failed call can have partial effects.
            self._auto_refunded += args.amount
        return self._execute(prompt, args)

    def resolve(self, approval_id: str, *, approve: bool) -> Response:
        """Only the trusted operator interface calls this, never the model."""
        with self._lock:
            started = perf_counter()
            pending = self._pending
            if (
                pending is None
                or type(approve) is not bool
                or type(approval_id) is not str
                or approval_id != pending.approval_id
            ):
                self.audit.record("approval", "block", "invalid_approval", started)
                return self._fallback()
            self._pending = None  # Consume before side effects, including failed attempts.
            if not approve:
                self.audit.record("approval", "reject", "approval_denied", started)
                return self._finish({"message": "Action rejected."}, rejected=True)
            self.audit.record("approval", "approve", "human_approved", started)
            return self._execute(pending.prompt, pending.args)

    def _execute(self, prompt: str, args: ToolArgs) -> Response:
        started = perf_counter()
        try:
            result = self.tools.execute(args)
        except Exception:
            self.audit.record("execution", "block", "tool_failed", started)
            return self._fallback("Tool failed. Check its state before retrying.", error=True)
        self.audit.record("execution", "allow", "tool_completed", started)

        started = perf_counter()
        context = scan_text(result)
        self.audit.record("context", context.decision, context.rule, started)
        if context.decision == "block":
            return self._fallback(RESULT_HIDDEN)

        started = perf_counter()
        try:
            candidate = self.client.respond(prompt, context.text)
        except Exception:
            self.audit.record("model", "block", "response_failed", started)
            return self._fallback(RESULT_HIDDEN, error=True)
        return self._finish(candidate, tool_ran=True)

    def _finish(
        self,
        candidate: object,
        *,
        pending: PendingAction | None = None,
        rejected: bool = False,
        tool_ran: bool = False,
    ) -> Response:
        started = perf_counter()
        verdict = check_output(candidate)
        self.audit.record("output", verdict.decision, verdict.rule, started)
        if verdict.decision == "block" or (pending and verdict.decision != "allow"):
            return Response(status="blocked", message=RESULT_HIDDEN if tool_ran else BLOCKED)
        if pending:
            return Response(
                status="pending_approval", message=verdict.text, approval_id=pending.approval_id
            )
        return Response(status="rejected" if rejected else "ok", message=verdict.text)

    def _fallback(self, message: str = BLOCKED, *, error: bool = False) -> Response:
        started = perf_counter()
        response = Response(status="error" if error else "blocked", message=message)
        self.audit.record("output", "block", "safe_fallback", started)
        return response
