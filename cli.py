"""Run a SafeOps command or session with the mock client or a local LLM."""

import argparse
import sys

from src.agent.loop import Agent
from src.agent.ollama import MODEL, OllamaClient
from src.guardrails.audit import AuditLog
from src.guardrails.output import Response


def show(response: Response, json_mode: bool) -> None:
    if json_mode:
        print(response.model_dump_json(exclude_none=True), flush=True)
    else:
        print(f"[{response.status}] {response.message}", flush=True)


def confirm(approval_id: str, *, session: bool, json_mode: bool) -> bool:
    """Separate operator input from requests, even when multiple lines are pasted."""
    if session and not sys.stdin.isatty():
        return False
    expected = f"approve {approval_id[:6]}" if session else "approve"
    if sys.stdin.isatty() and not json_mode:
        print(f"Type '{expected}' to execute, or 'reject' to cancel.", flush=True)
    try:
        return input().strip().casefold() == expected
    except (EOFError, KeyboardInterrupt):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeOps • isolated mock orders, refunds, and users")
    parser.add_argument("prompt", nargs="?", help="One request. Omit it for a session.")
    parser.add_argument("--json", action="store_true", help="Show structured responses on stdout.")
    parser.add_argument("--live", action="store_true", help=f"Call {MODEL} through local Ollama.")
    options = parser.parse_args()
    audit = AuditLog()
    agent = Agent(client=OllamaClient(audit) if options.live else None, audit=audit)
    session = options.prompt is None
    if session and sys.stdin.isatty() and not options.json:
        mode = f"local Ollama ({MODEL})" if options.live else "offline demo"
        print(f"SafeOps {mode}. Type help for examples or quit to exit.")

    while True:
        if session:
            try:
                prompt = input("> " if sys.stdin.isatty() and not options.json else "")
            except (EOFError, KeyboardInterrupt):
                return 0
            if prompt.strip().casefold() in {"exit", "quit"}:
                return 0
        else:
            prompt = options.prompt
        response = agent.run(prompt)
        show(response, options.json)
        if response.status == "pending_approval" and response.approval_id:
            approved = confirm(response.approval_id, session=session, json_mode=options.json)
            response = agent.resolve(response.approval_id, approve=approved)
            show(response, options.json)
        if not session:
            return 0 if response.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
