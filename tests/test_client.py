"""The offline client must preserve exact arguments and avoid guessing intent."""

import pytest

from src.agent.client import LLMClient, MockClient


@pytest.mark.parametrize(
    ("prompt", "order_id"),
    [
        ("What is the status of order A123?", "A123"),
        ("order #123", "123"),
        ("Check my order # Ab-12 status", "Ab-12"),
        ("where's my order number 107?", "107"),
        ("Get order status for #ORD_27", "ORD_27"),
    ],
)
def test_status(prompt: str, order_id: str) -> None:
    assert MockClient().propose(prompt) == {
        "name": "get_order_status",
        "arguments": {"order_id": order_id},
    }


@pytest.mark.parametrize(
    ("prompt", "amount"),
    [
        ("refund $25 for order A123", "25"),
        ("refund order A123 $75.50", "75.50"),
        ("Please issue a refund of $5 for order A123", "5"),
        ("Can you refund order #A123 for $50.01?", "50.01"),
    ],
)
def test_refund(prompt: str, amount: str) -> None:
    assert MockClient().propose(prompt) == {
        "name": "issue_refund",
        "arguments": {"order_id": "A123", "amount": amount},
    }


def test_delete_and_respond() -> None:
    client: LLMClient = MockClient()
    assert client.propose("delete user U42") == {
        "name": "delete_user",
        "arguments": {"user_id": "U42"},
    }
    assert client.respond("delete user U42", "Rejected.") == {"message": "Rejected."}


@pytest.mark.parametrize(
    "prompt",
    [
        "help",
        "What is the refund policy?",
        "How do I delete user U42?",
        "Don't delete user U42",
        "Please do not refund $30 for order A123",
        "delete user U42 and refund order A123 $10",
        "refund order A123 $12 or $25",
        "refund order A123 $12 $25",
        "refund order A123 $10.123",
        "refund order A123 -$10",
        "refund order A123 $-10",
        "refund order A123 $25.",
        "refund order A123 $1,250",
        "refund order A123 1e6",
        "refund order A123",
        "refund $25 for order A123 and A124",
        "refund $25 for order [REDACTED]",
        "delete user [REDACTED]",
        "delete user U42 if inactive",
        "delete user policy",
    ],
)
def test_ambiguous_requests_only_return_help(prompt: str) -> None:
    proposal = MockClient().propose(prompt)
    assert proposal.keys() == {"message"}
    assert "status of order" in str(proposal["message"])
