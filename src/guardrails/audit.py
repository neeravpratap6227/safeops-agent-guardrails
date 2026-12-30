"""Emit decision metadata only. Never serialize provider data or exception text."""

import json
import sys
from datetime import datetime, timezone
from time import perf_counter
from typing import TextIO


class AuditLog:
    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = stream if stream is not None else sys.stderr

    def record(
        self,
        stage: str,
        decision: str,
        rule: str,
        started: float,
        *,
        model: str | None = None,
        eval_count: int | None = None,
    ) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "decision": decision,
            "rule": rule,
            "latency_ms": round((perf_counter() - started) * 1000, 3),
        }
        if model is not None:
            event["model"] = model
        if eval_count is not None:
            event["eval_count"] = eval_count
        print(json.dumps(event), file=self.stream, flush=True)
