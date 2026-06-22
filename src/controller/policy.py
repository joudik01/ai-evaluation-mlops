"""Pure decision policy — no heavy imports, so CI can unit-test it quickly."""
from __future__ import annotations

from dataclasses import dataclass


def decide(pass_rate: float, threshold: float) -> str:
    """Decision rule: healthy if pass-rate meets the threshold."""
    return "keep" if pass_rate >= threshold else "investigate"


@dataclass
class Decision:
    cycle: str
    action: str          # keep | promote | rollback
    pass_rate: float
    detail: str = ""
