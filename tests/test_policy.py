"""Fast unit tests for the decision policy. No model / mlflow / toolkit needed."""
from src.controller.policy import decide


def test_keep_when_healthy():
    assert decide(0.95, 0.8) == "keep"
    assert decide(0.80, 0.8) == "keep"


def test_investigate_when_degraded():
    assert decide(0.50, 0.8) == "investigate"
    assert decide(0.79, 0.8) == "investigate"
