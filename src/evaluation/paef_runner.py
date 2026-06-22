"""PAEF evaluation runner (maintenance block 3.2).

Wraps the llm-eval-toolkit (PAEF reference implementation). Robust to small
differences in the report object by parsing report.to_json().

Install the toolkit first:
    git clone https://github.com/mukund1985/llm-eval-toolkit
    cd llm-eval-toolkit && pip install -r requirements.txt && pip install -e .
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:
    from llm_eval import LLMEvaluator
    from llm_eval.evaluator import EvalRequest
    _TOOLKIT = True
except ImportError:
    LLMEvaluator = None
    EvalRequest = None
    _TOOLKIT = False


@dataclass
class EvalResult:
    request_id: str
    overall_score: float
    passed: bool
    metrics: Dict[str, float] = field(default_factory=dict)


class PaefRunner:
    def __init__(self, thresholds: Optional[Dict[str, float]] = None):
        if not _TOOLKIT:
            raise ImportError(
                "llm-eval-toolkit not installed. See module docstring for steps."
            )
        self.evaluator = LLMEvaluator()
        self.thresholds = thresholds or {"overall": 0.75}

    @staticmethod
    def _as_dict(report) -> Dict:
        data = report.to_json() if hasattr(report, "to_json") else {}
        if isinstance(data, str):
            data = json.loads(data)
        return data

    def evaluate_one(self, request_id: str, response: str,
                     context: Optional[List[str]] = None,
                     reference: Optional[str] = None,
                     paraphrase_responses: Optional[List[str]] = None) -> EvalResult:
        report = self.evaluator.evaluate(EvalRequest(
            request_id=request_id, response=response, context=context,
            reference=reference, paraphrase_responses=paraphrase_responses,
        ))
        data = self._as_dict(report)
        overall = float(data.get("overall_score",
                                 getattr(report, "overall_score", 0.0)))
        metrics = {}
        for name, m in (data.get("metrics") or {}).items():
            metrics[name] = m.get("score") if isinstance(m, dict) else m
        passed = bool(data.get("passed", overall >= self.thresholds.get("overall", 0.75)))
        return EvalResult(request_id, overall, passed, metrics)

    @staticmethod
    def pass_rate(results: List[EvalResult]) -> float:
        if not results:
            return 1.0
        return sum(1 for r in results if r.passed) / len(results)

    @staticmethod
    def mean_scores(results: List[EvalResult]) -> Dict[str, float]:
        if not results:
            return {}
        agg: Dict[str, List[float]] = {}
        for r in results:
            agg.setdefault("overall", []).append(r.overall_score)
            for k, v in r.metrics.items():
                if v is not None:
                    agg.setdefault(k, []).append(float(v))
        return {k: sum(vs) / len(vs) for k, vs in agg.items()}
