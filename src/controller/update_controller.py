"""The maintenance loop (architecture block 2.1 — Model Update Strategy).

Pipeline ties everything together:
  model + deployment config  ->  answers
  answers                    ->  PAEF scores  (evaluation 3.2)
  scores                     ->  decision     (keep / promote / rollback)
  decision                   ->  registry     (promote / rollback 2.2)
  scores                     ->  MLflow       (tracking 3.3)

An "update" is a cheap lever, not a retrain: switch the prompt template or
refresh the RAG corpus. Each accepted lever is registered as a new config
version and promoted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from src.controller.policy import Decision, decide  # noqa: F401  (decide re-exported)
from src.drift.drift_injector import paraphrase, restore_corpus
from src.evaluation.paef_runner import EvalResult, PaefRunner
from src.model.deployment import (ABSTAIN_TEMPLATE, Deployment, DeploymentConfig)
from src.registry.mlflow_registry import MlflowRegistry


@dataclass
class Candidate:
    label: str
    config: DeploymentConfig
    pre_apply: Optional[Callable[[], None]] = None


class Pipeline:
    def __init__(self, model, paef: PaefRunner, registry: MlflowRegistry,
                 threshold: float = 0.8, use_paraphrases: bool = True):
        self.model = model
        self.paef = paef
        self.registry = registry
        self.threshold = threshold
        self.use_paraphrases = use_paraphrases

    # ---- evaluation -----------------------------------------------------
    def evaluate(self, config: DeploymentConfig, dataset: List[Dict]) -> List[EvalResult]:
        dep = Deployment(config, self.model)
        results = []
        for item in dataset:
            out = dep.answer(item["question"])
            paraphrase_resps = None
            if self.use_paraphrases:
                paraphrase_resps = [dep.answer(p)["answer"]
                                    for p in paraphrase(item["question"])]
            res = self.paef.evaluate_one(
                request_id=item["id"],
                response=out["answer"],
                context=out["context"] or item.get("context"),
                reference=item.get("reference"),
                paraphrase_responses=paraphrase_resps,
            )
            results.append(res)
        return results

    # ---- candidate update levers ---------------------------------------
    def candidates(self, prod: DeploymentConfig) -> List[Candidate]:
        cands: List[Candidate] = []
        # Lever 1: stricter / abstaining prompt (fixes hallucination)
        c1 = DeploymentConfig(**{**prod.to_dict(),
                                 "label": prod.label + "+abstain",
                                 "prompt_template": ABSTAIN_TEMPLATE})
        cands.append(Candidate("abstain-prompt", c1))
        # Lever 2: refresh the RAG corpus (fixes stale-context grounding)
        if prod.corpus_path:
            c2 = DeploymentConfig(**{**prod.to_dict(),
                                     "label": prod.label + "+freshcorpus"})
            cands.append(Candidate("refresh-corpus", c2,
                                   pre_apply=lambda: restore_corpus(prod.corpus_path)))
        return cands

    # ---- one maintenance cycle -----------------------------------------
    def run_cycle(self, cycle: str, dataset: List[Dict]) -> Decision:
        prod_dict = self.registry.get_production_config()
        prod = DeploymentConfig.from_dict(prod_dict)

        results = self.evaluate(prod, dataset)
        rate = self.paef.pass_rate(results)
        scores = self.paef.mean_scores(results)
        self.registry.log_cycle(cycle, {**scores, "pass_rate": rate},
                                params={"config": prod.label})

        if rate >= self.threshold:
            return Decision(cycle, "keep", rate, f"healthy ({rate:.2f})")

        # degraded -> try update levers
        for cand in self.candidates(prod):
            if cand.pre_apply:
                cand.pre_apply()
            cres = self.evaluate(cand.config, dataset)
            crate = self.paef.pass_rate(cres)
            self.registry.log_cycle(f"{cycle}:candidate:{cand.label}",
                                    {**self.paef.mean_scores(cres), "pass_rate": crate},
                                    params={"config": cand.config.label})
            if crate >= self.threshold:
                version = self.registry.register_config(
                    cand.config.to_dict(),
                    description=f"promoted from {cycle} via {cand.label} ({crate:.2f})")
                self.registry.promote(version)
                return Decision(cycle, "promote", crate,
                                f"{cand.label} -> v{version} ({crate:.2f})")

        target = self.registry.rollback()
        return Decision(cycle, "rollback", rate,
                        f"no candidate passed; rolled back to v{target}")
