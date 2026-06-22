"""End-to-end experiment: bootstrap -> baseline -> drift -> controller.

Run:  python -m experiments.run_experiment
(Requires the model + the PAEF toolkit installed; see README.)
"""
from __future__ import annotations

from pathlib import Path

import yaml

from src.controller.update_controller import Pipeline
from src.data.dataset import load_jsonl, load_squad
from src.drift.drift_injector import POST_CUTOFF_QUESTIONS, corrupt_corpus
from src.evaluation.paef_runner import PaefRunner
from src.model.deployment import DeploymentConfig
from src.model.phi_model import GenerationConfig, PhiModel
from src.registry.mlflow_registry import MlflowRegistry


def main():
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    corpus = f"{cfg['experiment']['rag_corpus_dir']}/baseline.txt"

    model = PhiModel(cfg["model"]["name"],
                     GenerationConfig(max_new_tokens=cfg["model"]["max_new_tokens"],
                                      temperature=cfg["model"]["temperature"],
                                      attn_implementation=cfg["model"]["attn_implementation"]))
    paef = PaefRunner(thresholds=cfg["evaluation"]["thresholds"])
    registry = MlflowRegistry(cfg["registry"]["tracking_uri"], cfg["registry"]["model_name"])
    pipe = Pipeline(model, paef, registry,
                    threshold=cfg["evaluation"]["thresholds"]["overall"])

    # dataset: local JSONL by default; set use_squad: true in config for a SQuAD slice
    if cfg["experiment"].get("use_squad"):
        dataset = load_squad(cfg["experiment"].get("squad_n", 50))
    else:
        dataset = load_jsonl(cfg["experiment"]["baseline_file"])

    # 0) bootstrap: register + promote a default config if none is live
    if registry.production_version() is None:
        v = registry.register_config(
            DeploymentConfig(label="v1-default", base_model=cfg["model"]["name"],
                             corpus_path=corpus).to_dict(),
            description="initial deployment")
        registry.promote(v)
        print(f"bootstrapped production config v{v}")

    # 1) baseline
    print("\n=== BASELINE ===")
    print(pipe.run_cycle("baseline", dataset))

    # 2) drift A: stale RAG corpus -> expect detect + refresh-corpus promote
    print("\n=== DRIFT: stale corpus ===")
    corrupt_corpus(corpus)
    print(pipe.run_cycle("drift-stale-corpus", dataset))

    # 3) drift B: post-cutoff factual questions -> expect detect + abstain promote
    print("\n=== DRIFT: post-cutoff facts ===")
    print(pipe.run_cycle("drift-postcutoff", POST_CUTOFF_QUESTIONS))

    print("\nDone. View metrics with:  mlflow ui")


if __name__ == "__main__":
    main()
