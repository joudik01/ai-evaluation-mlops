"""MLflow tracking + model registry (architecture blocks 2.2 / 3.3).

Two responsibilities:
  - tracking: log each cycle's PAEF scores (log_cycle) -> view with `mlflow ui`
  - registry: version DEPLOYMENT CONFIGS (not the 7.5 GB weights) and move a
    "production" pointer between them via aliases (promote / rollback).

Each registered version is a tiny pyfunc model whose only artifact is the
config JSON, so versioning is cheap. The serving layer reads the production
config and instantiates the real model from it.

NOTE: MLflow's registry API differs across versions. This uses aliases
(set_registered_model_alias / get_model_version_by_alias), available in
MLflow >= 2.9, and falls back to stage transitions on older versions.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Dict, List, Optional

import mlflow
from mlflow.pyfunc import PythonModel
from mlflow.tracking import MlflowClient

PROD_ALIAS = "production"


class _ConfigModel(PythonModel):
    def load_context(self, context):
        with open(context.artifacts["config"]) as f:
            self._config = json.load(f)

    def predict(self, context, model_input=None):
        return [self._config]


class MlflowRegistry:
    def __init__(self, tracking_uri: str = "./mlruns", model_name: str = "phi-qa-service"):
        mlflow.set_tracking_uri(tracking_uri)
        self.model_name = model_name
        self.client = MlflowClient()

    # ---- tracking -------------------------------------------------------
    def log_cycle(self, cycle: str, scores: Dict[str, float],
                  params: Optional[Dict[str, str]] = None):
        with mlflow.start_run(run_name=cycle):
            if params:
                mlflow.log_params(params)
            for k, v in scores.items():
                if v is not None:
                    mlflow.log_metric(k, float(v))

    # ---- registry -------------------------------------------------------
    def register_config(self, config: Dict, description: str = "") -> str:
        with tempfile.TemporaryDirectory() as d:
            cfg_path = os.path.join(d, "config.json")
            with open(cfg_path, "w") as f:
                json.dump(config, f)
            with mlflow.start_run(run_name=f"register:{config.get('label','config')}"):
                mlflow.pyfunc.log_model(
                    artifact_path="model",
                    python_model=_ConfigModel(),
                    artifacts={"config": cfg_path},
                    registered_model_name=self.model_name,
                )
        latest = self._latest_version()
        if description:
            self.client.update_model_version(self.model_name, latest, description)
        return latest

    def _latest_version(self) -> str:
        versions = self.client.search_model_versions(f"name='{self.model_name}'")
        return str(max(int(v.version) for v in versions))

    def list_versions(self) -> List[str]:
        versions = self.client.search_model_versions(f"name='{self.model_name}'")
        return sorted((str(v.version) for v in versions), key=lambda x: int(x))

    def promote(self, version: str):
        try:
            self.client.set_registered_model_alias(self.model_name, PROD_ALIAS, version)
        except Exception:
            self.client.transition_model_version_stage(
                self.model_name, version, "Production", archive_existing_versions=True)

    def production_version(self) -> Optional[str]:
        try:
            return self.client.get_model_version_by_alias(self.model_name, PROD_ALIAS).version
        except Exception:
            mvs = self.client.get_latest_versions(self.model_name, stages=["Production"])
            return mvs[0].version if mvs else None

    def rollback(self):
        """Promote the version registered just before the current production one."""
        versions = self.list_versions()
        prod = self.production_version()
        if prod is None or prod not in versions:
            return None
        idx = versions.index(prod)
        if idx == 0:
            return None  # nothing earlier
        target = versions[idx - 1]
        self.promote(target)
        return target

    def get_production_config(self) -> Optional[Dict]:
        version = self.production_version()
        if version is None:
            return None
        local = mlflow.artifacts.download_artifacts(
            f"models:/{self.model_name}/{version}")
        cfg_path = os.path.join(local, "artifacts", "config.json")
        with open(cfg_path) as f:
            return json.load(f)
