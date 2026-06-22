"""FastAPI serving layer (block 2.3).

On startup it reads the *production* deployment config from the MLflow registry
and serves it. /reload re-pulls the production config so a promotion or rollback
takes effect without restarting the process.
"""
from __future__ import annotations

from typing import List, Optional

import yaml
from fastapi import FastAPI
from pydantic import BaseModel

from src.model.deployment import Deployment, DeploymentConfig
from src.model.phi_model import GenerationConfig, PhiModel
from src.registry.mlflow_registry import MlflowRegistry

app = FastAPI(title="phi-qa-service")

_cfg = yaml.safe_load(open("configs/config.yaml"))
_registry = MlflowRegistry(_cfg["registry"]["tracking_uri"],
                           _cfg["registry"]["model_name"])
_model = PhiModel(_cfg["model"]["name"],
                  GenerationConfig(max_new_tokens=_cfg["model"]["max_new_tokens"],
                                   temperature=_cfg["model"]["temperature"],
                                   attn_implementation=_cfg["model"]["attn_implementation"]))
_deployment: Optional[Deployment] = None


def _load_production():
    global _deployment
    cfg = _registry.get_production_config()
    if cfg is None:
        cfg = DeploymentConfig(label="default",
                               base_model=_cfg["model"]["name"],
                               corpus_path=f"{_cfg['experiment']['rag_corpus_dir']}/baseline.txt").to_dict()
    _deployment = Deployment(DeploymentConfig.from_dict(cfg), _model)
    return cfg["label"]


@app.on_event("startup")
def _startup():
    _load_production()


class GenerateRequest(BaseModel):
    question: str
    request_id: Optional[str] = None


class GenerateResponse(BaseModel):
    request_id: Optional[str]
    answer: str
    context: List[str]
    config: str


@app.get("/health")
def health():
    return {"status": "ok",
            "config": _deployment.config.label if _deployment else None}


@app.post("/reload")
def reload():
    return {"loaded": _load_production()}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if _deployment is None:
        _load_production()
    out = _deployment.answer(req.question)
    return GenerateResponse(request_id=req.request_id, answer=out["answer"],
                            context=out["context"], config=_deployment.config.label)

# Run:  uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
