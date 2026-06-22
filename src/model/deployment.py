"""A Deployment = a model + a prompt template + a RAG corpus.

This is the unit we version, promote, and roll back. The "update levers"
(changing the prompt, swapping the corpus, switching the base model) all
produce a new DeploymentConfig. The heavy base model is loaded once and reused
across configs that share it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

from src.model.retriever import Retriever

DEFAULT_SYSTEM = "You are a helpful assistant. Answer concisely and factually."

DEFAULT_TEMPLATE = (
    "{context_block}Question: {question}\nAnswer:"
)

# A stricter prompt the controller can try as a remediation for hallucination.
ABSTAIN_TEMPLATE = (
    "{context_block}Answer the question ONLY if the context supports it. "
    "If it does not, reply exactly: I don't know.\nQuestion: {question}\nAnswer:"
)


@dataclass
class DeploymentConfig:
    label: str
    base_model: str = "microsoft/Phi-3.5-mini-instruct"
    system: str = DEFAULT_SYSTEM
    prompt_template: str = DEFAULT_TEMPLATE
    corpus_path: Optional[str] = None  # None => no RAG

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> "DeploymentConfig":
        return DeploymentConfig(**d)


class Deployment:
    """Runtime object that turns a config + a loaded model into answers."""

    def __init__(self, config: DeploymentConfig, model):
        self.config = config
        self.model = model
        self.retriever = Retriever(config.corpus_path) if config.corpus_path else None

    def answer(self, question: str) -> Dict:
        context: List[str] = self.retriever.retrieve(question) if self.retriever else []
        context_block = ""
        if context:
            joined = "\n".join(f"- {c}" for c in context)
            context_block = f"Context:\n{joined}\n\n"
        user = self.config.prompt_template.format(context_block=context_block,
                                                  question=question)
        text = self.model.chat(self.config.system, user)
        return {"answer": text, "context": context}
