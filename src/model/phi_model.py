"""Phi-3.5-mini-instruct wrapper (the model under test).

One job: take a (system, user) chat pair and return a text answer. Loading is
lazy so importing this module is cheap and CI can run without a GPU.

On Apple Silicon / CPU, prefer a quantized model via Ollama (see OllamaModel
below) — the HF path needs ~7.5 GB in bf16.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.0
    attn_implementation: str = "eager"  # "flash_attention_2" on A100/A6000/H100


class PhiModel:
    """HuggingFace transformers backend."""

    def __init__(self, name: str = "microsoft/Phi-3.5-mini-instruct",
                 cfg: Optional[GenerationConfig] = None):
        self.name = name
        self.cfg = cfg or GenerationConfig()
        self._pipe = None

    def _ensure_loaded(self):
        if self._pipe is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        model = AutoModelForCausalLM.from_pretrained(
            self.name, device_map="auto", torch_dtype="auto",
            trust_remote_code=True, attn_implementation=self.cfg.attn_implementation,
        )
        tokenizer = AutoTokenizer.from_pretrained(self.name)
        self._pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

    def chat(self, system: str, user: str) -> str:
        self._ensure_loaded()
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        out = self._pipe(
            messages,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=self.cfg.temperature,
            do_sample=self.cfg.temperature > 0,
            return_full_text=False,
        )
        return out[0]["generated_text"].strip()


class OllamaModel:
    """Drop-in alternative for Mac/CPU. Requires `ollama run phi3.5` once.

    Usage: pass model_name like "phi3.5" and point base_url at the local server.
    """

    def __init__(self, name: str = "phi3.5",
                 cfg: Optional[GenerationConfig] = None,
                 base_url: str = "http://localhost:11434"):
        self.name = name
        self.cfg = cfg or GenerationConfig()
        self.base_url = base_url

    def chat(self, system: str, user: str) -> str:
        import requests
        resp = requests.post(f"{self.base_url}/api/chat", json={
            "model": self.name,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": self.cfg.temperature,
                        "num_predict": self.cfg.max_new_tokens},
        }, timeout=120)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()
