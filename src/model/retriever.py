"""Minimal RAG retriever over a plain-text corpus (one passage per line).

Uses sentence-transformers for top-k semantic retrieval. If the library is
unavailable, falls back to returning all passages (so the pipeline still runs).
The corpus file is a *drift lever*: swapping or corrupting it changes grounding.
"""
from __future__ import annotations

from pathlib import Path
from typing import List


class Retriever:
    def __init__(self, corpus_path: str, top_k: int = 3,
                 model_name: str = "all-MiniLM-L6-v2"):
        self.corpus_path = corpus_path
        self.top_k = top_k
        self.passages: List[str] = self._load()
        self._embedder = None
        self._corpus_emb = None
        self._model_name = model_name

    def _load(self) -> List[str]:
        if not Path(self.corpus_path).exists():
            return []
        return [ln.strip() for ln in Path(self.corpus_path).read_text().splitlines()
                if ln.strip()]

    def _ensure_embedder(self):
        if self._embedder is not None or not self.passages:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self._model_name)
            self._corpus_emb = self._embedder.encode(self.passages, convert_to_tensor=True)
        except Exception:
            self._embedder = None  # fall back to "return all"

    def retrieve(self, query: str) -> List[str]:
        if not self.passages:
            return []
        self._ensure_embedder()
        if self._embedder is None:
            return self.passages[: self.top_k]
        from sentence_transformers import util
        q = self._embedder.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(q, self._corpus_emb)[0]
        idx = scores.argsort(descending=True)[: self.top_k].tolist()
        return [self.passages[i] for i in idx]
