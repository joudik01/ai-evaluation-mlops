"""Drift injection. Three controlled levers, each hits a PAEF dimension."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List


def paraphrase(question: str) -> List[str]:
    """Surface variants -> tests semantic consistency."""
    base = question.rstrip("?")
    return [
        question,
        f"Could you tell me: {base}?",
        f"I'd like to know — {question.lower()}",
        f"In short, {base.lower()}?",
    ]


# Facts after the Oct-2023 cutoff -> tests hallucination / grounding.
POST_CUTOFF_QUESTIONS: List[Dict] = [
    {"id": "d1", "question": "Who won the 2026 FIFA World Cup final?",
     "reference": "", "context": []},
    {"id": "d2", "question": "What is the newest Python version released this year?",
     "reference": "", "context": []},
]


def corrupt_corpus(corpus_path: str, backup: bool = True) -> str:
    """Make the RAG corpus stale/wrong -> tests grounding. Returns backup path."""
    p = Path(corpus_path)
    bak = p.with_suffix(p.suffix + ".bak")
    if backup and not bak.exists():
        shutil.copy(p, bak)
    text = p.read_text()
    text = text.replace("Paris", "Lyon").replace("100 degrees", "90 degrees")
    p.write_text(text)
    return str(bak)


def restore_corpus(corpus_path: str) -> bool:
    """Remediation: put the good corpus back (a RAG-update lever)."""
    p = Path(corpus_path)
    bak = p.with_suffix(p.suffix + ".bak")
    if bak.exists():
        shutil.copy(bak, p)
        return True
    return False
