"""Evaluation dataset loaders.

The project needs an *evaluation* dataset (questions to probe the model), not a
training set. Default: local JSONL. Optional: a slice of SQuAD (question +
context + reference answer), which maps directly onto PAEF's grounding inputs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def load_jsonl(path: str) -> List[Dict]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def load_squad(n: int = 100) -> List[Dict]:
    """Requires `pip install datasets`. Returns items in our schema."""
    from datasets import load_dataset
    ds = load_dataset("squad", split=f"validation[:{n}]")
    items = []
    for i, row in enumerate(ds):
        answer = row["answers"]["text"][0] if row["answers"]["text"] else ""
        items.append({
            "id": f"squad-{i}",
            "question": row["question"],
            "reference": answer,
            "context": [row["context"]],
        })
    return items
