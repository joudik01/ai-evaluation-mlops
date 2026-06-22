"""CI eval-gate: run PAEF on a fixed fixtures file, fail below threshold.

Runs on fixed response strings (no model/GPU needed) so it can gate a merge.
Requires the PAEF toolkit installed.

Usage:  python scripts/eval_gate.py --fixtures tests/fixtures/eval_fixtures.jsonl --threshold 0.75
Exit code 1 if pass-rate < threshold (blocks the build).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.evaluation.paef_runner import PaefRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default="tests/fixtures/eval_fixtures.jsonl")
    ap.add_argument("--threshold", type=float, default=0.75)
    args = ap.parse_args()

    items = [json.loads(ln) for ln in Path(args.fixtures).read_text().splitlines()
             if ln.strip()]
    paef = PaefRunner(thresholds={"overall": args.threshold})
    results = [paef.evaluate_one(request_id=it["id"], response=it["response"],
                                 context=it.get("context"), reference=it.get("reference"))
               for it in items]
    rate = paef.pass_rate(results)
    print(f"PAEF pass-rate = {rate:.2f} (threshold {args.threshold})")
    if rate < args.threshold:
        print("EVAL GATE FAILED")
        sys.exit(1)
    print("EVAL GATE PASSED")


if __name__ == "__main__":
    main()
