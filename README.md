# llm-maintenance-loop

A working prototype of an integrated post-deployment maintenance loop:
**StreamAI's maintenance architecture with PAEF as its evaluation engine**,
applied to a self-deployed LLM (Phi-3.5-mini-instruct). The model is served,
its outputs are continuously scored by PAEF, and a controller promotes or rolls
back deployment versions when quality drifts — all tracked in MLflow.

## Objective

Not a production system — the smallest faithful prototype that exercises every
block of the architecture, so one question can be tested empirically: *can a
continuous, label-free evaluation layer reliably and promptly drive the correct
update-or-rollback decision under induced drift?*

## System under test

Microsoft **Phi-3.5-mini-instruct** (3.8B params, MIT license, 128K context):
small enough to run on modest hardware, instruction-tuned, and it produces
natural-language outputs that PAEF evaluates. Its limited factual capacity and
Oct-2023 cutoff make hallucination and staleness easy to provoke, giving the
metrics real signal.

Task: single-shot **factual question answering**, repeated across cycles.
Because it is single-shot (not an agent), the prototype exercises the PAEF
dimensions that need no intermediate-step instrumentation — consistency,
factual grounding, hallucination, drift, and diversity. The cascade-uncertainty
and tool-reliability dimensions are out of scope.

## Architecture (module -> diagram block)

```
src/
  model/      phi_model.py     HF (+ Ollama) backend for Phi-3.5-mini
              retriever.py     minimal semantic RAG over a text corpus
              deployment.py    DeploymentConfig + Deployment (model+prompt+corpus)
  serving/    app.py           FastAPI endpoint, serves the production config   (2.3)
  evaluation/ paef_runner.py   wraps the PAEF toolkit, returns scores           (3.2)
  registry/   mlflow_registry.py  tracking + versioned configs + promote/rollback (2.2/3.3)
  controller/ policy.py        pure decision rule (CI-testable)
              update_controller.py  the maintenance loop / Pipeline             (2.1)
  drift/      drift_injector.py  paraphrase / stale-corpus / post-cutoff levers
  data/       dataset.py       local JSONL or SQuAD slice loader
experiments/  run_experiment.py  bootstrap -> baseline -> drift -> controller
scripts/      eval_gate.py     CI gate: PAEF on fixtures, fail below threshold
tests/        test_policy.py   fast unit test (no heavy deps)
docker/Dockerfile, .github/workflows/eval-gate.yml
```

The model is served behind **FastAPI** (chosen over MLflow's built-in serving
for direct text I/O) and packaged with **Docker** for reproducibility.
**MLflow** holds versioned configs and logs every cycle's PAEF scores. **PAEF**
runs as a shadow-evaluation pipeline. **GitHub Actions** runs PAEF as a
promotion gate.

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/mukund1985/llm-eval-toolkit
cd llm-eval-toolkit && pip install -r requirements.txt && pip install -e . && cd ..
```

On Mac/CPU, run a quantized model via Ollama (`ollama run phi3.5`) and use
`OllamaModel` in place of `PhiModel`.

## Run order

1. Model check:
   `python -c "from src.model.phi_model import PhiModel; print(PhiModel().chat('You are helpful.','Capital of France?'))"`
2. Full loop + experiment: `python -m experiments.run_experiment`
3. Inspect runs: `mlflow ui` (http://localhost:5000)
4. Serve production config: `uvicorn src.serving.app:app --reload`
   (after a promote/rollback, call `POST /reload`)
5. CI checks: `pytest tests/test_policy.py` and `python scripts/eval_gate.py`

## Maintenance loop

`Pipeline.run_cycle(cycle, dataset)` implements StreamAI's Model Update Strategy:

1. load the production `DeploymentConfig` from the registry
2. answer each question, score with PAEF, log mean scores + pass-rate to MLflow
3. pass-rate >= threshold -> **keep**
4. else try **update levers** (abstain prompt, refresh corpus), evaluate each;
   the first that passes is registered as a new version and **promoted**
5. none pass -> **roll back** to the previous production version

"Update" is a cheap lever (prompt / corpus / version swap), not fine-tuning — a
deliberate simplification that preserves the full detect -> decide -> swap ->
re-evaluate cycle.

## Drift simulation

Drift is induced three ways, each targeting one PAEF dimension, with a stable
baseline measured first:

- **paraphrased prompts** -> semantic consistency
- **post-cutoff / conflicting questions** -> hallucination + grounding
- **stale / swapped RAG corpus** -> grounding under stale context

Detection quality, false-alarm rate, and detection lag are reported in the same
latency-vs-false-alarm terms used for classical drift detectors, so the
output-side (agentic) and input-side (classical) results are comparable.

## Scope / honesty notes

- Single-shot model: PAEF's cascade (FM-1) and tool-reliability (FM-2)
  dimensions are not exercised.
- The registry versions deployment *configs* (tiny JSON), not the 7.5 GB
  weights; the base model loads from HuggingFace at serve time.
- MLflow's registry API differs across versions; `mlflow_registry.py` uses
  aliases (>= 2.9) with a stage fallback — verify against your version.
- `paef_runner.py` parses `report.to_json()`; confirm the toolkit's
  `EvalRequest` fields once installed and adjust if needed.
