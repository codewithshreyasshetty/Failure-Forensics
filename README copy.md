# Failure Forensics for AI Pipelines

An observability layer for multi-step AI pipelines. It traces every
intermediate step, tells you exactly where a failure originated when the
final output is bad, and feeds every confirmed failure back into a growing
regression eval dataset — a mini LangSmith/Braintrust built end to end.

> **I built an observability system that reduces mean time to root cause for
> AI pipeline failures from hours of manual debugging to seconds of
> automated diagnosis.**

## What's inside

- **A 4-step document pipeline** (Intake → Extraction → Classification →
  Summarization) built with typed Pydantic models at every boundary.
- **A tracing layer** — one decorator (`@traced_step`) captures step name,
  input, output, the exact LLM prompt/response, token counts, latency,
  errors, and a self-reported confidence score for every step, with zero
  boilerplate per step.
- **A backward trace analyzer** — when a trace is flagged, an LLM-as-judge
  walks the spans in order and scores whether each step's output is a
  faithful transformation of its input. The first significant quality drop
  is diagnosed as the root cause and categorized into a failure taxonomy
  (extraction hallucination, misclassification, propagation error, prompt
  failure, context loss), with a structured evidence chain.
- **A visual trace explorer** (single-page app, no build step) — a
  pipeline "chain" view color-coded by status, a click-through evidence
  card per step showing input/output/prompt, and a flag → diagnose →
  confirm workflow.
- **A feedback-to-eval loop** — confirming a diagnosis auto-creates an eval
  case (original input, failing step, bad output, human correction, failure
  category). A regression runner re-executes every accumulated eval case and
  tracks resolved vs. still-failing over time.
- **Failure analytics** — most common failure types, which step fails most,
  failure rate, on the dashboard.

## Quickstart

### Option A — Docker (recommended)

```bash
docker compose up --build
```

Then open **http://localhost:8000**.

### Option B — Local Python

```bash
cd backend
pip install -r requirements.txt
python run.py
```

Then open **http://localhost:8000**.

### Live LLM vs. mock mode

By default (no `OPENAI_API_KEY` set) the app runs on a **deterministic mock
LLM** — it does real keyword/regex-based extraction, classification, and
judging, and deliberately reproduces the same failure modes (hallucinated
dates, mixed-currency confusion, ambiguous category, dropped context,
ignored instructions) described in the spec. This means the whole
tool — pipeline, tracing, root-cause diagnosis, eval loop — is runnable and
demo-able **completely offline, at zero API cost**.

To use real OpenAI calls instead, set an API key before starting:

```bash
export OPENAI_API_KEY=sk-...
python run.py
# or: OPENAI_API_KEY=sk-... docker compose up --build
```

The active mode is shown as a pill in the top-right of the UI, and via
`GET /api/health`.

## Try it in 60 seconds

1. Start the app (above) and open http://localhost:8000.
2. Click **"Process 50 demo docs"** — this runs 50 documents (with 8–10+
   deliberately injected failure modes) through the pipeline in one shot.
3. Go to the **Traces** tab, filter to **Failure**, and open one.
4. You'll see the pipeline chain (Intake → Extraction → Classification →
   Summarization), color-coded by status. Click **"Diagnose root cause"** —
   the backward analyzer judges each step and pins the root cause.
5. Click a node to see the exact prompt/response/confidence for that step.
6. **Confirm** the diagnosis (optionally pasting a corrected output) — this
   creates an eval case.
7. Go to the **Eval Dataset** tab and click **"Run regression"** to re-run
   every accumulated case and see resolved vs. still-failing.
8. The **Dashboard** tab shows failure analytics: which step breaks most,
   most common failure categories, and the resolved-over-time trend.

## Project layout

```
backend/
  app/
    models.py       Pydantic models: pipeline I/O, Span, Trace, EvalCase
    llm.py           LLM wrapper: live OpenAI calls or offline mock
    pipeline.py      The 4-step pipeline (Phase 1)
    tracing.py       @traced_step decorator + SQLite/JSON trace store (Phase 2)
    analyzer.py      Backward trace analyzer / LLM-as-judge (Phase 3)
    feedback.py      Feedback-to-eval loop + regression runner (Phase 5)
    demo_docs.py     50-document demo corpus with injected failures (Phase 6)
    api.py           FastAPI routes
  data/              SQLite index + JSON traces/eval cases (generated at runtime)
  requirements.txt
  run.py             `python run.py` starts everything on :8000
frontend/
  index.html         Trace explorer (vanilla HTML/CSS/JS, no build step) (Phase 4)
docs/
  ARCHITECTURE.md     Architecture diagram + design notes (Phase 6.2)
Dockerfile
docker-compose.yml
```

## API reference

| Method | Path                              | Purpose                                    |
|--------|------------------------------------|---------------------------------------------|
| POST   | `/api/run`                        | Run one document through the pipeline       |
| POST   | `/api/demo/seed?n=50`             | Process the demo corpus                     |
| GET    | `/api/traces`                     | List traces (filter by `status`, `flagged_only`) |
| GET    | `/api/traces/{id}`                | Full trace with spans                       |
| POST   | `/api/traces/{id}/flag`           | Flag + run backward root-cause diagnosis    |
| POST   | `/api/traces/{id}/confirm`        | Confirm/override diagnosis → creates eval case |
| GET    | `/api/eval/cases`                 | List accumulated eval cases                 |
| POST   | `/api/eval/run_regression`        | Re-run all eval cases, track resolved/failing |
| GET    | `/api/eval/history`               | Per-case run history (for trend charts)     |
| GET    | `/api/analytics`                  | Failure-rate / by-step / by-category stats  |

## Notes for extending this into a fuller portfolio piece

- Swap `demo_docs.py` for real documents from a domain you know (legal,
  finance, support tickets) — the pipeline and tracing layer don't change.
- The mock LLM in `llm.py` is a good place to look if you want to add more
  injected failure modes — each one is a small, explicit function.
- `analyzer.py`'s `QUALITY_DROP_THRESHOLD` controls how aggressively the
  backward analyzer flags a step as the root cause; tune it once you're
  running against a real judge model.
- OpenTelemetry: the spec's tech-stack table calls for OTel spans. This repo
  implements the same span/trace *data model* (see `models.py`) with a
  lightweight custom recorder for portability; swapping the `traced_step`
  decorator's internals to also emit real OTel spans (exported to Jaeger/
  Honeycomb/etc.) is a natural next step and a good thing to mention in an
  interview.
