# Architecture

## One-line pitch

An observability system that reduces mean time to root cause for AI
pipeline failures from hours of manual debugging to seconds of automated
diagnosis.

## System diagram

```
                              ┌────────────────────────────────────────────┐
                              │              4-STEP PIPELINE                │
   raw document ───────────▶ │  Intake → Extraction → Classification →     │
                              │              Summarization                  │
                              └───────────────────┬──────────────────────┘
                                                   │  every step wrapped in
                                                   │  @traced_step
                                                   ▼
                              ┌────────────────────────────────────────────┐
                              │               TRACING LAYER                 │
                              │  Span: step name, input, output, prompt,    │
                              │  raw response, tokens, latency, confidence  │
                              │  Trace: doc_id, spans[], final_output,      │
                              │  status, final_score                       │
                              │                                             │
                              │  persisted as ──▶ JSON file (human-readable)│
                              │              └──▶ SQLite index (queryable)  │
                              └───────────────────┬──────────────────────┘
                                                   │
                        ┌──────────────────────────┼──────────────────────────┐
                        ▼                                                     ▼
        ┌───────────────────────────────┐                    ┌───────────────────────────────┐
        │   BACKWARD TRACE ANALYZER      │                    │      TRACE EXPLORER (UI)       │
        │   (triggered on "flag")        │                    │  pipeline chain, node click →   │
        │                                 │                    │  evidence card, diff view,      │
        │  walk spans forward, judge      │◀── flag bad output │  flag button                    │
        │  each with LLM-as-judge,        │                    │                                 │
        │  first quality drop = root      │                    │  analytics dashboard:           │
        │  cause. Categorize into:        │                    │  failure rate, by step,         │
        │  - extraction hallucination     │                    │  by category, trend line        │
        │  - misclassification            │                    └───────────────┬───────────────┘
        │  - propagation error            │                                    │
        │  - prompt failure               │                confirm diagnosis   │
        │  - context loss                 │────────────────────────────────────┘
        └────────────────┬───────────────┘
                          │ human confirms
                          ▼
        ┌───────────────────────────────┐
        │     FEEDBACK-TO-EVAL LOOP      │
        │  auto-creates EvalCase:         │
        │  original input, failing step,  │
        │  bad output, human correction,  │
        │  failure category               │
        │                                 │
        │  regression runner: re-executes │
        │  every eval case, tracks         │
        │  resolved vs. still-failing      │
        │  over time                       │
        └───────────────────────────────┘
```

## Why each layer exists

**Typed pipeline steps.** Every step takes and returns a Pydantic model,
never a raw dict. This isn't incidental — it's what makes tracing and
diffing meaningful later. A span whose input/output are real schemas can be
diffed field-by-field; a span whose input/output are opaque strings can only
ever be eyeballed.

**One decorator, full instrumentation.** `@traced_step("extraction")` on a
plain function gets you input/output capture, LLM prompt/response capture,
latency, confidence, and error handling for free. Adding a 5th pipeline step
later costs one line of instrumentation, not a rewrite of the tracing logic.

**Dual persistence (JSON + SQLite).** Traces are stored as complete,
self-contained JSON files — you can `cat` one and read exactly what
happened, and they're git-friendly for regression-testing against known
traces. SQLite indexes the same data (trace_id, status, final_score,
root-cause category/step) so the dashboard's aggregate queries don't need to
load every JSON file into memory.

**LLM-as-judge, not just confidence thresholds.** Self-reported confidence
scores from the pipeline steps are a useful *first signal* (they're captured
and shown in the trace explorer), but they're the model grading its own
homework. The backward analyzer instead asks a judge model, for each step in
isolation, "is this output a reasonable transformation of this input?" —
which catches hallucinations and dropped context that a confident-sounding
model wouldn't flag about itself.

**Root cause = first failure, not last.** The analyzer walks spans in
*forward* pipeline order and stops at the first significant quality drop.
This deliberately avoids the common trap of blaming the last step (usually
summarization) when the actual defect was introduced upstream (usually
extraction) and simply propagated forward. The diagnosis explicitly notes
downstream propagation separately from the root cause.

**Confirm-before-eval.** A diagnosis is a hypothesis, not ground truth. Nothing
enters the regression eval dataset until a human confirms it (optionally
attaching the corrected output) — this keeps the eval set trustworthy as it
grows, rather than accumulating the analyzer's own mistakes.

**Mock LLM mode.** The tool is meant to be run, not just read. Without an
API key, `llm.py` falls back to a deterministic offline mock that does real
keyword/regex extraction, classification, and judging, and reproduces the
same five failure modes on cue via inline `[[FAIL:...]]` markers in the demo
corpus. This means the entire flow — including root-cause diagnosis and the
eval loop — is fully exercisable with zero API cost and zero network
dependency, which matters both for local development and for anyone
evaluating this repo without wanting to hand over an API key first.

## Failure taxonomy

| Category | Definition | Where it shows up in this repo |
|---|---|---|
| Extraction hallucination | Extracted entity doesn't appear in the source text | injected via `[[FAIL:no_dates]]`, `[[FAIL:mixed_currency]]` |
| Misclassification | Wrong document type assigned | injected via `[[FAIL:ambiguous_category]]` |
| Propagation error | An upstream step was correct but a downstream step misinterpreted its (correct) output | inferred when a later step scores low despite a clean upstream span |
| Prompt failure | The model ignored its instructions | injected via `[[FAIL:prompt_failure]]` |
| Context loss | Information present earlier in the pipeline was dropped by a later step | injected via `[[FAIL:context_loss]]` |

## What I'd do next with more time

- Swap the custom span recorder for real OpenTelemetry spans exported to a
  backend like Honeycomb or Jaeger, so this plugs into existing observability
  infra instead of its own SQLite index.
- Add a diff view that renders per-field diffs (not just side-by-side JSON)
  against the human-corrected output.
- Support pipelines defined as a DAG instead of a fixed 4-step chain, so the
  backward analyzer can trace across branches, not just a line.
