"""
Phase 3: Backward Trace Analyzer.

When a trace is flagged as failed, walk backward through its spans. At each
step, use an LLM-as-judge to score whether that step's output is a
reasonable transformation of its input. The first step (in forward order)
whose quality score drops significantly is the diagnosed root cause. We then
categorize the failure and build a structured evidence chain.
"""
from __future__ import annotations

import json
from typing import List, Optional

from .llm import LLMClient
from .models import (
    FailureCategory,
    RootCauseDiagnosis,
    Span,
    StepJudgement,
    Trace,
)

_llm = LLMClient()

JUDGE_SYSTEM = (
    "You are an AI pipeline judge. Given a pipeline STEP's input and output, "
    "score (1-5) whether the output is a reasonable, faithful transformation "
    "of the input, with no hallucinated or dropped information. Respond ONLY "
    'as JSON: {"quality_score": int, "reasoning": str}'
)

QUALITY_DROP_THRESHOLD = 3  # score <= this is considered a significant drop


def _judge_span(span: Span, original_doc_text: str) -> StepJudgement:
    user_prompt = (
        f"STEP: {span.step_name}\n"
        f"ORIGINAL_DOCUMENT_TEXT:\n{original_doc_text}\n\n"
        f"STEP_INPUT:\n{json.dumps(span.input)}\n\n"
        f"STEP_OUTPUT:\n{json.dumps(span.output)}"
    )
    result = _llm.complete(JUDGE_SYSTEM, user_prompt)
    data = json.loads(result.content)
    return StepJudgement(
        step_name=span.step_name,
        span_id=span.span_id,
        quality_score=data["quality_score"],
        reasoning=data["reasoning"],
    )


def _categorize(root_span: Optional[Span], all_judgements: List[StepJudgement],
                 trace: Trace) -> FailureCategory:
    if root_span is None:
        return FailureCategory.NONE

    step = root_span.step_name
    reasoning_text = " ".join(j.reasoning.lower() for j in all_judgements)

    if step == "extraction":
        return FailureCategory.EXTRACTION_HALLUCINATION
    if step == "classification":
        return FailureCategory.MISCLASSIFICATION
    if step == "summarization":
        if "dropped" in reasoning_text or "context" in reasoning_text or "carried through" in reasoning_text:
            return FailureCategory.CONTEXT_LOSS
        if "ignored" in reasoning_text or "instructions" in reasoning_text or "generic" in reasoning_text:
            return FailureCategory.PROMPT_FAILURE
        return FailureCategory.CONTEXT_LOSS

    # If a later step's *input* looks fine but its *output* is bad, and the
    # step immediately before it scored well, this is a propagation error.
    return FailureCategory.PROPAGATION_ERROR


def diagnose(trace: Trace) -> RootCauseDiagnosis:
    """Walk the trace's spans forward (intake -> ... -> summarization),
    judging each one, and pick the FIRST step with a significant quality
    drop as the root cause (earliest failure = root cause, since later
    problems are often just propagation of the first one)."""
    original_text = trace.spans[0].input.get("raw_text", "") if trace.spans else ""

    judgements: List[StepJudgement] = []
    root_span: Optional[Span] = None

    for span in trace.spans:
        if span.step_name == "intake":
            continue  # pass-through step, not judged
        judgement = _judge_span(span, original_text)
        judgements.append(judgement)
        if root_span is None and judgement.quality_score <= QUALITY_DROP_THRESHOLD:
            root_span = span

    category = _categorize(root_span, judgements, trace)

    if root_span is None:
        explanation = (
            "No step showed a significant quality drop relative to its input. "
            "The flagged output may reflect a labeling disagreement rather than "
            "a pipeline defect -- consider reviewing the human correction."
        )
    else:
        j = next(jg for jg in judgements if jg.span_id == root_span.span_id)
        explanation = (
            f"Step '{root_span.step_name}' produced output that diverges from "
            f"a faithful transformation of its input (quality {j.quality_score}/5): "
            f"{j.reasoning}"
        )
        # Note downstream propagation if later steps also scored low
        downstream = [
            jg for jg in judgements
            if jg.span_id != root_span.span_id and jg.quality_score <= QUALITY_DROP_THRESHOLD
        ]
        if downstream:
            steps = ", ".join(d.step_name for d in downstream)
            explanation += f" This error propagated forward into: {steps}."

    return RootCauseDiagnosis(
        trace_id=trace.trace_id,
        root_cause_span_id=root_span.span_id if root_span else None,
        root_cause_step=root_span.step_name if root_span else None,
        category=category,
        explanation=explanation,
        evidence=judgements,
    )
