"""
The 4-step document-processing pipeline.

Each step is a clean, isolated, typed function wrapped with @traced_step so
instrumentation is a single decorator line. Steps communicate through
Pydantic models only (never raw dicts) so tracing/diffing is meaningful.
"""
from __future__ import annotations

import json

from .llm import LLMClient
from .models import (
    ClassificationOutput,
    DocumentInput,
    DocType,
    ExtractionOutput,
    SummaryOutput,
)
from .tracing import traced_step

_llm = LLMClient()


def _call_and_stash(fn_ref, system_prompt: str, user_prompt: str):
    """Run the LLM and stash the raw result on the calling function object,
    so the @traced_step decorator can pull prompt/response/tokens into the span."""
    result = _llm.complete(system_prompt, user_prompt)
    fn_ref._last_llm_result = result
    return result


# --------------------------------------------------------------------------
# Step 1: Intake
# --------------------------------------------------------------------------

@traced_step("intake")
def intake(input_data: DocumentInput) -> DocumentInput:
    # Intake is intentionally a pass-through / light validation step.
    # It still gets a span so the trace shows the full lifecycle, including
    # a natural place to add virus scanning, format sniffing, etc. later.
    if not input_data.raw_text.strip():
        raise ValueError("Empty document")
    return input_data


# --------------------------------------------------------------------------
# Step 2: Extraction
# --------------------------------------------------------------------------

EXTRACTION_SYSTEM = (
    "You extract structured entities (names, dates, amounts, key terms) from "
    "a raw document. Also output a confidence score (1-5) for your own "
    "response, where 5 means you are certain every entity is present "
    "verbatim in the source text. Respond ONLY as JSON: "
    '{"entities": [{"name": str, "type": str, "value": str}], '
    '"confidence": int, "notes": str|null}'
)


@traced_step("extraction")
def extract(input_data: DocumentInput) -> ExtractionOutput:
    user_prompt = input_data.raw_text
    result = _call_and_stash(extract, EXTRACTION_SYSTEM, user_prompt)
    data = json.loads(result.content)
    return ExtractionOutput(**data)


# --------------------------------------------------------------------------
# Step 3: Classification
# --------------------------------------------------------------------------

CLASSIFICATION_SYSTEM = (
    "You classify the document type as one of: contract, invoice, report, "
    "correspondence. Also output a confidence score (1-5). Respond ONLY as "
    'JSON: {"doc_type": str, "confidence": int, "reasoning": str}'
)


@traced_step("classification")
def classify(input_data: DocumentInput) -> ClassificationOutput:
    result = _call_and_stash(classify, CLASSIFICATION_SYSTEM, input_data.raw_text)
    data = json.loads(result.content)
    return ClassificationOutput(**data)


# --------------------------------------------------------------------------
# Step 4: Summarization
# --------------------------------------------------------------------------

SUMMARIZATION_SYSTEM = (
    "You generate a structured summary of a document, tailored to its "
    "document type, using the entities already extracted. Also output a "
    "confidence score (1-5). Respond ONLY as JSON: "
    '{"summary": str, "key_points": [str], "confidence": int}'
)


class SummarizationInput(DocumentInput):
    """Composite input so the span shows exactly what summarization saw:
    the raw text AND the upstream extraction/classification results."""
    doc_type: str
    entities: list


@traced_step("summarization")
def summarize(input_data: SummarizationInput) -> SummaryOutput:
    context = {
        "doc_type": input_data.doc_type,
        "entities": input_data.entities,
    }
    user_prompt = (
        input_data.raw_text
        + "\n\nCONTEXT_JSON::"
        + json.dumps(context)
    )
    result = _call_and_stash(summarize, SUMMARIZATION_SYSTEM, user_prompt)
    data = json.loads(result.content)
    return SummaryOutput(**data)


# --------------------------------------------------------------------------
# Full pipeline runner
# --------------------------------------------------------------------------

def run_pipeline(doc: DocumentInput):
    """Runs all 4 steps against an already-started trace (see tracing.start_trace).
    Returns (final_output_dict, overall_confidence_avg)."""
    intake(doc)
    extraction = extract(doc)
    classification = classify(doc)

    summ_input = SummarizationInput(
        **doc.model_dump(),
        doc_type=classification.doc_type.value,
        entities=[e.model_dump() for e in extraction.entities],
    )
    summary = summarize(summ_input)

    final_output = {
        "doc_type": classification.doc_type.value,
        "entities": [e.model_dump() for e in extraction.entities],
        "summary": summary.summary,
        "key_points": summary.key_points,
    }
    confidences = [extraction.confidence, classification.confidence, summary.confidence]
    avg_confidence = sum(confidences) / len(confidences)
    min_confidence = min(confidences)
    return final_output, avg_confidence, min_confidence
