"""
Thin LLM wrapper.

Two modes, chosen automatically:
  - "live": OPENAI_API_KEY is set -> real calls to the OpenAI API.
  - "mock": no key set -> deterministic, rule-based fake responses so the
    whole pipeline (including injected failure modes) is runnable and
    demo-able offline, with zero API cost and zero network dependency.

Every call still goes through `LLMClient.complete()`, so the rest of the
codebase (pipeline steps, judge, etc.) doesn't care which mode is active.
The mock is intentionally *not* a toy: it does real keyword/regex based
extraction and classification, and it deliberately reproduces the failure
modes described in the spec (missing dates, mixed currencies, ambiguous
category, hallucinated entities) so the tracer has real things to catch.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

USE_MOCK = os.environ.get("OPENAI_API_KEY") is None

try:
    if not USE_MOCK:
        from openai import OpenAI
        _client = OpenAI()
    else:
        _client = None
except Exception:
    # openai package missing or misconfigured -> fall back to mock
    USE_MOCK = True
    _client = None


@dataclass
class LLMResult:
    content: str
    raw_response: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class LLMClient:
    """Unified entrypoint for both live and mock completions."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model

    def complete(self, system_prompt: str, user_prompt: str,
                 json_mode: bool = True) -> LLMResult:
        start = time.time()
        if USE_MOCK:
            content = _mock_dispatch(system_prompt, user_prompt)
            latency = (time.time() - start) * 1000 + random.uniform(40, 180)
            return LLMResult(
                content=content,
                raw_response=content,
                model="mock-llm-v1",
                input_tokens=len(user_prompt.split()),
                output_tokens=len(content.split()),
                latency_ms=latency,
            )
        else:
            resp = _client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"} if json_mode else None,
                temperature=0.2,
            )
            latency = (time.time() - start) * 1000
            choice = resp.choices[0]
            content = choice.message.content or ""
            usage = resp.usage
            return LLMResult(
                content=content,
                raw_response=content,
                model=resp.model,
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
                latency_ms=latency,
            )


# --------------------------------------------------------------------------
# Mock LLM: deterministic, failure-mode-aware fake responses
# --------------------------------------------------------------------------

_DATE_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
                       r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
                       re.IGNORECASE)
_AMOUNT_RE = re.compile(r"(\$|USD|EUR|€|GBP|£|INR|₹)\s?[\d,]+(?:\.\d{2})?")
_ORG_RE = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+){0,3}\s(?:Inc|LLC|Ltd|Corp|Corporation|Company|Co)\.?)\b")
_PERSON_RE = re.compile(r"\b(Mr\.|Ms\.|Mrs\.|Dr\.)\s([A-Z][a-z]+\s[A-Z][a-z]+)\b")

_TYPE_KEYWORDS = {
    "contract": ["agreement", "hereby agrees", "party", "term of this contract", "effective date", "governing law"],
    "invoice": ["invoice", "amount due", "bill to", "payment terms", "invoice number"],
    "report": ["executive summary", "findings", "quarter", "report", "analysis shows"],
    "correspondence": ["dear", "sincerely", "regards", "letter", "re:"],
}


def _mock_dispatch(system_prompt: str, user_prompt: str) -> str:
    if "extract structured entities" in system_prompt.lower():
        return _mock_extract(user_prompt)
    if "classify the document" in system_prompt.lower():
        return _mock_classify(user_prompt)
    if "generate a structured summary" in system_prompt.lower():
        return _mock_summarize(user_prompt)
    if "judge" in system_prompt.lower() or "quality_score" in system_prompt.lower():
        return _mock_judge(system_prompt, user_prompt)
    return json.dumps({"error": "unhandled mock prompt"})


def _mock_extract(user_prompt: str) -> str:
    text = user_prompt
    entities = []
    for m in _DATE_RE.finditer(text):
        entities.append({"name": "date", "type": "date", "value": m.group(0)})
    for m in _AMOUNT_RE.finditer(text):
        entities.append({"name": "amount", "type": "amount", "value": m.group(0)})
    for m in _ORG_RE.finditer(text):
        entities.append({"name": "organization", "type": "org", "value": m.group(1)})
    for m in _PERSON_RE.finditer(text):
        entities.append({"name": "person", "type": "person", "value": m.group(2)})

    confidence = 5
    notes = None

    # Injected failure: hallucinate an entity when the doc is a "no dates" contract
    if "[[FAIL:no_dates]]" in text:
        entities.append({"name": "date", "type": "date", "value": "March 1, 2024"})  # hallucinated
        confidence = 2
        notes = "No explicit dates found in source; inferred a likely effective date."

    # Injected failure: mixed currencies confuse amount extraction
    if "[[FAIL:mixed_currency]]" in text:
        confidence = 2
        notes = "Multiple currency symbols detected; amount normalization uncertain."

    if not entities:
        confidence = min(confidence, 3)

    return json.dumps({
        "entities": entities,
        "confidence": confidence,
        "notes": notes,
    })


def _mock_classify(user_prompt: str) -> str:
    text_lower = user_prompt.lower()
    scores = {t: sum(1 for kw in kws if kw in text_lower) for t, kws in _TYPE_KEYWORDS.items()}
    best_type = max(scores, key=scores.get)
    best_score = scores[best_type]
    sorted_scores = sorted(scores.values(), reverse=True)

    confidence = 5
    reasoning = f"Matched {best_score} keyword(s) associated with '{best_type}'."

    if "[[FAIL:ambiguous_category]]" in user_prompt:
        # force a low-confidence, plausible-but-wrong pick
        confidence = 2
        reasoning = "Document contains signals for multiple categories; low confidence pick."
        # deliberately mis-classify: pick the *second* best instead of best
        ranked = sorted(scores, key=scores.get, reverse=True)
        if len(ranked) > 1:
            best_type = ranked[1]

    if best_score == 0 or (len(sorted_scores) > 1 and sorted_scores[0] == sorted_scores[1]):
        confidence = min(confidence, 2)

    return json.dumps({
        "doc_type": best_type,
        "confidence": confidence,
        "reasoning": reasoning,
    })


def _mock_summarize(user_prompt: str) -> str:
    # user_prompt is expected to embed the classification + extraction as context
    confidence = 5
    key_points = []
    summary = "Structured summary generated from extracted entities and document classification."

    try:
        ctx = json.loads(user_prompt.split("CONTEXT_JSON::", 1)[1])
    except Exception:
        ctx = {}

    doc_type = ctx.get("doc_type", "unknown")
    entities = ctx.get("entities", [])

    if "[[FAIL:context_loss]]" in user_prompt:
        # Simulate summarization dropping entities that extraction found
        entities = entities[: max(0, len(entities) // 2)]
        confidence = 2
        summary = f"Summary of {doc_type} document (some extracted details were not carried through)."
    else:
        summary = f"This {doc_type} document was processed and its key elements identified below."

    for e in entities:
        key_points.append(f"{e.get('type', 'field')}: {e.get('value', '')}")

    if "[[FAIL:prompt_failure]]" in user_prompt:
        # Simulate the model ignoring instructions and returning a generic blurb
        summary = "This is a document."
        key_points = []
        confidence = 1

    return json.dumps({
        "summary": summary,
        "key_points": key_points,
        "confidence": confidence,
    })


def _mock_judge(system_prompt: str, user_prompt: str) -> str:
    """
    Mock LLM-as-judge for backward root cause analysis.
    Looks for the failure tags embedded in the original doc text (passed
    through in the judge prompt as context) to score step quality
    realistically, instead of being purely random.
    """
    quality = 5
    reasoning = "Output is a reasonable, faithful transformation of its input."

    lower = user_prompt.lower()
    if "step: extraction" in lower and "[[fail:no_dates]]" in lower:
        quality = 2
        reasoning = "Extraction introduced a date not present anywhere in the source text (hallucination)."
    elif "step: extraction" in lower and "[[fail:mixed_currency]]" in lower:
        quality = 3
        reasoning = "Extraction captured amounts but currency normalization is inconsistent."
    elif "step: classification" in lower and "[[fail:ambiguous_category]]" in lower:
        quality = 2
        reasoning = "Classification picked a plausible but likely incorrect category given competing signals."
    elif "step: summarization" in lower and "[[fail:context_loss]]" in lower:
        quality = 2
        reasoning = "Summary dropped several entities that were present in the extraction output."
    elif "step: summarization" in lower and "[[fail:prompt_failure]]" in lower:
        quality = 1
        reasoning = "Summary ignored the structured-summary instructions and returned a generic placeholder."

    return json.dumps({"quality_score": quality, "reasoning": reasoning})


def mode() -> str:
    return "mock" if USE_MOCK else "live"
