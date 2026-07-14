"""
Typed data models for the pipeline, the tracing layer, and the eval loop.

Keeping every intermediate object as a Pydantic model is what makes the
tracing layer meaningful: each span can serialize its input/output with a
real schema instead of an opaque blob of text.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------
# Pipeline step I/O
# --------------------------------------------------------------------------

class DocumentInput(BaseModel):
    doc_id: str
    filename: str
    raw_text: str
    injected_failure: Optional[str] = None  # ground-truth label for demo docs


class Entity(BaseModel):
    name: str
    type: str  # person, org, date, amount, term
    value: str


class ExtractionOutput(BaseModel):
    entities: List[Entity] = Field(default_factory=list)
    confidence: int = Field(ge=1, le=5)
    notes: Optional[str] = None


class DocType(str, Enum):
    CONTRACT = "contract"
    INVOICE = "invoice"
    REPORT = "report"
    CORRESPONDENCE = "correspondence"
    UNKNOWN = "unknown"


class ClassificationOutput(BaseModel):
    doc_type: DocType
    confidence: int = Field(ge=1, le=5)
    reasoning: Optional[str] = None


class SummaryOutput(BaseModel):
    summary: str
    key_points: List[str] = Field(default_factory=list)
    confidence: int = Field(ge=1, le=5)


# --------------------------------------------------------------------------
# Tracing layer
# --------------------------------------------------------------------------

class SpanStatus(str, Enum):
    SUCCESS = "success"
    DEGRADED = "degraded"
    ERROR = "error"


class LLMCall(BaseModel):
    prompt: str
    raw_response: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class Span(BaseModel):
    span_id: str = Field(default_factory=lambda: new_id("span"))
    step_name: str
    input: Dict[str, Any]
    output: Dict[str, Any]
    llm_call: Optional[LLMCall] = None
    confidence: Optional[int] = None
    status: SpanStatus = SpanStatus.SUCCESS
    error: Optional[str] = None
    latency_ms: float = 0.0
    started_at: str = Field(default_factory=now_iso)


class TraceStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    DEGRADED = "degraded"


class Trace(BaseModel):
    trace_id: str = Field(default_factory=lambda: new_id("trace"))
    doc_id: str
    filename: str
    spans: List[Span] = Field(default_factory=list)
    final_output: Optional[Dict[str, Any]] = None
    status: TraceStatus = TraceStatus.SUCCESS
    final_score: Optional[float] = None
    created_at: str = Field(default_factory=now_iso)
    flagged: bool = False
    root_cause: Optional["RootCauseDiagnosis"] = None


# --------------------------------------------------------------------------
# Backward trace analysis / root cause
# --------------------------------------------------------------------------

class FailureCategory(str, Enum):
    EXTRACTION_HALLUCINATION = "extraction_hallucination"
    MISCLASSIFICATION = "misclassification"
    PROPAGATION_ERROR = "propagation_error"
    PROMPT_FAILURE = "prompt_failure"
    CONTEXT_LOSS = "context_loss"
    NONE = "none"


class StepJudgement(BaseModel):
    step_name: str
    span_id: str
    quality_score: int = Field(ge=1, le=5)
    reasoning: str


class RootCauseDiagnosis(BaseModel):
    trace_id: str
    root_cause_span_id: Optional[str]
    root_cause_step: Optional[str]
    category: FailureCategory
    explanation: str
    evidence: List[StepJudgement] = Field(default_factory=list)
    diagnosed_at: str = Field(default_factory=now_iso)
    human_confirmed: Optional[bool] = None
    human_correction: Optional[str] = None


# --------------------------------------------------------------------------
# Feedback -> eval loop
# --------------------------------------------------------------------------

class EvalCase(BaseModel):
    eval_id: str = Field(default_factory=lambda: new_id("eval"))
    trace_id: str
    doc_id: str
    original_input: Dict[str, Any]
    failing_step: str
    bad_output: Dict[str, Any]
    corrected_output: Optional[str] = None
    failure_category: FailureCategory
    created_at: str = Field(default_factory=now_iso)
    last_run_status: Optional[str] = None  # "still_failing" | "resolved"
    last_run_at: Optional[str] = None


class RegressionRunResult(BaseModel):
    run_id: str = Field(default_factory=lambda: new_id("run"))
    run_at: str = Field(default_factory=now_iso)
    total_cases: int
    resolved: int
    still_failing: int
