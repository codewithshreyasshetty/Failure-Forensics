from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import llm
from .analyzer import diagnose
from .demo_docs import generate_corpus
from .feedback import EvalStore
from .models import DocumentInput, TraceStatus
from .pipeline import run_pipeline
from .tracing import TraceStore, start_trace

app = FastAPI(title="Failure Forensics for AI Pipelines")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = TraceStore()
eval_store = EvalStore(store)

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------

class RunDocRequest(BaseModel):
    filename: str
    raw_text: str


class FlagRequest(BaseModel):
    human_correction: Optional[str] = None


class ConfirmRequest(BaseModel):
    confirmed: bool
    human_correction: Optional[str] = None


# --------------------------------------------------------------------------
# Pipeline execution
# --------------------------------------------------------------------------

def _execute(doc: DocumentInput) -> dict:
    trace = start_trace(doc.doc_id, doc.filename)
    try:
        final_output, avg_confidence, min_confidence = run_pipeline(doc)
        trace.final_output = final_output
        trace.final_score = round(avg_confidence, 2)
        trace.status = (
            TraceStatus.SUCCESS if min_confidence >= 4
            else TraceStatus.DEGRADED if min_confidence >= 3
            else TraceStatus.FAILURE
        )
    except Exception as e:  # noqa: BLE001
        trace.status = TraceStatus.FAILURE
        trace.final_output = {"error": str(e)}
    store.save_trace(trace)
    return trace.model_dump()


@app.post("/api/run")
def run_document(req: RunDocRequest):
    doc = DocumentInput(
        doc_id=f"doc_{abs(hash(req.filename + req.raw_text)) % 10**8}",
        filename=req.filename,
        raw_text=req.raw_text,
    )
    return _execute(doc)


@app.post("/api/demo/seed")
def seed_demo(n: int = 50):
    """Phase 6.1: process n demo documents (with injected failures) through
    the pipeline in one shot, to populate the dashboard for a demo."""
    docs = generate_corpus(n=n)
    results = []
    for doc in docs:
        results.append(_execute(doc))
    return {
        "processed": len(results),
        "failed_or_degraded": sum(1 for r in results if r["status"] != "success"),
    }


# --------------------------------------------------------------------------
# Trace browsing
# --------------------------------------------------------------------------

@app.get("/api/traces")
def list_traces(status: Optional[str] = None, flagged_only: bool = False):
    return store.list_traces(status=status, flagged_only=flagged_only)


@app.get("/api/traces/{trace_id}")
def get_trace(trace_id: str):
    trace = store.load_trace(trace_id)
    if trace is None:
        raise HTTPException(404, "trace not found")
    return trace.model_dump()


# --------------------------------------------------------------------------
# Flag -> diagnose -> confirm -> eval case (Phase 3 + Phase 5)
# --------------------------------------------------------------------------

@app.post("/api/traces/{trace_id}/flag")
def flag_trace(trace_id: str, req: FlagRequest):
    trace = store.load_trace(trace_id)
    if trace is None:
        raise HTTPException(404, "trace not found")
    trace.flagged = True
    diagnosis = diagnose(trace)
    trace.root_cause = diagnosis
    store.save_trace(trace)
    return trace.model_dump()


@app.post("/api/traces/{trace_id}/confirm")
def confirm_diagnosis(trace_id: str, req: ConfirmRequest):
    trace = store.load_trace(trace_id)
    if trace is None:
        raise HTTPException(404, "trace not found")
    if trace.root_cause is None:
        raise HTTPException(400, "trace has not been diagnosed yet")

    trace.root_cause.human_confirmed = req.confirmed
    trace.root_cause.human_correction = req.human_correction
    store.save_trace(trace)

    eval_case = None
    if req.confirmed:
        eval_case = eval_store.create_from_flag(trace, req.human_correction)

    return {
        "trace": trace.model_dump(),
        "eval_case": eval_case.model_dump() if eval_case else None,
    }


# --------------------------------------------------------------------------
# Eval dataset + regression tracking (Phase 5)
# --------------------------------------------------------------------------

@app.get("/api/eval/cases")
def list_eval_cases():
    return [c.model_dump() for c in eval_store.list_cases()]


@app.post("/api/eval/run_regression")
def run_regression():
    return eval_store.run_regression().model_dump()


@app.get("/api/eval/history")
def eval_history():
    return eval_store.history()


# --------------------------------------------------------------------------
# Analytics (Phase 5.3)
# --------------------------------------------------------------------------

@app.get("/api/analytics")
def analytics():
    data = store.analytics()
    data["llm_mode"] = llm.mode()
    return data


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_mode": llm.mode()}


# --------------------------------------------------------------------------
# Static frontend
# --------------------------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
