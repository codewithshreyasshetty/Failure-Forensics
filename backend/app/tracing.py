"""
Tracing layer.

- `traced_step` is a decorator: wrap any pipeline step function with it and
  you get automatic span capture (input, output, LLM call, confidence,
  latency, errors) for free. One line of code per step, per the spec.
- `TraceRecorder` is a simple contextvar-backed accumulator so steps can push
  spans onto the "current trace" without threading a trace object through
  every function signature.
- `TraceStore` persists traces as JSON files (human-readable, git-friendly)
  and indexes them in SQLite (trace_id, timestamp, status, final_score) for
  fast querying by the API / dashboard.
"""
from __future__ import annotations

import contextvars
import functools
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel

from .models import LLMCall, Span, SpanStatus, Trace, TraceStatus, now_iso

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRACE_DIR = DATA_DIR / "traces"
DB_PATH = DATA_DIR / "index.sqlite3"

TRACE_DIR.mkdir(parents=True, exist_ok=True)

_current_trace: contextvars.ContextVar[Optional[Trace]] = contextvars.ContextVar(
    "_current_trace", default=None
)


def start_trace(doc_id: str, filename: str) -> Trace:
    trace = Trace(doc_id=doc_id, filename=filename)
    _current_trace.set(trace)
    return trace


def get_current_trace() -> Trace:
    trace = _current_trace.get()
    if trace is None:
        raise RuntimeError("No active trace. Call start_trace() first.")
    return trace


def _serialize(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, BaseModel):
        return json.loads(obj.model_dump_json())
    if isinstance(obj, dict):
        return obj
    return {"value": obj}


def traced_step(step_name: str, extract_llm_call: Optional[Callable] = None):
    """
    Decorator that turns any `def step(input_model) -> output_model` function
    into a traced pipeline step. If the wrapped function stashes an LLMResult
    on `step._last_llm_result` (see pipeline.py), it's captured into the span
    automatically as prompt/response/tokens.
    """

    def decorator(fn: Callable):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            trace = get_current_trace()
            start = time.time()
            status = SpanStatus.SUCCESS
            error = None
            output_model = None
            llm_call = None
            confidence = None

            try:
                output_model = fn(*args, **kwargs)
                last_llm = getattr(fn, "_last_llm_result", None)
                if last_llm is not None:
                    llm_call = LLMCall(
                        prompt=last_llm.prompt,
                        raw_response=last_llm.raw_response,
                        model=last_llm.model,
                        input_tokens=last_llm.input_tokens,
                        output_tokens=last_llm.output_tokens,
                    )
                confidence = getattr(output_model, "confidence", None)
                if confidence is not None and confidence <= 2:
                    status = SpanStatus.DEGRADED
            except Exception as e:  # noqa: BLE001
                status = SpanStatus.ERROR
                error = str(e)

            latency_ms = (time.time() - start) * 1000
            input_arg = args[0] if args else kwargs.get("input_data")

            span = Span(
                step_name=step_name,
                input=_serialize(input_arg),
                output=_serialize(output_model) if output_model is not None else {},
                llm_call=llm_call,
                confidence=confidence,
                status=status,
                error=error,
                latency_ms=latency_ms,
            )
            trace.spans.append(span)

            if status == SpanStatus.ERROR:
                raise RuntimeError(f"Step '{step_name}' failed: {error}")

            return output_model

        return wrapper

    return decorator


class TraceStore:
    def __init__(self, db_path: Path = DB_PATH, trace_dir: Path = TRACE_DIR):
        self.db_path = db_path
        self.trace_dir = trace_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    doc_id TEXT,
                    filename TEXT,
                    timestamp TEXT,
                    status TEXT,
                    final_score REAL,
                    flagged INTEGER DEFAULT 0,
                    root_cause_category TEXT,
                    root_cause_step TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_cases (
                    eval_id TEXT PRIMARY KEY,
                    trace_id TEXT,
                    doc_id TEXT,
                    failing_step TEXT,
                    failure_category TEXT,
                    created_at TEXT,
                    last_run_status TEXT,
                    last_run_at TEXT
                )
                """
            )
            conn.commit()

    def save_trace(self, trace: Trace) -> None:
        path = self.trace_dir / f"{trace.trace_id}.json"
        path.write_text(trace.model_dump_json(indent=2))
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO traces (trace_id, doc_id, filename, timestamp, status,
                                     final_score, flagged, root_cause_category, root_cause_step)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    status=excluded.status,
                    final_score=excluded.final_score,
                    flagged=excluded.flagged,
                    root_cause_category=excluded.root_cause_category,
                    root_cause_step=excluded.root_cause_step
                """,
                (
                    trace.trace_id,
                    trace.doc_id,
                    trace.filename,
                    trace.created_at,
                    trace.status.value,
                    trace.final_score,
                    int(trace.flagged),
                    trace.root_cause.category.value if trace.root_cause else None,
                    trace.root_cause.root_cause_step if trace.root_cause else None,
                ),
            )
            conn.commit()

    def load_trace(self, trace_id: str) -> Optional[Trace]:
        path = self.trace_dir / f"{trace_id}.json"
        if not path.exists():
            return None
        return Trace.model_validate_json(path.read_text())

    def list_traces(self, status: Optional[str] = None, flagged_only: bool = False):
        query = "SELECT * FROM traces"
        clauses = []
        params: list = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if flagged_only:
            clauses.append("flagged = 1")
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp DESC"
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def analytics(self) -> Dict[str, Any]:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) c FROM traces").fetchone()["c"]
            failed = conn.execute(
                "SELECT COUNT(*) c FROM traces WHERE status != 'success'"
            ).fetchone()["c"]
            by_category = conn.execute(
                """
                SELECT root_cause_category as category, COUNT(*) as count
                FROM traces WHERE root_cause_category IS NOT NULL
                GROUP BY root_cause_category ORDER BY count DESC
                """
            ).fetchall()
            by_step = conn.execute(
                """
                SELECT root_cause_step as step, COUNT(*) as count
                FROM traces WHERE root_cause_step IS NOT NULL
                GROUP BY root_cause_step ORDER BY count DESC
                """
            ).fetchall()
            flagged = conn.execute(
                "SELECT COUNT(*) c FROM traces WHERE flagged = 1"
            ).fetchone()["c"]
        return {
            "total_traces": total,
            "failed_traces": failed,
            "failure_rate": round(failed / total, 3) if total else 0,
            "flagged_traces": flagged,
            "failures_by_category": [dict(r) for r in by_category],
            "failures_by_step": [dict(r) for r in by_step],
        }
