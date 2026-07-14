"""
Phase 5: Feedback-to-Eval Loop.

- Confirming a root-cause diagnosis on a flagged trace auto-generates an
  EvalCase (original input, failing step, bad output, human correction,
  failure category) and appends it to the growing eval dataset.
- `run_regression` re-runs the pipeline on every eval case's original input
  and checks whether the previously-failing step now produces a
  higher-quality output, tracking resolved vs. still-failing over time.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import List, Optional

from .analyzer import _judge_span, QUALITY_DROP_THRESHOLD
from .models import DocumentInput, EvalCase, RegressionRunResult, Trace, now_iso
from .pipeline import run_pipeline
from .tracing import TraceStore, start_trace

EVAL_DIR = Path(__file__).resolve().parent.parent / "data" / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


class EvalStore:
    def __init__(self, trace_store: TraceStore, eval_dir: Path = EVAL_DIR):
        self.trace_store = trace_store
        self.eval_dir = eval_dir

    def create_from_flag(self, trace: Trace, human_correction: Optional[str] = None) -> Optional[EvalCase]:
        diag = trace.root_cause
        if diag is None or diag.root_cause_span_id is None:
            return None

        root_span = next(s for s in trace.spans if s.span_id == diag.root_cause_span_id)

        case = EvalCase(
            trace_id=trace.trace_id,
            doc_id=trace.doc_id,
            original_input=trace.spans[0].input,  # intake span input = raw DocumentInput
            failing_step=root_span.step_name,
            bad_output=root_span.output,
            corrected_output=human_correction,
            failure_category=diag.category,
        )
        path = self.eval_dir / f"{case.eval_id}.json"
        path.write_text(case.model_dump_json(indent=2))

        with self.trace_store._conn() as conn:
            conn.execute(
                """
                INSERT INTO eval_cases (eval_id, trace_id, doc_id, failing_step,
                                         failure_category, created_at, last_run_status, last_run_at)
                VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)
                """,
                (
                    case.eval_id, case.trace_id, case.doc_id, case.failing_step,
                    case.failure_category.value, case.created_at,
                ),
            )
            conn.commit()
        return case

    def list_cases(self) -> List[EvalCase]:
        cases = []
        for path in sorted(self.eval_dir.glob("*.json")):
            cases.append(EvalCase.model_validate_json(path.read_text()))
        return cases

    def _save(self, case: EvalCase) -> None:
        path = self.eval_dir / f"{case.eval_id}.json"
        path.write_text(case.model_dump_json(indent=2))
        with self.trace_store._conn() as conn:
            conn.execute(
                """
                UPDATE eval_cases SET last_run_status = ?, last_run_at = ?
                WHERE eval_id = ?
                """,
                (case.last_run_status, case.last_run_at, case.eval_id),
            )
            conn.commit()

    def run_regression(self) -> RegressionRunResult:
        """Re-run the pipeline for every accumulated eval case's original
        input, judge the previously-failing step again, and record whether
        it's now resolved or still failing."""
        cases = self.list_cases()
        resolved = 0
        still_failing = 0

        for case in cases:
            doc = DocumentInput(**case.original_input)
            trace = start_trace(doc.doc_id, doc.filename)
            try:
                run_pipeline(doc)
            except Exception:
                pass

            matching_span = next(
                (s for s in trace.spans if s.step_name == case.failing_step), None
            )
            if matching_span is None:
                case.last_run_status = "still_failing"
            else:
                original_text = trace.spans[0].input.get("raw_text", "")
                judgement = _judge_span(matching_span, original_text)
                if judgement.quality_score > QUALITY_DROP_THRESHOLD:
                    case.last_run_status = "resolved"
                    resolved += 1
                else:
                    case.last_run_status = "still_failing"
                    still_failing += 1

            case.last_run_at = now_iso()
            self._save(case)

        return RegressionRunResult(
            total_cases=len(cases),
            resolved=resolved,
            still_failing=still_failing,
        )

    def history(self) -> List[dict]:
        """Return per-case last-run status list, used to draw the 'known
        issues resolved over time' trend line on the dashboard."""
        return [
            {
                "eval_id": c.eval_id,
                "failure_category": c.failure_category.value,
                "failing_step": c.failing_step,
                "created_at": c.created_at,
                "last_run_status": c.last_run_status,
                "last_run_at": c.last_run_at,
            }
            for c in self.list_cases()
        ]
