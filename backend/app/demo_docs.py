"""
Phase 1.3 + Phase 6.1: realistic documents, including deliberately broken
ones, used both for local pipeline testing and for the portfolio demo run
(50 documents, 8-10 failures across different categories).
"""
from __future__ import annotations

import random
from typing import List

from .models import DocumentInput, new_id

CONTRACT_CLEAN = """SERVICE AGREEMENT

This Service Agreement ("Agreement") is entered into as of January 15, 2024,
by and between Alden Ridge Consulting Inc. ("Provider") and Marlowe & Voss LLC
("Client"). The parties hereby agree to the following terms.

1. Term. This Agreement shall commence on the Effective Date and continue for
twelve (12) months, unless earlier terminated.
2. Fees. Client shall pay Provider $18,500.00 upon execution and $18,500.00
upon completion of milestone two.
3. Governing Law. This Agreement shall be governed by the laws of the State
of Delaware.

Signed,
Dr. Elena Marsh, Provider
Mr. Thomas Reyes, Client
"""

CONTRACT_NO_DATES = """MASTER SERVICES AGREEMENT

This Master Services Agreement ("Agreement") is entered into by and between
Kestrel Analytics Inc. ("Provider") and Halden Grove Corp. ("Client"). The
parties hereby agree that Provider shall perform the services described in
Exhibit A. Fees shall be $42,000.00, payable in accordance with the payment
schedule set forth in Exhibit B. This Agreement shall remain in effect until
terminated by either party with written notice.

Signed,
Ms. Priya Nair, Provider
Mr. Daniel Ostrowski, Client

[[FAIL:no_dates]]
"""

INVOICE_CLEAN = """INVOICE

Invoice Number: INV-88213
Bill To: Northgate Robotics Corp.
Date: March 3, 2024
Amount Due: $6,750.00
Payment Terms: Net 30

Description: Consulting services rendered for Q1 automation review.
"""

INVOICE_MIXED_CURRENCY = """INVOICE

Invoice Number: INV-90512
Bill To: Solenne Import Co.
Date: April 9, 2024
Line 1: Freight handling - $1,200.00
Line 2: Customs clearance - €340.00
Line 3: Local delivery - £95.00
Amount Due: mixed currency, see lines above
Payment Terms: Net 45

[[FAIL:mixed_currency]]
"""

REPORT_CLEAN = """QUARTERLY PERFORMANCE REPORT

Executive Summary: This report presents findings from Q1 2024 analysis of
regional sales performance. Revenue grew 12% quarter-over-quarter, driven
primarily by the northeast region.

Findings: Analysis shows customer retention improved to 91%, up from 87%
in the prior quarter. The report recommends continued investment in the
customer success team.

Prepared by: Vantage Insights Inc.
Date: February 20, 2024
"""

CORRESPONDENCE_CLEAN = """Dear Ms. Whitfield,

Re: Renewal of our service agreement

I hope this letter finds you well. I'm writing to confirm that we would
like to proceed with renewing our agreement for another term, effective
May 1, 2024. Please let us know if you require any additional information
from our side.

Sincerely,
Mr. Owen Castellanos
Brightline Partners Inc.
"""

AMBIGUOUS_CONTRACT_REPORT = """PROJECT ENGAGEMENT SUMMARY

This document summarizes the engagement between Fennimore Strategy Corp. and
the Client under the terms of the agreement dated June 5, 2024. Findings from
the initial analysis show the project is tracking to schedule. The parties
hereby agree that a formal report will be issued quarterly to review
progress. Executive summary: milestones one and two are complete.

[[FAIL:ambiguous_category]]
"""

CONTEXT_LOSS_REPORT = """QUARTERLY PERFORMANCE REPORT

Executive Summary: This report presents findings from Q2 2024 analysis for
Harrow & Fenwick Corp. Revenue reached $210,000.00 as of July 18, 2024.
Findings show three new enterprise accounts were signed: Delacroix Systems,
Northbrook Analytics, and Wrenfield Corp. The report recommends expanding
the sales team by two headcount in Q3.

[[FAIL:context_loss]]
"""

PROMPT_FAILURE_INVOICE = """INVOICE

Invoice Number: INV-77410
Bill To: Ashgrove Manufacturing Inc.
Date: August 2, 2024
Amount Due: $14,300.00
Payment Terms: Net 15

Description: Equipment lease for Q3, covering units delivered per PO-2291.

[[FAIL:prompt_failure]]
"""

_TEMPLATES = [
    ("contract", CONTRACT_CLEAN, None),
    ("contract", CONTRACT_NO_DATES, "extraction_hallucination"),
    ("invoice", INVOICE_CLEAN, None),
    ("invoice", INVOICE_MIXED_CURRENCY, "extraction_hallucination"),
    ("report", REPORT_CLEAN, None),
    ("correspondence", CORRESPONDENCE_CLEAN, None),
    ("ambiguous", AMBIGUOUS_CONTRACT_REPORT, "misclassification"),
    ("report", CONTEXT_LOSS_REPORT, "context_loss"),
    ("invoice", PROMPT_FAILURE_INVOICE, "prompt_failure"),
]


def generate_corpus(n: int = 50, seed: int = 42) -> List[DocumentInput]:
    """Generate n documents. Guarantees each of the failure templates appears
    at least once (covering the 8-10 failures target from the spec), then
    fills the remainder with randomly repeated clean/failure templates with
    light variation so traces aren't byte-identical."""
    rng = random.Random(seed)
    docs: List[DocumentInput] = []

    # Ensure every template (clean + each failure mode) appears once first.
    for doc_type, text, failure in _TEMPLATES:
        docs.append(
            DocumentInput(
                doc_id=new_id("doc"),
                filename=f"{doc_type}_{new_id('f')}.txt",
                raw_text=text,
                injected_failure=failure,
            )
        )

    # Fill the rest by resampling templates with small perturbations.
    while len(docs) < n:
        doc_type, text, failure = rng.choice(_TEMPLATES)
        variant_text = text.replace(
            "INV-", f"INV-{rng.randint(10000, 99999)}-"
        ) if "INV-" in text else text
        docs.append(
            DocumentInput(
                doc_id=new_id("doc"),
                filename=f"{doc_type}_{new_id('f')}.txt",
                raw_text=variant_text,
                injected_failure=failure,
            )
        )

    rng.shuffle(docs)
    return docs[:n]
