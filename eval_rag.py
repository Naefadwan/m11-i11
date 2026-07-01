"""RAG grounding-rate evaluation harness for the M11 Integration.

Methodology (RAG grounding rate -- citation-resolves-to-retrieved-chunk):

Filter to the question_ids in the gold fixture (`data/rag_questions.json`).
For each question: (i) call POST /rag/answer; (ii) read the candidate set
from the response's `retrieved` field (each entry carries a `chunk_id`).
A response is grounded iff (a) `response.citations` has length >= 1, AND
(b) every `chunk_id` in `response.citations` is in the candidate set for
the same question. Decline-exclusion: if
`response.answer` is exactly the canonical decline string (case-sensitive,
punctuation-sensitive, exact match against "I cannot answer this from the
available sources."), the question is excluded from the denominator (counted
as "declined", not "ungrounded"). Aggregate as grounding rate = grounded /
(total - declined). Threshold floor: grounding rate >= 0.85. Edge case: if
every question declines, the denominator is 0; the report writes `0.0 (all
declined)` rather than dividing by zero.

This methodology paragraph appears verbatim in the integration spec, the
learner Integration Task page, and this docstring -- per the Evaluation
Methodology Rule.
"""

import json
import os
from typing import Tuple

import httpx

from lib.grounding_scorer import is_decline, is_grounded


API_URL = os.environ.get("API_URL", "http://localhost:8000")
FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "data", "rag_questions.json")


def load_fixture():
    """Return the gold fixture as a list of {question_id, question, k, ...}."""
    with open(FIXTURE_PATH) as fh:
        return json.load(fh)


def run() -> Tuple[float, list]:
    """Run the harness end-to-end. Returns (grounding_rate, per_question_results)."""
    fixture = load_fixture()
    per_question_results = []
    grounded = 0
    answered = 0

    for q in fixture:
        qid = q["question_id"]
        question = q["question"]
        k = q["k"]
        result = {
            "question_id": qid,
            "question": question,
        }

        resp = httpx.post(
            f"{API_URL}/rag/answer",
            json={"question": question, "k": k},
            timeout=30.0,
        )
        resp.raise_for_status()
        body = resp.json()

        if is_decline(body):
            result["status"] = "declined"
            result["grounded"] = None
            per_question_results.append(result)
            continue

        answered += 1
        candidate_ids = [entry["chunk_id"] for entry in body.get("retrieved", [])]
        g = is_grounded(body, candidate_ids)
        result["grounded"] = g
        result["status"] = "answered"
        result["citations"] = body.get("citations", [])
        result["retrieved"] = body.get("retrieved", [])
        result["answer"] = body.get("answer", "")
        if g:
            grounded += 1
        per_question_results.append(result)

    grounding_rate = grounded / answered if answered > 0 else 0.0
    return grounding_rate, per_question_results
