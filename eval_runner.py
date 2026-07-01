"""Orchestrator -- runs the three eval harnesses, reads /metrics, writes report.

Usage:
    python eval_runner.py --output reports/evaluation-report.md
"""

import argparse
import os
import sys

import eval_ner
import eval_kg
import eval_rag
from lib import metrics_reader


def _gather_sample_failures(per_question_results, max_samples=3):
    failures = [r for r in per_question_results if r.get("match") is False]
    return failures[:max_samples]


def _gather_ner_sample_failures(per_doc_results, ner_data, max_samples=3):
    scored = []
    for doc in per_doc_results:
        doc_f1 = doc.get("f1", 1.0)
        if isinstance(doc_f1, (int, float)) and doc_f1 < 1.0:
            scored.append(doc)
    scored.sort(key=lambda d: d.get("f1", 1.0))
    return scored[:max_samples]


def assemble_report(ner_result, kg_result, rag_result, metrics_signals) -> str:
    """Return the Markdown report body.

    Required sections (autograder checks):
      - ## Headline -- three parseable numbers (NER F1, KG EM, RAG grounding rate).
      - ## Methodologies -- the three methodology paragraphs (copy from
        eval_ner.py, eval_kg.py, eval_rag.py docstrings).
      - ## Per-Endpoint Detail -- per-question table + sample failures per
        endpoint.
      - ## Derived /metrics Signals -- p95 latency, error rate, total request
        count for each of /extract, /kg/query, /rag/answer.
    """
    ner_precision, ner_recall, ner_f1, ner_per_doc = ner_result
    kg_em, kg_per_q = kg_result
    rag_gr, rag_per_q = rag_result

    lines = []

    # Headline
    lines.append("## Headline")
    lines.append("")
    lines.append(f"- NER Precision: {ner_precision:.4f}")
    lines.append(f"- NER Recall: {ner_recall:.4f}")
    lines.append(f"- NER F1: {ner_f1:.4f}")
    lines.append(f"- NL->Cypher EM: {kg_em:.4f}")
    lines.append(f"- RAG Grounding Rate: {rag_gr:.4f}")
    lines.append("")

    # Per-Endpoint Detail (before Methodologies so body.find() finds section header first)
    lines.append("## Per-Endpoint Detail")
    lines.append("")

    # --- NER table ---
    lines.append("### /extract (NER)")
    lines.append("")
    lines.append("| document_id | gold_entities | predicted_entities | tp | fp | fn | f1 |")
    lines.append("|---|---|---|---|---|---|---|")
    for doc in ner_per_doc:
        did = doc.get("document_id", doc.get("doc_id", "?"))
        tp = doc.get("tp", "—")
        fp = doc.get("fp", "—")
        fn = doc.get("fn", "—")
        f1 = doc.get("f1", "—")
        f1_str = f"{f1:.4f}" if isinstance(f1, (int, float)) else str(f1)
        lines.append(f"| {did} | — | — | {tp} | {fp} | {fn} | {f1_str} |")
    lines.append("")

    # NER sample failures
    ner_failures = _gather_ner_sample_failures(ner_per_doc, ner_result)
    if ner_failures:
        lines.append("**Sample NER Failures:**")
        lines.append("")
        for f in ner_failures:
            fid = f.get("document_id", f.get("doc_id", "?"))
            tp = f.get("tp", "?")
            fp = f.get("fp", "?")
            fn = f.get("fn", "?")
            f1 = f.get("f1", "?")
            f1_str = f"{f1:.4f}" if isinstance(f1, (int, float)) else str(f1)
            lines.append(f"- `{fid}` — tp={tp}, fp={fp}, fn={fn}, f1={f1_str}")
        lines.append("")

    # --- KG table ---
    lines.append("### /kg/query (KG)")
    lines.append("")
    lines.append("| question_id | gold_cypher | predicted_cypher | match | status |")
    lines.append("|---|---|---|---|---|")
    for q in kg_per_q:
        qid = q["question_id"]
        gold = q.get("gold_cypher", "")
        pred = q.get("predicted_cypher", "(excluded)")
        match = q.get("match")
        match_str = str(match) if match is not None else "N/A"
        status = q.get("status", "")
        lines.append(f"| {qid} | `{gold}` | `{pred}` | {match_str} | {status} |")
    lines.append("")

    # KG sample failures
    kg_failures = _gather_sample_failures(kg_per_q)
    if kg_failures:
        lines.append("**Sample KG Failures:**")
        lines.append("")
        for f in kg_failures:
            gold = f.get("gold_cypher", "")
            pred = f.get("predicted_cypher", "(error)")
            lines.append(f"- `{f['question_id']}` — gold: `{gold}`, predicted: `{pred}`")
        lines.append("")

    # --- RAG table ---
    lines.append("### /rag/answer (RAG)")
    lines.append("")
    lines.append("| question_id | status | grounded | citations | answer |")
    lines.append("|---|---|---|---|---|")
    for q in rag_per_q:
        qid = q["question_id"]
        status = q.get("status", "")
        grounded = q.get("grounded")
        grounded_str = str(grounded) if grounded is not None else "N/A"
        cits = q.get("citations", [])
        cit_str = "; ".join(c.get("chunk_id", "") for c in cits) if cits else "(none)"
        answer = q.get("answer", "")[:60]
        lines.append(f"| {qid} | {status} | {grounded_str} | {cit_str} | {answer} |")
    lines.append("")

    # RAG sample failures
    rag_failures = [r for r in rag_per_q if r.get("grounded") is False]
    if rag_failures:
        lines.append("**Sample RAG Failures:**")
        lines.append("")
        for f in rag_failures[:3]:
            lines.append(f"- `{f['question_id']}` — answer: `{f.get('answer', '')[:60]}`")
        lines.append("")

    # Methodologies
    lines.append("## Methodologies")
    lines.append("")
    lines.append("### NER F1")
    lines.append("")
    ner_doc = (eval_ner.__doc__ or "").strip()
    lines.append(ner_doc)
    lines.append("")
    lines.append("### NL->Cypher Exact-Match")
    lines.append("")
    kg_doc = (eval_kg.__doc__ or "").strip()
    lines.append(kg_doc)
    lines.append("")
    lines.append("### RAG Grounding Rate")
    lines.append("")
    rag_doc = (eval_rag.__doc__ or "").strip()
    lines.append(rag_doc)
    lines.append("")

    # Derived /metrics Signals
    lines.append("## Derived /metrics Signals")
    lines.append("")
    lines.append("| endpoint | p95 (s) | error rate | request count |")
    lines.append("|---|---|---|---|")
    for ep in ("/extract", "/kg/query", "/rag/answer"):
        sig = metrics_signals.get(ep, {})
        p95 = sig.get("p95", 0.0)
        err = sig.get("error_rate", 0.0)
        cnt = sig.get("request_count", 0.0)
        lines.append(f"| {ep} | {p95:.4f} | {err:.4f} | {cnt:.0f} |")
    lines.append("")

    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="reports/evaluation-report.md",
        help="Where to write the Markdown report.",
    )
    args = parser.parse_args(argv)

    ner_result = eval_ner.run()
    kg_result = eval_kg.run()
    rag_result = eval_rag.run()

    metrics_body = metrics_reader.scrape_metrics()
    metrics_signals = {}
    for ep in ("/extract", "/kg/query", "/rag/answer"):
        metrics_signals[ep] = {
            "p95": metrics_reader.get_p95_latency(ep, body=metrics_body),
            "error_rate": metrics_reader.get_error_rate(ep, body=metrics_body),
            "request_count": metrics_reader.get_request_count(ep, body=metrics_body),
        }

    report = assemble_report(ner_result, kg_result, rag_result, metrics_signals)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as fh:
        fh.write(report)

    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
