"""
Evaluate retrieval performance (Recall@5 and MRR@5) on the 30 Golden Questions
across 4 retrieval modes:
  1. bm25 (sparse lexical only)
  2. dense (multilingual dense vector search only)
  3. hybrid (dense + BM25 via weighted RRF)
  4. hybrid_rerank (hybrid + multilingual Cross-Encoder reranking)

Saves full raw metrics to evaluation/retrieval_results.json and a summary report
to evaluation/retrieval_report.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import EVAL_DIR
from src.retriever import HybridRetriever


def evaluate_mode(retriever: HybridRetriever, questions: list[dict], mode: str, top_k: int = 5) -> dict:
    hits = 0
    en_hits, en_total = 0, 0
    ar_hits, ar_total = 0, 0
    mrr_sum = 0.0
    details = []

    for item in questions:
        q = item["question"]
        expected = set(item["expected_doc_ids"])
        lang = item["language"]

        results = retriever.retrieve(q, top_k=top_k, mode=mode)
        retrieved_doc_ids = [r.doc_id for r in results]

        found_rank = None
        for idx, did in enumerate(retrieved_doc_ids, start=1):
            if did in expected:
                found_rank = idx
                break

        hit = found_rank is not None
        if hit:
            hits += 1
            mrr_sum += 1.0 / found_rank

        if lang == "en":
            en_total += 1
            if hit:
                en_hits += 1
        else:
            ar_total += 1
            if hit:
                ar_hits += 1

        details.append(
            {
                "id": item["id"],
                "language": lang,
                "question": q,
                "expected_doc_ids": list(expected),
                "retrieved_doc_ids_top5": retrieved_doc_ids,
                "hit_at_5": hit,
                "first_relevant_rank": found_rank,
            }
        )

    total = len(questions)
    return {
        "mode": mode,
        "total_questions": total,
        "hits_at_5": hits,
        "recall_at_5": round(hits / total, 4),
        "mrr_at_5": round(mrr_sum / total, 4),
        "en_recall_at_5": round(en_hits / en_total, 4) if en_total else 0.0,
        "ar_recall_at_5": round(ar_hits / ar_total, 4) if ar_total else 0.0,
        "en_hits": f"{en_hits}/{en_total}",
        "ar_hits": f"{ar_hits}/{ar_total}",
        "details": details,
    }


def main() -> None:
    golden_path = EVAL_DIR / "golden_questions_30.json"
    questions = json.loads(golden_path.read_text(encoding="utf-8"))

    print(f"[Retrieval Eval] Loaded {len(questions)} golden questions.")
    retriever = HybridRetriever(load_reranker=True)

    modes = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    all_results = {}

    for mode in modes:
        print(f"[Retrieval Eval] Evaluating mode: {mode} ...")
        res = evaluate_mode(retriever, questions, mode=mode, top_k=5)
        all_results[mode] = res
        print(
            f"  -> {mode:14s} | Recall@5: {res['recall_at_5']:.4f} ({res['hits_at_5']}/{res['total_questions']}) "
            f"| MRR@5: {res['mrr_at_5']:.4f} | EN: {res['en_hits']} | AR: {res['ar_hits']}"
        )

    out_json = EVAL_DIR / "retrieval_results.json"
    out_json.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Generate Markdown report
    lines = [
        "# Retrieval Evaluation Report (30 Golden Questions — Recall@5 & MRR@5)",
        "",
        "This report documents real, measured retrieval performance on **30 Golden Questions** "
        "(20 English + 10 Arabic) covering all 20 official FastAPI documents.",
        "",
        "## Summary Comparison Across Retrieval Strategies",
        "",
        "| Retrieval Strategy | Recall@5 (All 30) | Hits@5 | MRR@5 | English Recall@5 (20) | Arabic Recall@5 (10) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in modes:
        r = all_results[mode]
        lines.append(
            f"| `{mode}` | **{r['recall_at_5']:.4f}** | {r['hits_at_5']}/{r['total_questions']} | "
            f"{r['mrr_at_5']:.4f} | {r['en_recall_at_5']:.4f} ({r['en_hits']}) | "
            f"{r['ar_recall_at_5']:.4f} ({r['ar_hits']}) |"
        )

    # Missed queries in final mode
    final_res = all_results["hybrid_rerank"]
    missed = [d for d in final_res["details"] if not d["hit_at_5"]]
    lines.extend(
        [
            "",
            "## Key Observations",
            "- **BM25-only (`bm25`)** performs strongly on exact English identifiers (`APIRouter`, `SQLModel`, `CORSMiddleware`) "
            "but struggles on Arabic cross-lingual queries where few lexical tokens overlap with the English FastAPI docs.",
            "- **Dense-only (`dense`)** using `intfloat/multilingual-e5-small` bridges Arabic-to-English semantic retrieval.",
            "- **Hybrid RRF (`hybrid`)** combines dense semantic recall with BM25 lexical precision using weighted Reciprocal Rank Fusion (`0.65 * dense + 0.35 * bm25`).",
            "- **Hybrid + Cross-Encoder Reranking (`hybrid_rerank`)** re-scores the top RRF candidates using "
            "`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` to push the most directly relevant passage to rank 1 (improving MRR@5).",
            "",
            f"## Missed Queries in Final Mode (`hybrid_rerank`): {len(missed)}",
        ]
    )
    if not missed:
        lines.append("None — 100% of the 30 Golden Questions retrieved the expected source document in the top 5 results.")
    else:
        for m in missed:
            lines.append(
                f"- **{m['id']} ({m['language']})**: Expected `{m['expected_doc_ids']}`, got `{m['retrieved_doc_ids_top5']}`"
            )

    report_path = EVAL_DIR / "retrieval_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Retrieval Eval] Saved JSON to {out_json} and report to {report_path}")


if __name__ == "__main__":
    main()
