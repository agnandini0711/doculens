"""
evals.py — Quantitative AI Evaluation Harness & Paired Bootstrap Significance Test.

Benchmarks 3 retrieval strategies (bm25, semantic, hybrid) on 40 curated ground-truth
questions across keyword, semantic (paraphrased), and hybrid categories.

Metrics computed:
  - Recall@3, Recall@5  : Did we retrieve the exact ground-truth (document, page)?
  - MRR                 : Mean Reciprocal Rank (1 / rank of the exact ground-truth page).
  - Answer Accuracy     : Fraction of expected facts/numbers present in the synthesized answer.
  - Citation Accuracy   : Did the top cited source match the ground-truth (document, page)?
  - Faithfulness        : Fraction of answer terms grounded in the retrieved context.
  - Avg Latency (ms)    : Average end-to-end retrieval + synthesis time.
  - Bootstrap Test      : 2,000-resample paired bootstrap CI & p-value (Hybrid vs BM25).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.db import DEFAULT_DB_PATH, PROJECT_ROOT
from src.qa import _extractive_grounded_answer, compute_faithfulness
from src.search import HybridSearchEngine

DEFAULT_EVAL_SET = PROJECT_ROOT / "data" / "eval_set.json"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "data" / "eval_results.json"


def paired_bootstrap_test(
    scores_a: list[float],
    scores_b: list[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Paired bootstrap test for delta = mean(scores_a) - mean(scores_b).
    Returns observed delta, 95% confidence interval, and two-sided p-value.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diffs = a - b
    observed = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value under H0: mean(diff) = 0
    centered = boot_means - observed
    p_value = float(np.mean(np.abs(centered) >= abs(observed)))

    return {
        "delta": round(observed, 4),
        "ci_95_low": round(float(ci_low), 4),
        "ci_95_high": round(float(ci_high), 4),
        "p_value": round(p_value, 4),
    }


def _answer_contains_keywords(answer: str, expected_keywords: list[str]) -> float:
    """Return fraction of expected facts/numbers found in the answer (case-insensitive)."""
    if not expected_keywords:
        return 1.0
    ans_low = answer.lower().replace(",", "")
    hits = sum(1 for kw in expected_keywords if kw.lower().replace(",", "") in ans_low)
    return hits / len(expected_keywords)


def run_benchmark(
    engine: HybridSearchEngine | None = None,
    eval_set_path: Path | str = DEFAULT_EVAL_SET,
    db_path: Path | str = DEFAULT_DB_PATH,
    save_path: Path | str | None = DEFAULT_RESULTS_PATH,
) -> dict[str, Any]:
    """Run the full 40-question evaluation across BM25, Semantic, and Hybrid RRF."""
    if engine is None:
        engine = HybridSearchEngine(db_path=db_path)

    eval_items = json.loads(Path(eval_set_path).read_text(encoding="utf-8"))
    modes = ["bm25", "semantic", "hybrid"]

    summary_rows: list[dict[str, Any]] = []
    category_breakdown: dict[str, dict[str, dict[str, float]]] = {}
    per_mode_details: dict[str, list[dict[str, Any]]] = {}

    for mode in modes:
        details: list[dict[str, Any]] = []
        for item in eval_items:
            t0 = time.perf_counter()
            results = engine.search(item["question"], mode=mode, top_k=5)
            answer = _extractive_grounded_answer(item["question"], results)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            # Find rank of exact ground-truth (filename, page_number)
            target = (item["expected_doc"], item["expected_page"])
            rank = None
            for r_idx, chunk in enumerate(results, start=1):
                if (chunk["filename"], chunk["page_number"]) == target:
                    rank = r_idx
                    break

            recall_at_3 = 1.0 if (rank is not None and rank <= 3) else 0.0
            recall_at_5 = 1.0 if rank is not None else 0.0
            rr = (1.0 / rank) if rank is not None else 0.0
            citation_hit = 1.0 if (results and (results[0]["filename"], results[0]["page_number"]) == target) else 0.0
            ans_acc = _answer_contains_keywords(answer, item.get("expected_keywords", []))
            faith = compute_faithfulness(answer, results[:3])

            details.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "expected": f"{item['expected_doc']} (p. {item['expected_page']})",
                    "top_retrieved": (
                        f"{results[0]['filename']} (p. {results[0]['page_number']})" if results else "None"
                    ),
                    "rank": rank,
                    "recall_at_3": recall_at_3,
                    "recall_at_5": recall_at_5,
                    "rr": rr,
                    "citation_hit": citation_hit,
                    "answer_accuracy": ans_acc,
                    "faithfulness": faith,
                    "latency_ms": round(latency_ms, 2),
                }
            )

        per_mode_details[mode] = details
        summary_rows.append(
            {
                "mode": mode,
                "questions": len(details),
                "recall_at_3": round(float(np.mean([d["recall_at_3"] for d in details])), 4),
                "recall_at_5": round(float(np.mean([d["recall_at_5"] for d in details])), 4),
                "mrr": round(float(np.mean([d["rr"] for d in details])), 4),
                "citation_accuracy": round(float(np.mean([d["citation_hit"] for d in details])), 4),
                "answer_accuracy": round(float(np.mean([d["answer_accuracy"] for d in details])), 4),
                "faithfulness": round(float(np.mean([d["faithfulness"] for d in details])), 4),
                "avg_latency_ms": round(float(np.mean([d["latency_ms"] for d in details])), 2),
            }
        )

        # Category breakdown (keyword vs semantic vs hybrid)
        category_breakdown[mode] = {}
        for cat in ("keyword", "semantic", "hybrid"):
            cat_rows = [d for d in details if d["category"] == cat]
            if cat_rows:
                category_breakdown[mode][cat] = {
                    "recall_at_5": round(float(np.mean([d["recall_at_5"] for d in cat_rows])), 4),
                    "mrr": round(float(np.mean([d["rr"] for d in cat_rows])), 4),
                }

    # Paired bootstrap statistical significance tests (Hybrid vs BM25)
    sig_tests = {
        "hybrid_vs_bm25_mrr": paired_bootstrap_test(
            [d["rr"] for d in per_mode_details["hybrid"]],
            [d["rr"] for d in per_mode_details["bm25"]],
        ),
        "hybrid_vs_bm25_recall5": paired_bootstrap_test(
            [d["recall_at_5"] for d in per_mode_details["hybrid"]],
            [d["recall_at_5"] for d in per_mode_details["bm25"]],
        ),
        "hybrid_vs_semantic_mrr": paired_bootstrap_test(
            [d["rr"] for d in per_mode_details["hybrid"]],
            [d["rr"] for d in per_mode_details["semantic"]],
        ),
    }

    # Collect Hybrid failure cases (if any) for transparent error analysis
    failures = [d for d in per_mode_details["hybrid"] if d["recall_at_5"] < 1.0 or d["answer_accuracy"] < 1.0]

    payload = {
        "embedding_backend": engine.embedding_backend,
        "summary": summary_rows,
        "category_breakdown": category_breakdown,
        "significance_tests": sig_tests,
        "hybrid_failures": failures,
        "details": per_mode_details,
    }

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


if __name__ == "__main__":
    results = run_benchmark()
    print(f"Embedding backend: {results['embedding_backend']}\n")
    for row in results["summary"]:
        print(
            f"{row['mode']:10s} | R@3={row['recall_at_3']:.3f} | R@5={row['recall_at_5']:.3f} "
            f"| MRR={row['mrr']:.3f} | Cite={row['citation_accuracy']:.3f} "
            f"| AnsAcc={row['answer_accuracy']:.3f} | Faith={row['faithfulness']:.3f} "
            f"| Lat={row['avg_latency_ms']:.1f}ms"
        )
    print("\nSignificance (Hybrid vs BM25 MRR):", results["significance_tests"]["hybrid_vs_bm25_mrr"])
