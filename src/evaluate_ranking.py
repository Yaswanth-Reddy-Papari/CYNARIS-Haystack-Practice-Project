"""Week 4 Day 4 — Honest ranking evaluation: BM25 vs Baseline ML vs Tuned ML.

Compares all three retrieval modes on the original 9 held-out queries using
identical candidate pools under two explicitly separated protocols:
1. ``judged_pool_10``: Reranks the exact 10 labeled documents per query.
2. ``full_corpus_top20_pool``: Retrieves top-20 candidates from all 180 docs via
   Haystack BM25, reranks the identical pool, and evaluates top-5 / top-10 while
   explicitly reporting ``judged_relevant``, ``judged_irrelevant``, and
   ``unjudged`` document counts + judgment coverage.

No thresholds, candidate sizes, or model choices are tuned on held-out queries.

Run with:
    venv\\Scripts\\python.exe src\\evaluate_ranking.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.pipeline import build_search_index_from_csv
from src.ingestion import load_csv_documents, score_query_against_corpus
from src.reranking import (
    DEFAULT_MODEL_PATHS,
    MODE_BASELINE_ML,
    MODE_BM25,
    MODE_TUNED_ML,
    build_doc_feature_lookup,
    load_reranker_model,
    rerank_candidate_records,
)

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

FIXED_CORPUS_CANDIDATE_POOL = 20  # Fixed a priori from docs/enhancement_plan.md


def precision_at_k(relevances: Sequence[int], k: int) -> float:
    """Fraction of top-k items that are relevant (binary relevance)."""
    if k <= 0:
        return 0.0
    top = list(relevances)[:k]
    return float(sum(1 for r in top if r == 1) / k)


def recall_at_k(relevances: Sequence[int], total_relevant: int, k: int) -> float:
    """Fraction of known relevant items recovered in top-k."""
    if total_relevant <= 0 or k <= 0:
        return 0.0
    top = list(relevances)[:k]
    return float(sum(1 for r in top if r == 1) / total_relevant)


def reciprocal_rank(relevances: Sequence[int]) -> float:
    """1 / rank of the first relevant item (1-indexed), or 0.0 if none."""
    for idx, r in enumerate(relevances, start=1):
        if r == 1:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(relevances: Sequence[int], total_relevant: int, k: int) -> float:
    """Binary NDCG@k normalized by ideal ranking of min(total_relevant, k) positives."""
    if total_relevant <= 0 or k <= 0:
        return 0.0
    top = list(relevances)[:k]
    dcg = sum((1.0 / math.log2(i + 2)) for i, r in enumerate(top) if r == 1)
    ideal_hits = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


def _score_ranked_list(
    ranked_ids: List[str],
    relevant_set: Set[str],
    irrelevant_set: Set[str],
) -> Dict[str, Any]:
    total_rel = len(relevant_set)
    # Binary relevance vector (unjudged treated as 0 ONLY as conservative lower bound).
    rels = [1 if d in relevant_set else 0 for d in ranked_ids]

    def _counts_at(k: int) -> Dict[str, int]:
        sub = ranked_ids[:k]
        j_rel = sum(1 for d in sub if d in relevant_set)
        j_irr = sum(1 for d in sub if d in irrelevant_set)
        unjudged = len(sub) - j_rel - j_irr
        return {"judged_relevant": j_rel, "judged_irrelevant": j_irr, "unjudged": unjudged}

    c5 = _counts_at(5)
    c10 = _counts_at(10)
    return {
        "p@1": precision_at_k(rels, 1),
        "p@3": precision_at_k(rels, 3),
        "p@5": precision_at_k(rels, 5),
        "r@3": recall_at_k(rels, total_rel, 3),
        "r@5": recall_at_k(rels, total_rel, 5),
        "mrr": reciprocal_rank(rels),
        "ndcg@3": ndcg_at_k(rels, total_rel, 3),
        "ndcg@5": ndcg_at_k(rels, total_rel, 5),
        "judged_rel_at_5": c5["judged_relevant"],
        "judged_irr_at_5": c5["judged_irrelevant"],
        "unjudged_at_5": c5["unjudged"],
        "judgment_coverage_at_5": (c5["judged_relevant"] + c5["judged_irrelevant"]) / max(min(len(ranked_ids), 5), 1),
        "judged_rel_at_10": c10["judged_relevant"],
        "judged_irr_at_10": c10["judged_irrelevant"],
        "unjudged_at_10": c10["unjudged"],
        "judgment_coverage_at_10": (c10["judged_relevant"] + c10["judged_irrelevant"]) / max(min(len(ranked_ids), 10), 1),
    }


def plot_ranking_comparison(agg_df: pd.DataFrame, output_path: Path) -> None:
    """Plot held-out ranking metrics for judged pool and full-corpus top-20 pool."""
    metrics = ["p@1", "p@3", "p@5", "r@3", "r@5", "mrr", "ndcg@3", "ndcg@5"]
    pretty = ["P@1", "P@3", "P@5", "R@3", "R@5", "MRR", "nDCG@3", "nDCG@5"]
    modes = [
        (MODE_BM25, "BM25 Only", "#4C72B0"),
        (MODE_BASELINE_ML, "BM25 + Baseline LR", "#DD8452"),
        (MODE_TUNED_ML, "BM25 + Tuned L1 LR", "#55A868"),
    ]
    protocols = [
        ("judged_pool_10", "Judged Candidate Pool (10 labeled docs / query)"),
        ("full_corpus_top20_pool", "Full Corpus (Top-20 BM25 pool; unjudged=0 lower bound)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(metrics))
    width = 0.26

    for ax, (proto_key, proto_title) in zip(axes, protocols):
        sub = agg_df[agg_df["protocol"] == proto_key]
        for idx, (m_key, m_label, color) in enumerate(modes):
            row = sub[sub["mode"] == m_key].iloc[0]
            vals = [float(row[col]) for col in metrics]
            ax.bar(x + (idx - 1) * width, vals, width, label=m_label, color=color)
        ax.set_title(proto_title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(pretty)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Mean Score (9 held-out queries)")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def write_ranking_markdown(
    agg_df: pd.DataFrame,
    coverage_stats: Dict[str, Any],
    heldout_qids: List[str],
) -> Path:
    """Write ``docs/ranking_evaluation.md`` strictly from computed numbers."""
    lines = [
        "# Ranking Evaluation Report (Week 4 Day 4)",
        "",
        "**Project:** Haystack — Intelligent Document Search and Question Answering System  ",
        "**Evaluated Split:** Original `9` held-out queries (`" + ", ".join(heldout_qids) + "`) — unchanged from Phase 4.",
        "",
        "## 1. Evaluation Protocols",
        "",
        "All three modes (`bm25_only`, `bm25_baseline_ml`, `bm25_tuned_ml`) were compared on **identical candidate pools** using two separate protocols:",
        "",
        "1. **`judged_pool_10`:** Reranks the exact `10` labeled candidate documents per query (`4` relevant, `6` irrelevant). Every document has a known ground-truth label (`100%` coverage).",
        f"2. **`full_corpus_top20_pool`:** Retrieves the top `{FIXED_CORPUS_CANDIDATE_POOL}` candidates from the full `180`-document corpus via Haystack BM25 (fixed *a priori*, not tuned on held-out queries), reranks that identical pool across all 3 modes, and reports metrics with `judged_relevant`, `judged_irrelevant`, and `unjudged` counts explicitly separated.",
        "",
        "## 2. Aggregate Results (`models/ranking_results.csv`)",
        "",
    ]

    for proto_key, proto_heading in [
        ("judged_pool_10", "### A. Judged Candidate Pool (10 Labeled Docs / Query)"),
        ("full_corpus_top20_pool", "### B. Full Corpus Top-20 BM25 Pool (Lower-Bound: Unjudged Treated as 0)"),
    ]:
        lines += [
            proto_heading,
            "",
            "| Mode | P@1 | P@3 | P@5 | R@3 | R@5 | MRR | nDCG@3 | nDCG@5 | Cov@5 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        sub = agg_df[agg_df["protocol"] == proto_key]
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['mode']}` | {r['p@1']:.4f} | {r['p@3']:.4f} | {r['p@5']:.4f} | "
                f"{r['r@3']:.4f} | {r['r@5']:.4f} | {r['mrr']:.4f} | "
                f"{r['ndcg@3']:.4f} | {r['ndcg@5']:.4f} | {r['judgment_coverage_at_5']:.1%} |"
            )
        lines.append("")

    lines += [
        "## 3. Full-Corpus Judgment Coverage & Candidate Recall",
        "",
        f"- **Known-relevant recall in BM25 top-{FIXED_CORPUS_CANDIDATE_POOL} pool:** **`{coverage_stats['candidate_recall_at_20']:.1%}`** (`{coverage_stats['known_relevant_in_top20']}/{coverage_stats['total_known_relevant']}` relevant documents across the 9 held-out queries).",
        f"- **Average judgment coverage at Top-5 (BM25 full corpus):** `{coverage_stats['bm25_cov_at_5']:.1%}` (unjudged docs/query = `{coverage_stats['bm25_unjudged_at_5']:.2f}`).",
        f"- **Average judgment coverage at Top-10 (BM25 full corpus):** `{coverage_stats['bm25_cov_at_10']:.1%}` (unjudged docs/query = `{coverage_stats['bm25_unjudged_at_10']:.2f}`).",
        "",
        "## 4. Honest Interpretation & Key Deltas vs BM25-Only",
        "",
    ]

    for proto_key, label in [("judged_pool_10", "Judged Pool (10 docs)"), ("full_corpus_top20_pool", "Full Corpus Top-20 Pool")]:
        sub = agg_df[agg_df["protocol"] == proto_key].set_index("mode")
        lines.append(f"**{label}:**")
        for m in (MODE_BASELINE_ML, MODE_TUNED_ML):
            dp1 = (sub.loc[m, "p@1"] - sub.loc[MODE_BM25, "p@1"]) * 100
            dmrr = (sub.loc[m, "mrr"] - sub.loc[MODE_BM25, "mrr"]) * 100
            dndcg5 = (sub.loc[m, "ndcg@5"] - sub.loc[MODE_BM25, "ndcg@5"]) * 100
            lines.append(
                f"- `{m}` vs `bm25_only`: P@1 `{dp1:+.2f} pp` | MRR `{dmrr:+.2f} pp` | nDCG@5 `{dndcg5:+.2f} pp`"
            )
        lines.append("")

    lines += [
        "## 5. Limitations",
        "",
        "- **Repeated held-out evaluation:** The `9` held-out queries (`90` pairs) were previously evaluated in Phases 4 and 5, so this comparison is not a completely fresh blind test.",
        "- **Incomplete corpus judgments:** Only `10` of `180` documents are judged per query (`170` unjudged). Full-corpus metrics treat unjudged documents as `0` solely as a conservative lower bound—they do **not** prove unjudged documents are irrelevant.",
        "- **Synthetic KB & lexical overlap bias:** Queries share terminology with target synthetic documents, making BM25 itself a very strong baseline on this corpus.",
        "- **Small query sample (`n = 9`):** Moving a single relevant document by 1 rank shifts aggregate P@1 by `11.1 pp`.",
        "",
    ]

    out_path = DOCS_DIR / "ranking_evaluation.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_ranking_evaluation() -> Dict[str, Any]:
    """Run held-out ranking evaluation across both protocols and persist outputs."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    docs_df, _, doc_store, _ = build_search_index_from_csv(str(DATA_DIR / "sample_dataset.csv"), top_k=20)
    doc_lookup = build_doc_feature_lookup(docs_df)

    pairs_df = load_csv_documents(DATA_DIR / "relevance_pairs.csv")
    splits_df = load_csv_documents(DATA_DIR / "query_splits.csv")
    heldout_qids = sorted(splits_df.loc[splits_df["split"] == "test", "query_id"].tolist())
    assert len(heldout_qids) == 9, f"Expected 9 held-out queries, got {len(heldout_qids)}"

    models = {
        MODE_BM25: None,
        MODE_BASELINE_ML: load_reranker_model(DEFAULT_MODEL_PATHS[MODE_BASELINE_ML]),
        MODE_TUNED_ML: load_reranker_model(DEFAULT_MODEL_PATHS[MODE_TUNED_ML]),
    }

    per_query_rows: List[Dict[str, Any]] = []
    total_known_rel = 0
    known_rel_in_top20 = 0

    for qid in heldout_qids:
        q_pairs = pairs_df[pairs_df["query_id"] == qid]
        query_text = str(q_pairs["query"].iloc[0])
        rel_set = set(q_pairs.loc[q_pairs["relevance_label"] == 1, "document_id"].astype(str))
        irr_set = set(q_pairs.loc[q_pairs["relevance_label"] == 0, "document_id"].astype(str))

        corpus_scores = score_query_against_corpus(doc_store, query_text)

        # Protocol A: exact 10 judged docs per query (identical candidate pool).
        judged_candidates = [
            {"document_id": doc_id, "bm25_score": corpus_scores.get(doc_id, 0.0)}
            for doc_id in sorted(rel_set | irr_set)
        ]

        # Protocol B: top-20 full-corpus BM25 pool (identical across all 3 modes).
        all_corpus_candidates = [
            {"document_id": doc_id, "bm25_score": corpus_scores.get(doc_id, 0.0)}
            for doc_id in doc_lookup.keys()
        ]
        all_corpus_candidates.sort(key=lambda r: (-r["bm25_score"], r["document_id"]))
        top20_pool = all_corpus_candidates[:FIXED_CORPUS_CANDIDATE_POOL]
        top20_ids = {c["document_id"] for c in top20_pool}

        total_known_rel += len(rel_set)
        known_rel_in_top20 += len(rel_set & top20_ids)

        for proto_name, pool in [
            ("judged_pool_10", judged_candidates),
            ("full_corpus_top20_pool", top20_pool),
        ]:
            for mode in (MODE_BM25, MODE_BASELINE_ML, MODE_TUNED_ML):
                ranked = rerank_candidate_records(
                    query=query_text,
                    candidates=pool,
                    doc_feature_lookup=doc_lookup,
                    mode=mode,
                    model=models[mode],
                )
                ranked_ids = [r["document_id"] for r in ranked]
                metrics = _score_ranked_list(ranked_ids, rel_set, irr_set)
                per_query_rows.append(
                    {
                        "protocol": proto_name,
                        "mode": mode,
                        "query_id": qid,
                        "query": query_text,
                        "pool_size": len(pool),
                        "total_known_relevant": len(rel_set),
                        **metrics,
                    }
                )

    per_query_df = pd.DataFrame(per_query_rows)
    per_query_csv = MODELS_DIR / "ranking_per_query.csv"
    per_query_df.to_csv(per_query_csv, index=False, encoding="utf-8")

    metric_cols = [
        "p@1", "p@3", "p@5", "r@3", "r@5", "mrr", "ndcg@3", "ndcg@5",
        "judged_rel_at_5", "judged_irr_at_5", "unjudged_at_5", "judgment_coverage_at_5",
        "judged_rel_at_10", "judged_irr_at_10", "unjudged_at_10", "judgment_coverage_at_10",
    ]
    agg_df = (
        per_query_df.groupby(["protocol", "mode"], as_index=False)[metric_cols]
        .mean()
        .round(6)
    )
    # Keep deterministic ordering.
    mode_order = {MODE_BM25: 0, MODE_BASELINE_ML: 1, MODE_TUNED_ML: 2}
    proto_order = {"judged_pool_10": 0, "full_corpus_top20_pool": 1}
    agg_df["_po"] = agg_df["protocol"].map(proto_order)
    agg_df["_mo"] = agg_df["mode"].map(mode_order)
    agg_df = agg_df.sort_values(["_po", "_mo"]).drop(columns=["_po", "_mo"]).reset_index(drop=True)

    agg_csv = MODELS_DIR / "ranking_results.csv"
    agg_df.to_csv(agg_csv, index=False, encoding="utf-8")

    bm25_fc = agg_df[(agg_df["protocol"] == "full_corpus_top20_pool") & (agg_df["mode"] == MODE_BM25)].iloc[0]
    coverage_stats = {
        "candidate_pool_size": FIXED_CORPUS_CANDIDATE_POOL,
        "total_known_relevant": total_known_rel,
        "known_relevant_in_top20": known_rel_in_top20,
        "candidate_recall_at_20": round(known_rel_in_top20 / total_known_rel, 6) if total_known_rel else 0.0,
        "bm25_cov_at_5": float(bm25_fc["judgment_coverage_at_5"]),
        "bm25_unjudged_at_5": float(bm25_fc["unjudged_at_5"]),
        "bm25_cov_at_10": float(bm25_fc["judgment_coverage_at_10"]),
        "bm25_unjudged_at_10": float(bm25_fc["unjudged_at_10"]),
    }

    eval_json = {
        "heldout_query_ids": heldout_qids,
        "n_heldout_queries": len(heldout_qids),
        "coverage": coverage_stats,
        "aggregate_results": agg_df.to_dict(orient="records"),
        "limitations": [
            "Repeated evaluation on the same 9 held-out queries from Phases 4-5.",
            "Incomplete corpus judgments (10 of 180 docs labeled per query); unjudged docs treated as 0 only as a conservative lower bound.",
            "Synthetic KB queries share vocabulary with target category documents.",
            "Small query sample (n=9) causes high sensitivity in P@1 and MRR.",
        ],
    }
    json_path = MODELS_DIR / "ranking_evaluation.json"
    json_path.write_text(json.dumps(eval_json, indent=2), encoding="utf-8")

    fig_path = FIGURES_DIR / "ranking_comparison.png"
    plot_ranking_comparison(agg_df, fig_path)
    md_path = write_ranking_markdown(agg_df, coverage_stats, heldout_qids)

    print("=== Ranking Evaluation (9 Held-Out Queries) ===")
    print(agg_df[["protocol", "mode", "p@1", "p@3", "p@5", "r@3", "r@5", "mrr", "ndcg@3", "ndcg@5", "judgment_coverage_at_5"]].to_string(index=False))
    print("\nCoverage:", coverage_stats)
    print(f"Saved: {agg_csv}, {per_query_csv}, {json_path}, {fig_path}, {md_path}")
    return eval_json


if __name__ == "__main__":
    run_ranking_evaluation()
