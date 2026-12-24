"""ML-powered document reranking module for Haystack BM25 retrieval.

Supports three retrieval modes:
- ``bm25_only``: Pure Haystack ``InMemoryBM25Retriever`` ranking.
- ``bm25_baseline_ml``: BM25 candidate retrieval + ``models/best_model.pkl``.
- ``bm25_tuned_ml``: BM25 candidate retrieval + ``models/tuned_model.pkl``
  (preselected candidate from Phase 5 training-only CV).

Outputs are estimated relevance scores (``predict_proba[:, 1]``), NOT
calibrated real-world confidence percentages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pandas as pd
from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.features import compute_document_features, tokenize_simple
from src.ingestion import normalize_text, retrieve_documents, score_query_against_corpus
from src.modeling import MODEL_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODE_BM25 = "bm25_only"
MODE_BASELINE_ML = "bm25_baseline_ml"
MODE_TUNED_ML = "bm25_tuned_ml"

VALID_MODES: Tuple[str, ...] = (MODE_BM25, MODE_BASELINE_ML, MODE_TUNED_ML)

MODE_LABELS: Dict[str, str] = {
    MODE_BM25: "BM25 Only (Default — Best Evaluated Ranking)",
    MODE_BASELINE_ML: "BM25 + Baseline Logistic Regression",
    MODE_TUNED_ML: "BM25 + Tuned L1 Logistic Regression",
}

DEFAULT_MODEL_PATHS: Dict[str, Path] = {
    MODE_BASELINE_ML: MODELS_DIR / "best_model.pkl",
    MODE_TUNED_ML: MODELS_DIR / "tuned_model.pkl",
}

SCORE_DISCLAIMER = (
    "Estimated relevance score from model predict_proba (not a calibrated confidence percentage)."
)


def load_reranker_model(model_path: str | Path):
    """Load a fitted sklearn Pipeline via joblib with a clear missing-file error."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Reranker model artifact not found: {path}")
    return joblib.load(path)


def build_doc_feature_lookup(docs_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Precompute document-level numeric features and metadata keyed by document_id."""
    featured = compute_document_features(docs_df)
    lookup: Dict[str, Dict[str, Any]] = {}
    for row in featured.to_dict(orient="records"):
        doc_id = str(row["document_id"])
        lookup[doc_id] = row
    return lookup


def extract_pair_feature_row(
    query: str,
    title: str,
    content: str,
    bm25_score: float,
    doc_record: Dict[str, Any],
) -> Dict[str, float]:
    """Compute the exact 9 numerical features matching Phase 4/5 training contract.

    Does NOT use category labels, ground-truth labels, or query IDs.
    """
    q_tokens = tokenize_simple(query)
    q_set = set(q_tokens)
    d_set = set(tokenize_simple(f"{title} {content}"))

    overlap = len(q_set & d_set)
    union = len(q_set | d_set)
    jaccard = (overlap / union) if union > 0 else 0.0

    row = {
        "bm25_score": float(bm25_score),
        "query_doc_token_overlap": float(overlap),
        "query_doc_jaccard": float(round(jaccard, 6)),
        "query_length": float(len(q_tokens)),
        "word_count": float(doc_record["word_count"]),
        "char_count": float(doc_record["char_count"]),
        "avg_word_length": float(doc_record["avg_word_length"]),
        "unique_word_ratio": float(doc_record["unique_word_ratio"]),
        "keyword_count": float(doc_record["keyword_count"]),
    }
    return {feat: row[feat] for feat in MODEL_FEATURES}


def _strip_title_prefix(title: str, content: str) -> str:
    """Remove the indexed 'Title. ' prefix when displaying clean body text."""
    prefix = f"{title}. "
    return content[len(prefix) :] if content.startswith(prefix) else content


def rerank_candidate_records(
    query: str,
    candidates: List[Dict[str, Any]],
    doc_feature_lookup: Dict[str, Dict[str, Any]],
    mode: str = MODE_BM25,
    model=None,
    model_path: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """Score and deterministically rerank an already-retrieved candidate list.

    Each item in ``candidates`` must provide ``document_id`` and ``bm25_score``.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported retrieval mode {mode!r}. Valid modes: {list(VALID_MODES)}")

    clean_query = normalize_text(query)
    if not clean_query or not candidates:
        return []

    enriched: List[Dict[str, Any]] = []
    feature_rows: List[Dict[str, float]] = []

    for cand in candidates:
        doc_id = str(cand["document_id"])
        doc_rec = doc_feature_lookup[doc_id]
        title = str(doc_rec["title"])
        content = str(doc_rec["content"])
        bm25_val = float(cand["bm25_score"])

        enriched.append(
            {
                "document_id": doc_id,
                "title": title,
                "content": content,
                "category": str(doc_rec["category"]),
                "source": str(doc_rec.get("source", "Unknown")),
                "keywords": str(doc_rec.get("keywords", "Not specified")),
                "bm25_score": round(bm25_val, 6),
                "ml_relevance_score": None,
                "retrieval_mode": mode,
                "score_note": SCORE_DISCLAIMER if mode != MODE_BM25 else "Unbounded Okapi BM25 lexical score.",
            }
        )
        if mode != MODE_BM25:
            feature_rows.append(
                extract_pair_feature_row(clean_query, title, content, bm25_val, doc_rec)
            )

    if mode == MODE_BM25:
        enriched.sort(key=lambda r: (-r["bm25_score"], r["document_id"]))
    else:
        if model is None:
            resolved_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATHS[mode]
            model = load_reranker_model(resolved_path)

        X_cand = pd.DataFrame(feature_rows, columns=MODEL_FEATURES)
        probs = model.predict_proba(X_cand)[:, 1]
        for rec, prob in zip(enriched, probs):
            rec["ml_relevance_score"] = round(float(prob), 6)

        # Deterministic tie-breaking: ML score DESC, BM25 score DESC, document_id ASC.
        enriched.sort(
            key=lambda r: (-r["ml_relevance_score"], -r["bm25_score"], r["document_id"])
        )

    for rank, rec in enumerate(enriched, start=1):
        rec["rank"] = rank
    return enriched


def search_and_rerank(
    query: str,
    document_store: InMemoryDocumentStore,
    retrieval_pipeline: Pipeline,
    docs_df: pd.DataFrame,
    mode: str = MODE_BM25,
    top_k: int = 5,
    candidate_pool_size: int = 20,
    model=None,
    model_path: Optional[str | Path] = None,
    category_filter: Optional[str] = None,
    doc_feature_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Retrieve candidates via Haystack BM25 and optionally rerank with ML model."""
    if not isinstance(top_k, int) or top_k < 1 or top_k > 50:
        raise ValueError(f"top_k must be an integer between 1 and 50, got {top_k!r}.")
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported retrieval mode {mode!r}. Valid modes: {list(VALID_MODES)}")

    clean_query = normalize_text(query)
    if not clean_query:
        return []

    # Validate model existence upfront even if retrieval returns candidates later.
    loaded_model = model
    if mode != MODE_BM25 and loaded_model is None:
        resolved_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATHS[mode]
        loaded_model = load_reranker_model(resolved_path)

    filters = None
    if category_filter and category_filter != "All categories":
        filters = {"field": "meta.category", "operator": "==", "value": category_filter}

    fetch_k = top_k if mode == MODE_BM25 else max(top_k, candidate_pool_size)
    retrieved: List[Document] = retrieve_documents(
        pipeline=retrieval_pipeline,
        query=clean_query,
        top_k=fetch_k,
        filters=filters,
    )
    if not retrieved:
        return []

    # Compute corpus-consistent BM25 scores matching training distribution.
    corpus_scores = score_query_against_corpus(document_store, clean_query)

    lookup = doc_feature_lookup if doc_feature_lookup is not None else build_doc_feature_lookup(docs_df)
    candidates: List[Dict[str, Any]] = []
    seen_ids = set()
    for doc in retrieved:
        doc_id = str(doc.meta.get("parent_document_id", doc.meta.get("document_id", doc.id)))
        if doc_id in seen_ids or doc_id not in lookup:
            continue
        seen_ids.add(doc_id)
        bm25_val = corpus_scores.get(doc_id, float(doc.score) if doc.score is not None else 0.0)
        candidates.append({"document_id": doc_id, "bm25_score": bm25_val})

    ranked = rerank_candidate_records(
        query=clean_query,
        candidates=candidates,
        doc_feature_lookup=lookup,
        mode=mode,
        model=loaded_model,
    )
    return ranked[:top_k]
