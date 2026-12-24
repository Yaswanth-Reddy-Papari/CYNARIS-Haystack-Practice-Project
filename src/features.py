"""Document and query-document feature engineering utilities.

Keeps identifiers, raw text, metadata, and relevance target labels explicitly
separated from numerical ML feature columns to prevent data leakage.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.ingestion import (
    DEFAULT_KEYWORDS_FALLBACK,
    dataframe_to_haystack_documents,
    index_documents,
    normalize_text,
    score_query_against_corpus,
)

# Explicit column role separation (prevents accidental label/ID leakage).
ID_AND_AUDIT_COLUMNS: List[str] = [
    "document_id",
    "pair_id",
    "query_id",
    "source",
    "label_rationale",
]
TEXT_COLUMNS: List[str] = ["title", "content", "keywords", "query"]
CATEGORICAL_COLUMNS: List[str] = ["category"]
TARGET_COLUMN: str = "relevance_label"

DOCUMENT_NUMERIC_FEATURES: List[str] = [
    "word_count",
    "char_count",
    "avg_word_length",
    "unique_word_ratio",
    "keyword_count",
]

QUERY_DOC_NUMERIC_FEATURES: List[str] = [
    "query_length",
    "query_doc_token_overlap",
    "query_doc_jaccard",
    "bm25_score",
]

ALL_PAIR_NUMERIC_FEATURES: List[str] = (
    DOCUMENT_NUMERIC_FEATURES + QUERY_DOC_NUMERIC_FEATURES
)

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "word_count": "Total whitespace-separated tokens in document content; captures passage length.",
    "char_count": "Total character length of normalized document content; complements word count.",
    "avg_word_length": "Mean character length of tokens; reflects technical terminology density.",
    "unique_word_ratio": "Unique lowercased tokens / total tokens (type-token ratio); captures lexical richness.",
    "keyword_count": "Number of non-empty semicolon-delimited keywords; reflects metadata richness.",
    "query_length": "Number of tokens in the search query; shorter queries often behave differently than multi-concept queries.",
    "query_doc_token_overlap": "Count of unique query tokens appearing in the document title + content.",
    "query_doc_jaccard": "Intersection / union of unique query tokens and document tokens; length-normalized lexical similarity.",
    "bm25_score": "Corpus-consistent Okapi BM25 score computed via Haystack InMemoryBM25Retriever.",
}


def tokenize_simple(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer preserving technical tokens like bm25 or f1."""
    normalized = normalize_text(text).lower()
    if not normalized:
        return []
    return re.findall(r"[a-z0-9][a-z0-9_\-\+@]*", normalized)


def count_keywords(keywords_value: object) -> int:
    """Count non-empty semicolon-separated keywords, ignoring fallback sentinel."""
    if pd.isna(keywords_value):
        return 0
    raw = str(keywords_value).strip()
    if not raw or raw.lower() == DEFAULT_KEYWORDS_FALLBACK.lower():
        return 0
    return len([part.strip() for part in raw.split(";") if part.strip()])


def compute_document_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add document-level numerical features to a cleaned document DataFrame.

    Does not modify raw text, IDs, or metadata columns.
    """
    out = df.copy()

    word_counts: List[int] = []
    char_counts: List[int] = []
    avg_word_lengths: List[float] = []
    unique_word_ratios: List[float] = []
    keyword_counts: List[int] = []

    for row in out.itertuples(index=False):
        content_str = normalize_text(getattr(row, "content", ""))
        tokens = tokenize_simple(content_str)
        n_tokens = len(tokens)
        n_chars = len(content_str)

        word_counts.append(n_tokens)
        char_counts.append(n_chars)
        if n_tokens > 0:
            avg_word_lengths.append(round(sum(len(t) for t in tokens) / n_tokens, 4))
            unique_word_ratios.append(round(len(set(tokens)) / n_tokens, 4))
        else:
            avg_word_lengths.append(0.0)
            unique_word_ratios.append(0.0)

        keyword_counts.append(count_keywords(getattr(row, "keywords", "")))

    out["word_count"] = word_counts
    out["char_count"] = char_counts
    out["avg_word_length"] = avg_word_lengths
    out["unique_word_ratio"] = unique_word_ratios
    out["keyword_count"] = keyword_counts
    return out


def compute_query_document_features(
    pairs_df: pd.DataFrame,
    docs_df: pd.DataFrame,
    document_store: Optional[InMemoryDocumentStore] = None,
) -> pd.DataFrame:
    """Compute document and query-document features for labeled relevance pairs.

    BM25 scores are generated consistently against a single Haystack
    ``InMemoryDocumentStore`` built from the cleaned document corpus.

    Target labels (``relevance_label``) and audit columns (``label_rationale``)
    are preserved strictly as metadata/target and are NOT used in any calculation.
    """
    docs_with_features = compute_document_features(docs_df)
    if document_store is None:
        haystack_docs = dataframe_to_haystack_documents(docs_with_features)
        document_store = index_documents(haystack_docs)

    # Precompute BM25 scores once per unique query against the full corpus.
    query_bm25_cache: Dict[str, Dict[str, float]] = {}
    for query_text in pairs_df["query"].dropna().unique():
        query_bm25_cache[query_text] = score_query_against_corpus(
            document_store, str(query_text)
        )

    merge_cols = [
        "document_id",
        "title",
        "content",
        "category",
        "source",
        "keywords",
        *DOCUMENT_NUMERIC_FEATURES,
    ]
    merged = pairs_df.merge(
        docs_with_features[merge_cols], on="document_id", how="inner"
    )

    query_lengths: List[int] = []
    overlaps: List[int] = []
    jaccards: List[float] = []
    bm25_scores: List[float] = []

    for row in merged.itertuples(index=False):
        query_text = str(row.query)
        q_tokens = tokenize_simple(query_text)
        q_set = set(q_tokens)

        doc_text = f"{row.title} {row.content}"
        d_set = set(tokenize_simple(doc_text))

        overlap = len(q_set & d_set)
        union = len(q_set | d_set)
        jaccard = (overlap / union) if union > 0 else 0.0

        score_map = query_bm25_cache.get(query_text, {})
        bm25_score = score_map.get(str(row.document_id), 0.0)

        query_lengths.append(len(q_tokens))
        overlaps.append(overlap)
        jaccards.append(round(jaccard, 6))
        bm25_scores.append(round(float(bm25_score), 6))

    merged["query_length"] = query_lengths
    merged["query_doc_token_overlap"] = overlaps
    merged["query_doc_jaccard"] = jaccards
    merged["bm25_score"] = bm25_scores

    return merged


def apply_median_imputation(
    df: pd.DataFrame, numeric_columns: List[str]
) -> pd.DataFrame:
    """Impute missing numeric values using column medians (for EDA/cleaning demos only).

    Note: During ML training and evaluation, use ``build_ml_preprocessor`` from
    ``preprocessing.pipeline`` so medians are learned strictly from training folds.
    """
    out = df.copy()
    for col in numeric_columns:
        if col in out.columns and out[col].isna().any():
            median_val = out[col].median()
            if pd.isna(median_val):
                median_val = 0.0
            out[col] = out[col].fillna(median_val)
    return out
