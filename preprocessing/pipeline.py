"""End-to-end reusable preprocessing pipeline for document search and ML scoring.

Provides:
1. ``preprocess_pipeline(csv_path: str) -> pd.DataFrame``:
   Loads, validates, cleans, handles missing values, deduplicates, and computes
   document-level numerical features.
2. ``build_ml_preprocessor(...) -> ColumnTransformer``:
   A scikit-learn compatible preprocessing component for train-only imputation,
   encoding, and scaling inside ML pipelines and cross-validation folds.
3. ``build_search_index_from_csv(...)``:
   Connects the preprocessed document DataFrame directly to Haystack chunking,
   ``InMemoryDocumentStore`` indexing, and ``InMemoryBM25Retriever`` retrieval.

Run directly to generate ``data/cleaned_dataset.csv`` and
``data/processed_dataset.csv`` and run a live Haystack retrieval check:
    venv\\Scripts\\python.exe preprocessing\\pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pandas as pd
from haystack import Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    CATEGORICAL_COLUMNS,
    DOCUMENT_NUMERIC_FEATURES,
    apply_median_imputation,
    compute_document_features,
)
from src.ingestion import (
    build_bm25_pipeline,
    chunk_documents,
    clean_documents_dataframe,
    dataframe_to_haystack_documents,
    index_documents,
    load_csv_documents,
    retrieve_documents,
)


def preprocess_pipeline(csv_path: str) -> pd.DataFrame:
    """Load, validate, clean, and engineer document features from a raw CSV.

    Args:
        csv_path: Path to the raw document CSV containing required columns
            (``document_id``, ``title``, ``content``, ``category``).

    Returns:
        A cleaned ``pd.DataFrame`` enriched with document-level numerical
        features (``word_count``, ``char_count``, ``avg_word_length``,
        ``unique_word_ratio``, ``keyword_count``).
    """
    raw_df = load_csv_documents(csv_path)
    cleaned_df, _audit = clean_documents_dataframe(raw_df)
    processed_df = compute_document_features(cleaned_df)
    processed_df = apply_median_imputation(processed_df, DOCUMENT_NUMERIC_FEATURES)
    return processed_df


def build_ml_preprocessor(
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
    scaler: str = "standard",
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for leak-free train-only fitting.

    Always fit this transformer strictly on training data (or inside each
    cross-validation fold via ``sklearn.pipeline.Pipeline``). Never fit it on
    combined train + test data.

    Args:
        numeric_features: Numerical input columns to median-impute and scale.
            Defaults to ``DOCUMENT_NUMERIC_FEATURES``.
        categorical_features: Categorical metadata columns to impute and
            one-hot encode. Defaults to ``CATEGORICAL_COLUMNS``.
        scaler: Scaling method — ``"standard"`` for StandardScaler or
            ``"minmax"`` for MinMaxScaler.

    Returns:
        An unfitted ``sklearn.compose.ColumnTransformer``.
    """
    num_cols = (
        list(numeric_features)
        if numeric_features is not None
        else list(DOCUMENT_NUMERIC_FEATURES)
    )
    cat_cols = (
        list(categorical_features)
        if categorical_features is not None
        else list(CATEGORICAL_COLUMNS)
    )

    if scaler == "standard":
        scaler_step = StandardScaler()
    elif scaler == "minmax":
        scaler_step = MinMaxScaler()
    else:
        raise ValueError(f"Unsupported scaler {scaler!r}. Use 'standard' or 'minmax'.")

    numeric_pipeline = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler_step),
        ]
    )

    categorical_pipeline = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, num_cols),
            ("categorical", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def build_search_index_from_csv(
    csv_path: str,
    chunk_size_words: int = 120,
    overlap_words: int = 25,
    top_k: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, InMemoryDocumentStore, Pipeline]:
    """Run preprocessing and connect output directly to Haystack BM25 retrieval.

    Returns:
        Tuple of ``(processed_df, chunked_df, document_store, retrieval_pipeline)``.
    """
    processed_df = preprocess_pipeline(csv_path)
    chunked_df = chunk_documents(
        processed_df,
        chunk_size_words=chunk_size_words,
        overlap_words=overlap_words,
    )
    haystack_docs = dataframe_to_haystack_documents(chunked_df)
    document_store = index_documents(haystack_docs)
    retrieval_pipeline = build_bm25_pipeline(document_store=document_store, top_k=top_k)
    return processed_df, chunked_df, document_store, retrieval_pipeline


def _save_pipeline_outputs(raw_csv: Path, data_dir: Path) -> None:
    """Execute full cleaning, saving, and Haystack integration check."""
    raw_df = load_csv_documents(raw_csv)
    cleaned_df, audit = clean_documents_dataframe(raw_df)
    processed_df = preprocess_pipeline(str(raw_csv))

    cleaned_path = data_dir / "cleaned_dataset.csv"
    processed_path = data_dir / "processed_dataset.csv"
    cleaned_df.to_csv(cleaned_path, index=False, encoding="utf-8")
    processed_df.to_csv(processed_path, index=False, encoding="utf-8")

    print("=== Preprocessing Audit ===")
    for key, value in audit.items():
        print(f"  {key}: {value}")
    print(f"\nSaved cleaned dataset:   {cleaned_path} ({len(cleaned_df)} rows)")
    print(f"Saved processed dataset: {processed_path} ({len(processed_df)} rows, {len(processed_df.columns)} cols)")

    # Connect to Haystack ingestion & retrieval.
    _, chunked_df, doc_store, pipeline = build_search_index_from_csv(str(raw_csv), top_k=3)
    print(
        f"\nHaystack index built: {len(chunked_df)} chunk(s) indexed in InMemoryDocumentStore "
        f"(store count={doc_store.count_documents()})."
    )

    sample_query = "BM25 keyword retrieval in Haystack pipeline"
    results = retrieve_documents(pipeline, sample_query, top_k=3)
    print(f"\nSample retrieval for query: {sample_query!r}")
    for rank, doc in enumerate(results, start=1):
        print(
            f"  {rank}. [{doc.meta.get('document_id')}] "
            f"{doc.meta.get('title')} | score={doc.score:.4f}"
        )


if __name__ == "__main__":
    default_data_dir = PROJECT_ROOT / "data"
    default_raw_csv = default_data_dir / "sample_dataset.csv"
    _save_pipeline_outputs(default_raw_csv, default_data_dir)
