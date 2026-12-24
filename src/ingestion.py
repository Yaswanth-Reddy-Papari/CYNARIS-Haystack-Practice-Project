"""Modular document ingestion, cleaning, chunking, and Haystack BM25 retrieval.

All functions are offline, deterministic, and require no API keys or downloaded
neural models.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from haystack import Document, Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

REQUIRED_COLUMNS: Tuple[str, ...] = ("document_id", "title", "content", "category")
OPTIONAL_COLUMNS: Tuple[str, ...] = ("source", "keywords")

DEFAULT_SOURCE_FALLBACK = "Unknown"
DEFAULT_KEYWORDS_FALLBACK = "Not specified"
DEFAULT_TITLE_FALLBACK = "Untitled Document"
DEFAULT_CATEGORY_FALLBACK = "Uncategorized"


def load_csv_documents(csv_path: str | Path) -> pd.DataFrame:
    """Load documents from a UTF-8 CSV file, preserving blank strings as NaN."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path, encoding="utf-8")


def validate_required_columns(
    df: pd.DataFrame, required_columns: Iterable[str] = REQUIRED_COLUMNS
) -> None:
    """Raise a clear ValueError if any required column is missing."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {missing}. Available columns: {list(df.columns)}"
        )


def normalize_text(text: Any) -> str:
    """Normalize Unicode, remove control characters, and collapse whitespace."""
    if pd.isna(text):
        return ""
    value = str(text)
    value = unicodedata.normalize("NFKC", value)
    # Remove ASCII control characters except standard whitespace.
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def normalize_keywords(text: Any) -> str:
    """Normalize semicolon-separated keywords while removing empty entries."""
    raw = normalize_text(text)
    if not raw:
        return ""
    parts = [part.strip().lower() for part in raw.split(";") if part.strip()]
    # Preserve order while removing exact duplicates within a record.
    seen = set()
    unique_parts = []
    for part in parts:
        if part not in seen:
            seen.add(part)
            unique_parts.append(part)
    return "; ".join(unique_parts)


def clean_documents_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate, clean, handle missing values, and deduplicate document records.

    Cleaning policy:
    - Drop rows with missing or empty essential fields (``document_id`` or ``content``).
    - Fill optional metadata fallbacks (``source`` -> ``"Unknown"``,
      ``keywords`` -> ``""``, ``title`` -> ``"Untitled Document"``,
      ``category`` -> ``"Uncategorized"``).
    - Normalize Unicode and whitespace across text columns.
    - Remove duplicate ``document_id`` rows and duplicate normalized ``content`` rows.

    Returns:
        Tuple of ``(cleaned_df, audit_summary)`` with real before/after counts.
    """
    validate_required_columns(df)
    work = df.copy()
    initial_rows = len(work)

    # Ensure optional columns exist before filling.
    for col in OPTIONAL_COLUMNS:
        if col not in work.columns:
            work[col] = ""

    missing_before = {
        col: int((work[col].fillna("").astype(str).str.strip() == "").sum())
        for col in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS)
    }

    # Normalize essential and optional text columns.
    work["document_id"] = work["document_id"].apply(normalize_text)
    work["content"] = work["content"].apply(normalize_text)
    work["title"] = work["title"].apply(normalize_text)
    work["category"] = work["category"].apply(normalize_text)
    work["source"] = work["source"].apply(normalize_text)
    work["keywords"] = work["keywords"].apply(normalize_keywords)

    # Drop records missing essential identifiers or content.
    valid_mask = (work["document_id"] != "") & (work["content"] != "")
    dropped_missing_essential = int((~valid_mask).sum())
    work = work.loc[valid_mask].copy()

    # Track optional/metadata fallbacks applied.
    filled_title = int((work["title"] == "").sum())
    filled_category = int((work["category"] == "").sum())
    filled_source = int((work["source"] == "").sum())
    filled_keywords = int((work["keywords"] == "").sum())

    work.loc[work["title"] == "", "title"] = DEFAULT_TITLE_FALLBACK
    work.loc[work["category"] == "", "category"] = DEFAULT_CATEGORY_FALLBACK
    work.loc[work["source"] == "", "source"] = DEFAULT_SOURCE_FALLBACK
    work.loc[work["keywords"] == "", "keywords"] = DEFAULT_KEYWORDS_FALLBACK

    # Remove duplicate IDs and duplicate normalized content (case-insensitive).
    before_dedup_id = len(work)
    work = work.drop_duplicates(subset=["document_id"], keep="first").copy()
    dropped_dup_id = before_dedup_id - len(work)

    work["_content_key"] = work["content"].str.lower()
    before_dedup_content = len(work)
    work = work.drop_duplicates(subset=["_content_key"], keep="first").copy()
    dropped_dup_content = before_dedup_content - len(work)
    work = work.drop(columns=["_content_key"]).reset_index(drop=True)

    missing_after = {
        col: int((work[col].astype(str).str.strip() == "").sum())
        for col in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS)
    }

    audit = {
        "initial_rows": initial_rows,
        "dropped_missing_essential": dropped_missing_essential,
        "dropped_duplicate_id": dropped_dup_id,
        "dropped_duplicate_content": dropped_dup_content,
        "filled_title_fallback": filled_title,
        "filled_category_fallback": filled_category,
        "filled_source_fallback": filled_source,
        "filled_keywords_fallback": filled_keywords,
        "final_rows": len(work),
        "missing_before_count": missing_before,
        "missing_after_blank_count": missing_after,
    }
    return work, audit


def chunk_text(
    text: str, chunk_size_words: int = 120, overlap_words: int = 25
) -> List[str]:
    """Split text into overlapping word windows preserving complete words."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and < chunk_size_words.")

    words = normalize_text(text).split()
    if not words:
        return []
    if len(words) <= chunk_size_words:
        return [" ".join(words)]

    chunks: List[str] = []
    step = chunk_size_words - overlap_words
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size_words >= len(words):
            break
    return chunks


def chunk_documents(
    df: pd.DataFrame, chunk_size_words: int = 120, overlap_words: int = 25
) -> pd.DataFrame:
    """Chunk long document rows while preserving parent ID and metadata."""
    validate_required_columns(df)
    records: List[Dict[str, Any]] = []

    for row in df.to_dict(orient="records"):
        chunks = chunk_text(
            row["content"],
            chunk_size_words=chunk_size_words,
            overlap_words=overlap_words,
        )
        total_chunks = len(chunks)
        for chunk_idx, chunk_content in enumerate(chunks):
            record = dict(row)
            parent_id = str(row["document_id"])
            record["parent_document_id"] = parent_id
            record["chunk_index"] = chunk_idx
            record["total_chunks"] = total_chunks
            if total_chunks > 1:
                record["document_id"] = f"{parent_id}_C{chunk_idx:02d}"
            record["content"] = chunk_content
            records.append(record)

    return pd.DataFrame(records)


def dataframe_to_haystack_documents(df: pd.DataFrame) -> List[Document]:
    """Convert a cleaned (or chunked) DataFrame into Haystack Document objects."""
    validate_required_columns(df)
    documents: List[Document] = []

    for row in df.to_dict(orient="records"):
        doc_id = str(row["document_id"])
        meta: Dict[str, Any] = {
            "document_id": doc_id,
            "parent_document_id": str(row.get("parent_document_id", doc_id)),
            "title": str(row.get("title", DEFAULT_TITLE_FALLBACK)),
            "category": str(row.get("category", DEFAULT_CATEGORY_FALLBACK)),
            "source": str(row.get("source", DEFAULT_SOURCE_FALLBACK)),
            "keywords": str(row.get("keywords", "")),
            "chunk_index": int(row.get("chunk_index", 0)),
            "total_chunks": int(row.get("total_chunks", 1)),
        }
        # Index title alongside content so exact title terminology is searchable.
        searchable_content = f"{meta['title']}. {row['content']}"
        documents.append(Document(id=doc_id, content=searchable_content, meta=meta))

    return documents


def index_documents(documents: List[Document]) -> InMemoryDocumentStore:
    """Create and populate a Haystack InMemoryDocumentStore."""
    document_store = InMemoryDocumentStore()
    document_store.write_documents(documents)
    return document_store


def build_bm25_pipeline(
    document_store: InMemoryDocumentStore, top_k: int = 5
) -> Pipeline:
    """Create a Haystack retrieval pipeline using InMemoryBM25Retriever."""
    pipeline = Pipeline()
    pipeline.add_component(
        "retriever",
        InMemoryBM25Retriever(document_store=document_store, top_k=top_k),
    )
    return pipeline


def retrieve_documents(
    pipeline: Pipeline,
    query: str,
    top_k: Optional[int] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """Run a query through the Haystack BM25 pipeline and return ranked Documents."""
    clean_query = normalize_text(query)
    if not clean_query:
        return []

    params: Dict[str, Any] = {"query": clean_query}
    if top_k is not None:
        params["top_k"] = top_k
    if filters:
        params["filters"] = filters

    output = pipeline.run({"retriever": params})
    return output["retriever"]["documents"]


def score_query_against_corpus(
    document_store: InMemoryDocumentStore, query: str
) -> Dict[str, float]:
    """Return BM25 scores for every document matched in ``document_store``."""
    total_docs = document_store.count_documents()
    if total_docs == 0:
        return {}
    retriever = InMemoryBM25Retriever(
        document_store=document_store, top_k=total_docs
    )
    result = retriever.run(query=normalize_text(query))
    scores: Dict[str, float] = {}
    for doc in result["documents"]:
        doc_id = str(doc.meta.get("document_id", doc.id))
        scores[doc_id] = float(doc.score) if doc.score is not None else 0.0
    return scores
