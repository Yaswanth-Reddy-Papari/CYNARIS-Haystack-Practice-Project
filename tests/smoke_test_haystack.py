"""Haystack BM25 smoke test using an in-memory document store.

Verifies that the installed Haystack AI environment can:
1. Store sample documents in an InMemoryDocumentStore.
2. Build and run a Pipeline containing an InMemoryBM25Retriever.
3. Return relevant documents ranked by BM25 keyword score for a sample query.

No API keys or downloaded AI models are required.

Run with:
    venv\\Scripts\\python.exe tests\\smoke_test_haystack.py
"""

from __future__ import annotations

import sys
from typing import List

import haystack
from haystack import Document, Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore


def create_sample_documents() -> List[Document]:
    """Create a small set of sample documents covering distinct topics."""
    return [
        Document(
            content=(
                "BM25 is a probabilistic keyword retrieval algorithm used in "
                "information retrieval to rank documents by term frequency and "
                "inverse document frequency."
            ),
            meta={"doc_id": "doc_1", "topic": "information_retrieval"},
        ),
        Document(
            content=(
                "Haystack AI provides modular pipelines that connect document "
                "stores, BM25 retrievers, and custom relevance scoring components "
                "for intelligent document search."
            ),
            meta={"doc_id": "doc_2", "topic": "haystack_pipelines"},
        ),
        Document(
            content=(
                "FastAPI and Uvicorn allow developers to expose machine learning "
                "search services as fast, typed REST APIs with automatic OpenAPI docs."
            ),
            meta={"doc_id": "doc_3", "topic": "web_api"},
        ),
        Document(
            content=(
                "Streamlit enables rapid development of interactive Python web "
                "interfaces for exploring search results and visualization dashboards."
            ),
            meta={"doc_id": "doc_4", "topic": "frontend_ui"},
        ),
        Document(
            content=(
                "Scikit-learn and imbalanced-learn provide tools for training "
                "classification models, evaluating precision and recall, and "
                "handling imbalanced relevance labels."
            ),
            meta={"doc_id": "doc_5", "topic": "machine_learning"},
        ),
    ]


def build_bm25_pipeline(document_store: InMemoryDocumentStore, top_k: int = 3) -> Pipeline:
    """Build a minimal Haystack pipeline with an InMemoryBM25Retriever."""
    pipeline = Pipeline()
    pipeline.add_component(
        "retriever",
        InMemoryBM25Retriever(document_store=document_store, top_k=top_k),
    )
    return pipeline


def run_smoke_test() -> None:
    """Index sample documents, query via BM25 pipeline, and assert relevance."""
    print(f"Haystack version: {haystack.__version__}")

    document_store = InMemoryDocumentStore()
    sample_docs = create_sample_documents()
    written_count = document_store.write_documents(sample_docs)
    print(f"Documents indexed: {written_count}")

    assert written_count == len(sample_docs), (
        f"Expected {len(sample_docs)} documents indexed, got {written_count}"
    )

    pipeline = build_bm25_pipeline(document_store=document_store, top_k=3)

    query = "BM25 keyword retrieval for Haystack document search"
    print(f"\nQuery: {query!r}")

    result = pipeline.run({"retriever": {"query": query}})
    retrieved_docs = result["retriever"]["documents"]

    assert len(retrieved_docs) > 0, "Expected at least one retrieved document."

    print(f"\nRetrieved {len(retrieved_docs)} document(s):")
    for rank, doc in enumerate(retrieved_docs, start=1):
        score_str = f"{doc.score:.4f}" if doc.score is not None else "N/A"
        doc_id = doc.meta.get("doc_id", "unknown")
        topic = doc.meta.get("topic", "unknown")
        print(f"  {rank}. [{doc_id}] topic={topic} | score={score_str}")
        print(f"     {doc.content}")

    retrieved_ids = [doc.meta.get("doc_id") for doc in retrieved_docs]
    expected_top_ids = {"doc_1", "doc_2"}

    # The top 2 documents should be the ones directly about BM25 and Haystack search.
    assert set(retrieved_ids[:2]) == expected_top_ids, (
        f"Expected top 2 document IDs to be {expected_top_ids}, got {retrieved_ids[:2]}"
    )

    # Confirm scores are present and sorted descending.
    scores = [doc.score for doc in retrieved_docs]
    assert all(score is not None and score > 0 for score in scores), (
        f"Expected positive BM25 scores, got {scores}"
    )
    assert scores == sorted(scores, reverse=True), (
        f"Expected scores sorted in descending order, got {scores}"
    )

    print("\nSMOKE TEST PASSED: Haystack BM25 retrieval returned relevant documents.")


if __name__ == "__main__":
    try:
        run_smoke_test()
    except Exception as exc:
        print(f"\nSMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
