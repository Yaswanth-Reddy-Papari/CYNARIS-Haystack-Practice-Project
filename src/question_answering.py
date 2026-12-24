"""Lightweight extractive question-answering over retrieved Haystack passages.

Uses deterministic sentence-level lexical matching with:
- Consistent token normalization and lightweight singular/plural/suffix stemming.
- In-pool term specificity (IDF) and technical-term weighting (no hardcoded Q&A).
- Query-to-title relevance and sentence-level overlap scoring.
- Explicit evidence-sufficiency checks with abstention when unsupported.

Does NOT use paid APIs, external LLMs, or generative hallucination.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from haystack import Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.features import tokenize_simple
from src.ingestion import normalize_text
from src.reranking import MODE_BM25, search_and_rerank

STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "and", "or", "but", "if", "then", "than", "that", "this", "these", "those",
    "what", "which", "who", "whom", "where", "when", "why", "how", "do", "does",
    "did", "can", "could", "should", "would", "may", "might", "will", "it",
    "its", "their", "your", "our", "we", "you", "they", "about", "using", "use",
    "work", "works", "explain", "difference", "between",
}


def split_sentences(text: str) -> List[str]:
    """Split text into sentences while avoiding breaks on version numbers/decimals."""
    clean = normalize_text(text)
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", clean)
    return [p.strip() for p in parts if p.strip()]


def normalize_token(token: str) -> str:
    """Lightweight singular/plural and common English suffix normalization.

    Preserves technical tokens containing digits or symbols (e.g., ``bm25``,
    ``f1``, ``l1``, ``ndcg@k``) unchanged.
    """
    tok = token.lower().strip()
    if len(tok) <= 3 or any(ch.isdigit() or ch in "@_+-" for ch in tok):
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("ed") and len(tok) > 4:
        base = tok[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("es") and len(tok) > 4 and tok[-3] in "sxzho":
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
        return tok[:-1]
    return tok


def _content_tokens(text: str) -> Set[str]:
    raw = tokenize_simple(text)
    return {
        normalize_token(t)
        for t in raw
        if t not in STOPWORDS and normalize_token(t) not in STOPWORDS and len(t) > 1
    }


def _is_technical_term(raw_token: str) -> bool:
    """Identify alphanumeric/symbolic technical tokens (e.g., bm25, f1, ndcg@k)."""
    return any(ch.isdigit() or ch in "@_+-" for ch in raw_token)


def answer_question(
    question: str,
    document_store: InMemoryDocumentStore,
    retrieval_pipeline: Pipeline,
    docs_df: pd.DataFrame,
    mode: str = MODE_BM25,
    top_k_docs: int = 8,
    model=None,
    model_path=None,
    doc_feature_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    min_bm25_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Select the highest-scoring supporting sentence directly from retrieved docs."""
    clean_q = normalize_text(question)
    if not clean_q:
        return {
            "answered": False,
            "question": "",
            "answer": "Please enter a non-empty question.",
            "supporting_text": None,
            "source_document_id": None,
            "source_title": None,
            "source_category": None,
            "retrieval_mode": mode,
            "bm25_score": None,
            "ml_relevance_score": None,
            "sentence_match_score": 0.0,
            "qa_method": "extractive_sentence_selection",
        }

    q_raw = [t for t in tokenize_simple(clean_q) if t not in STOPWORDS and len(t) > 1]
    q_content = {normalize_token(t) for t in q_raw}
    q_tech = {normalize_token(t) for t in q_raw if _is_technical_term(t)}

    if not q_content:
        return {
            "answered": False,
            "question": clean_q,
            "answer": (
                "The knowledge base does not contain sufficient evidence to answer "
                "this question reliably because no informative keywords were detected."
            ),
            "supporting_text": None,
            "source_document_id": None,
            "source_title": None,
            "source_category": None,
            "retrieval_mode": mode,
            "bm25_score": None,
            "ml_relevance_score": None,
            "sentence_match_score": 0.0,
            "qa_method": "extractive_sentence_selection",
        }

    retrieved = search_and_rerank(
        query=clean_q,
        document_store=document_store,
        retrieval_pipeline=retrieval_pipeline,
        docs_df=docs_df,
        mode=mode,
        top_k=top_k_docs,
        model=model,
        model_path=model_path,
        doc_feature_lookup=doc_feature_lookup,
    )

    if not retrieved:
        return {
            "answered": False,
            "question": clean_q,
            "answer": (
                "The knowledge base does not contain a reliable answer because no "
                "matching documents were retrieved."
            ),
            "supporting_text": None,
            "source_document_id": None,
            "source_title": None,
            "source_category": None,
            "retrieval_mode": mode,
            "bm25_score": None,
            "ml_relevance_score": None,
            "sentence_match_score": 0.0,
            "qa_method": "extractive_sentence_selection",
        }

    # Compute lightweight IDF weights over the retrieved candidate pool.
    n_docs = len(retrieved)
    doc_term_sets: List[Set[str]] = [
        _content_tokens(f"{d['title']} {d['content']}") for d in retrieved
    ]
    term_weights: Dict[str, float] = {}
    for term in q_content:
        df = sum(1 for tset in doc_term_sets if term in tset)
        idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        tech_boost = 1.6 if term in q_tech else 1.0
        term_weights[term] = idf * tech_boost
    total_weight = sum(term_weights.values()) or 1.0

    max_bm25 = max(float(d["bm25_score"]) for d in retrieved) or 1.0

    best_candidate: Optional[Dict[str, Any]] = None
    best_combined = -1.0
    best_overlap_count = 0
    best_overlap_ratio = 0.0
    best_doc_title_overlap = 0

    for doc in retrieved:
        doc_bm25 = float(doc["bm25_score"])
        doc_ml = float(doc["ml_relevance_score"]) if doc["ml_relevance_score"] is not None else 0.0
        title_tokens = _content_tokens(doc["title"])
        title_weight_ratio = sum(term_weights[t] for t in (q_content & title_tokens)) / total_weight
        title_overlap_count = len(q_content & title_tokens)

        norm_bm25 = doc_bm25 / max_bm25
        retrieval_prior = norm_bm25 if mode == MODE_BM25 else (0.5 * norm_bm25 + 0.5 * doc_ml)

        for sent in split_sentences(doc["content"]):
            s_tokens = _content_tokens(sent)
            matched_terms = q_content & s_tokens
            direct_overlap = len(matched_terms)
            overlap_ratio = direct_overlap / len(q_content)
            sent_weight_ratio = sum(term_weights[t] for t in matched_terms) / total_weight

            # Penalize sentences that omit a technical token explicitly asked about
            # when the document title also omits it.
            tech_penalty = 0.0
            if q_tech:
                covered_tech = q_tech & (s_tokens | title_tokens)
                if not covered_tech:
                    tech_penalty = 0.25
                elif not (q_tech & s_tokens):
                    tech_penalty = 0.12

            combined = (
                0.55 * sent_weight_ratio
                + 0.30 * title_weight_ratio
                + 0.15 * retrieval_prior
                - tech_penalty
            )

            if combined > best_combined:
                best_combined = combined
                best_overlap_count = direct_overlap
                best_overlap_ratio = overlap_ratio
                best_doc_title_overlap = title_overlap_count
                covered_doc = q_content & (s_tokens | title_tokens)
                best_candidate = {
                    "sent": sent,
                    "doc": doc,
                    "combined": round(float(max(combined, 0.0)), 4),
                    "doc_covered_count": len(covered_doc),
                    "doc_covered_ratio": len(covered_doc) / len(q_content),
                    "matched_tech": bool(q_tech & (s_tokens | title_tokens)) if q_tech else True,
                }

    # Explicit abstention guard to prevent unrelated guesses or hallucinations.
    # Requires: sufficient BM25 signal, at least 1 matched content term inside the
    # selected sentence itself, strong combined score (>= 0.38), coverage across
    # sentence+title (>= 2 terms when query has >= 2 terms, and >= 0.50 ratio),
    # and technical-term coverage when explicitly asked.
    min_doc_covered = 1 if len(q_content) <= 2 else 2
    insufficient = (
        best_candidate is None
        or max_bm25 < min_bm25_threshold
        or best_overlap_count < 1
        or best_candidate["doc_covered_count"] < min_doc_covered
        or best_candidate["doc_covered_ratio"] < 0.50
        or best_candidate["combined"] < 0.40
        or (q_tech and not best_candidate["matched_tech"])
    )

    if insufficient:
        return {
            "answered": False,
            "question": clean_q,
            "answer": (
                "The knowledge base does not contain sufficient evidence to provide "
                "a reliable extractive answer to this question."
            ),
            "supporting_text": None,
            "source_document_id": None,
            "source_title": None,
            "source_category": None,
            "retrieval_mode": mode,
            "bm25_score": round(max_bm25, 4),
            "ml_relevance_score": (
                round(float(retrieved[0]["ml_relevance_score"]), 4)
                if retrieved[0]["ml_relevance_score"] is not None
                else None
            ),
            "sentence_match_score": round(float(max(best_combined, 0.0)), 4),
            "qa_method": "extractive_sentence_selection",
        }

    doc = best_candidate["doc"]
    return {
        "answered": True,
        "question": clean_q,
        "answer": best_candidate["sent"],
        "supporting_text": doc["content"],
        "source_document_id": doc["document_id"],
        "source_title": doc["title"],
        "source_category": doc["category"],
        "retrieval_mode": mode,
        "bm25_score": round(float(doc["bm25_score"]), 4),
        "ml_relevance_score": (
            round(float(doc["ml_relevance_score"]), 4)
            if doc["ml_relevance_score"] is not None
            else None
        ),
        "sentence_match_score": best_candidate["combined"],
        "qa_method": "extractive_sentence_selection",
    }
