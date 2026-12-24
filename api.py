"""FastAPI deployment entry point for Haystack Search, QA & ML Relevance Scoring.

Kept separate from ``app.py`` (Streamlit UI) so the REST API can be run,
tested, scaled, and consumed independently without loading Streamlit's widget
runtime.

Launch locally (not publicly exposed):
    venv\\Scripts\\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.pipeline import build_search_index_from_csv
from src.modeling import MODEL_FEATURES
from src.question_answering import answer_question
from src.reranking import (
    DEFAULT_MODEL_PATHS,
    MODE_BASELINE_ML,
    MODE_BM25,
    MODE_TUNED_ML,
    SCORE_DISCLAIMER,
    build_doc_feature_lookup,
    load_reranker_model,
    search_and_rerank,
)

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLE_CSV = DATA_DIR / "sample_dataset.csv"
PRODUCTION_MODEL_PATH = MODELS_DIR / "production_pipeline.pkl"
PRODUCTION_META_PATH = MODELS_DIR / "production_metadata.json"

RetrievalMode = Literal["bm25_only", "bm25_baseline_ml", "bm25_tuned_ml"]

# In-memory application state populated once at startup.
_STATE: Dict[str, Any] = {}


def _initialize_state() -> Dict[str, Any]:
    """Load preprocessed corpus, Haystack BM25 index, and fitted model pipelines once."""
    if _STATE.get("initialized"):
        return _STATE

    docs_df, _, doc_store, retrieval_pipeline = build_search_index_from_csv(
        str(SAMPLE_CSV), top_k=20
    )
    doc_lookup = build_doc_feature_lookup(docs_df)

    prod_model = load_reranker_model(PRODUCTION_MODEL_PATH) if PRODUCTION_MODEL_PATH.exists() else None
    baseline_model = (
        load_reranker_model(DEFAULT_MODEL_PATHS[MODE_BASELINE_ML])
        if DEFAULT_MODEL_PATHS[MODE_BASELINE_ML].exists()
        else None
    )
    tuned_model = (
        load_reranker_model(DEFAULT_MODEL_PATHS[MODE_TUNED_ML])
        if DEFAULT_MODEL_PATHS[MODE_TUNED_ML].exists()
        else None
    )

    prod_meta: Dict[str, Any] = {}
    if PRODUCTION_META_PATH.exists():
        prod_meta = json.loads(PRODUCTION_META_PATH.read_text(encoding="utf-8"))

    _STATE.update(
        {
            "initialized": True,
            "docs_df": docs_df,
            "doc_store": doc_store,
            "retrieval_pipeline": retrieval_pipeline,
            "doc_lookup": doc_lookup,
            "production_model": prod_model,
            "baseline_model": baseline_model,
            "tuned_model": tuned_model,
            "production_metadata": prod_meta,
        }
    )
    return _STATE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _initialize_state()
    yield


app = FastAPI(
    title="Haystack Document Search & Relevance Scoring API",
    description=(
        "Local CPU-only REST API for Haystack BM25 retrieval (default mode: bm25_only, "
        "which achieved the strongest ranking scores in evaluation), optional ML relevance "
        "reranking (bm25_baseline_ml, bm25_tuned_ml), and extractive question answering. "
        "The packaged production ML model (models/production_pipeline.pkl — tuned L1 Logistic "
        "Regression) powers POST /predict and optional bm25_tuned_ml reranking. "
        "Estimated relevance scores are NOT calibrated confidence percentages."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------
# Pydantic Schemas
# ------------------------------------------------------------------
class PredictRequest(BaseModel):
    bm25_score: float = Field(..., ge=0.0, description="Okapi BM25 score from corpus")
    query_doc_token_overlap: float = Field(..., ge=0.0, description="Shared unique token count")
    query_doc_jaccard: float = Field(..., ge=0.0, le=1.0, description="Jaccard similarity in [0, 1]")
    query_length: float = Field(..., ge=1.0, description="Token count of the query")
    word_count: float = Field(..., ge=0.0, description="Document word count")
    char_count: float = Field(..., ge=0.0, description="Document character count")
    avg_word_length: float = Field(..., ge=0.0, description="Mean token length in characters")
    unique_word_ratio: float = Field(..., ge=0.0, le=1.0, description="Type-token ratio in [0, 1]")
    keyword_count: float = Field(..., ge=0.0, description="Count of curated document keywords")


class PredictResponse(BaseModel):
    predicted_label: int
    relevance_score: float
    model_version: str
    score_note: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: RetrievalMode = Field(default=MODE_BM25)
    category: Optional[str] = Field(default=None)


class SearchResultItem(BaseModel):
    rank: int
    document_id: str
    title: str
    content: str
    category: str
    source: str
    keywords: str
    bm25_score: float
    ml_relevance_score: Optional[float] = None
    retrieval_mode: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    top_k: int
    result_count: int
    execution_time_ms: float
    score_note: str
    results: List[SearchResultItem]


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    mode: RetrievalMode = Field(default=MODE_BM25)
    top_k_docs: int = Field(default=8, ge=1, le=20)


class AnswerResponse(BaseModel):
    answered: bool
    question: str
    answer: str
    supporting_text: Optional[str] = None
    source_document_id: Optional[str] = None
    source_title: Optional[str] = None
    source_category: Optional[str] = None
    retrieval_mode: str
    bm25_score: Optional[float] = None
    ml_relevance_score: Optional[float] = None
    sentence_match_score: float
    qa_method: str
    score_note: str


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------
@app.get("/")
def root() -> Dict[str, Any]:
    """Basic API discovery endpoint."""
    return {
        "service": "Haystack Document Search & Relevance Scoring API",
        "version": "1.0.0",
        "default_search_mode": MODE_BM25,
        "production_ml_model": "Tuned L1 Logistic Regression (powers /predict & bm25_tuned_ml)",
        "docs_url": "/docs",
        "endpoints": ["/health", "/model-info", "/predict", "/search", "/answer"],
        "notice": "Uses synthetic educational knowledge base; runs locally on CPU.",
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service health, model availability, and indexed document count."""
    state = _initialize_state()
    meta = state["production_metadata"]
    return {
        "status": "ok",
        "model_available": state["production_model"] is not None,
        "baseline_model_available": state["baseline_model"] is not None,
        "tuned_model_available": state["tuned_model"] is not None,
        "model_version": meta.get("model_version", "unknown"),
        "indexed_documents": int(state["doc_store"].count_documents()),
    }


@app.get("/model-info")
def model_info() -> Dict[str, Any]:
    """Return model metadata, 9-feature contract, and actual evaluation metrics."""
    state = _initialize_state()
    meta = state["production_metadata"]
    if not meta:
        raise HTTPException(status_code=503, detail="Model metadata is unavailable.")
    return {
        "model_name": meta.get("model_name"),
        "model_version": meta.get("model_version"),
        "feature_names": meta.get("feature_names", list(MODEL_FEATURES)),
        "active_nonzero_features": meta.get("active_nonzero_features", []),
        "best_hyperparameters": meta.get("best_hyperparameters", {}),
        "selection_rationale": meta.get("selection_rationale"),
        "dataset_provenance": meta.get("dataset_provenance"),
        "classification_metrics": meta.get("classification_metrics"),
        "ranking_metrics_snapshot": meta.get("ranking_metrics_snapshot"),
        "limitations": meta.get("limitations", []),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Predict relevance label and estimated relevance score from 9 numeric features."""
    state = _initialize_state()
    model = state["production_model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Production model is unavailable.")

    row_dict = payload.model_dump()
    X_in = pd.DataFrame([[row_dict[feat] for feat in MODEL_FEATURES]], columns=MODEL_FEATURES)
    try:
        prob = float(model.predict_proba(X_in)[0, 1])
        pred = int(model.predict(X_in)[0])
    except Exception:
        raise HTTPException(status_code=500, detail="Model inference failed.")

    meta = state["production_metadata"]
    return PredictResponse(
        predicted_label=pred,
        relevance_score=round(prob, 6),
        model_version=str(meta.get("model_version", "1.0.0")),
        score_note=SCORE_DISCLAIMER,
    )


@app.post("/search", response_model=SearchResponse)
def search(payload: SearchRequest) -> SearchResponse:
    """Retrieve and optionally ML-rerank documents matching a query."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=422, detail="Query must not be blank.")

    state = _initialize_state()
    selected_model = None
    if payload.mode == MODE_BASELINE_ML:
        selected_model = state["baseline_model"]
        if selected_model is None:
            raise HTTPException(status_code=503, detail="Baseline model is unavailable.")
    elif payload.mode == MODE_TUNED_ML:
        selected_model = state["tuned_model"]
        if selected_model is None:
            raise HTTPException(status_code=503, detail="Tuned model is unavailable.")

    t0 = time.perf_counter()
    try:
        ranked = search_and_rerank(
            query=clean_query,
            document_store=state["doc_store"],
            retrieval_pipeline=state["retrieval_pipeline"],
            docs_df=state["docs_df"],
            mode=payload.mode,
            top_k=payload.top_k,
            model=selected_model,
            category_filter=payload.category,
            doc_feature_lookup=state["doc_lookup"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Requested reranker model is unavailable.")
    except Exception:
        raise HTTPException(status_code=500, detail="Search execution failed.")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    items = [
        SearchResultItem(
            rank=r["rank"],
            document_id=r["document_id"],
            title=r["title"],
            content=r["content"],
            category=r["category"],
            source=r["source"],
            keywords=r["keywords"],
            bm25_score=r["bm25_score"],
            ml_relevance_score=r["ml_relevance_score"],
            retrieval_mode=r["retrieval_mode"],
        )
        for r in ranked
    ]
    note = SCORE_DISCLAIMER if payload.mode != MODE_BM25 else "Unbounded Okapi BM25 lexical score."
    return SearchResponse(
        query=clean_query,
        mode=payload.mode,
        top_k=payload.top_k,
        result_count=len(items),
        execution_time_ms=round(elapsed_ms, 2),
        score_note=note,
        results=items,
    )


@app.post("/answer", response_model=AnswerResponse)
def answer(payload: AnswerRequest) -> AnswerResponse:
    """Return an extractive answer grounded in retrieved documents."""
    clean_q = payload.question.strip()
    if not clean_q:
        raise HTTPException(status_code=422, detail="Question must not be blank.")

    state = _initialize_state()
    selected_model = None
    if payload.mode == MODE_BASELINE_ML:
        selected_model = state["baseline_model"]
        if selected_model is None:
            raise HTTPException(status_code=503, detail="Baseline model is unavailable.")
    elif payload.mode == MODE_TUNED_ML:
        selected_model = state["tuned_model"]
        if selected_model is None:
            raise HTTPException(status_code=503, detail="Tuned model is unavailable.")

    try:
        qa_out = answer_question(
            question=clean_q,
            document_store=state["doc_store"],
            retrieval_pipeline=state["retrieval_pipeline"],
            docs_df=state["docs_df"],
            mode=payload.mode,
            top_k_docs=payload.top_k_docs,
            model=selected_model,
            doc_feature_lookup=state["doc_lookup"],
        )
    except Exception:
        raise HTTPException(status_code=500, detail="Question answering failed.")

    qa_note = (
        SCORE_DISCLAIMER
        if payload.mode != MODE_BM25
        else "Extractive sentence matching using BM25 retrieval (default mode)."
    )
    return AnswerResponse(**qa_out, score_note=qa_note)
