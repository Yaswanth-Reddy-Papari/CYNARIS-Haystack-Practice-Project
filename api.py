"""FastAPI deployment entry point for Haystack Search, QA & ML Relevance Scoring.

Kept separate from ``app.py`` (Streamlit UI) so the REST API can be run,
tested, scaled, and consumed independently without loading Streamlit's widget
runtime.

Launch locally (not publicly exposed):
    venv\\Scripts\\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import math
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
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

# Narrowly scoped CORS for local frontend development only.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

# Strict allowlist of readable documentation files (prevents arbitrary path access).
DOCS_ALLOWLIST: Dict[str, Dict[str, str]] = {
    # Getting Started
    "readme": {"title": "Project Overview (README)", "group": "Getting Started", "rel_path": "README.md", "description": "Architecture, quick-start commands, metrics summary, and repo map."},
    "user_guide": {"title": "User Guide", "group": "Getting Started", "rel_path": "docs/user_guide.md", "description": "Step-by-step Windows launch and usage instructions."},
    "frontend_setup": {"title": "Frontend Setup", "group": "Getting Started", "rel_path": "docs/frontend_setup.md", "description": "Next.js launcher scripts, ports, and environment variables."},
    # Internship Reports
    "week1_report": {"title": "Week 1 Report", "group": "Internship Reports", "rel_path": "docs/week1_report.md", "description": "Foundation setup, environment verification, and initial BM25 app."},
    "week2_report": {"title": "Week 2 Report", "group": "Internship Reports", "rel_path": "docs/week2_report.md", "description": "Dataset curation, EDA, feature engineering, scaling, and pipeline."},
    "week3_report": {"title": "Week 3 Report", "group": "Internship Reports", "rel_path": "docs/week3_report.md", "description": "Linear, Logistic, Decision Tree, and Random Forest modeling."},
    "week4_report": {"title": "Week 4 Report", "group": "Internship Reports", "rel_path": "docs/week4_report.md", "description": "Cross-validation, tuning, reranking, packaging, and deployment."},
    "final_project_report": {"title": "Final Project Report", "group": "Internship Reports", "rel_path": "docs/final_project_report.md", "description": "Consolidated end-to-end engineering summary and verified results."},
    # Machine Learning & Evaluation
    "model_card": {"title": "Model Card", "group": "Machine Learning & Evaluation", "rel_path": "models/model_card.md", "description": "Model details, feature contract, metrics, and limitations."},
    "model_performance": {"title": "Model Performance Report", "group": "Machine Learning & Evaluation", "rel_path": "docs/model_performance.md", "description": "Grouped CV, learning curve, tuning deltas, and confusion matrices."},
    "ranking_evaluation": {"title": "Ranking Evaluation Report", "group": "Machine Learning & Evaluation", "rel_path": "docs/ranking_evaluation.md", "description": "Honest BM25 vs. baseline vs. tuned ML ranking comparison."},
    "enhancement_plan": {"title": "Enhancement Plan", "group": "Machine Learning & Evaluation", "rel_path": "docs/enhancement_plan.md", "description": "Two-stage reranking architecture and evaluation design."},
    # Technical Documentation
    "api_documentation": {"title": "API Documentation", "group": "Technical Documentation", "rel_path": "docs/api_documentation.md", "description": "FastAPI endpoints, schemas, validation, and Swagger UI guide."},
    "frontend_architecture": {"title": "Frontend Architecture", "group": "Technical Documentation", "rel_path": "docs/frontend_architecture.md", "description": "Next.js App Router structure, proxy setup, and route map."},
    "ui_design_system": {"title": "UI Design System", "group": "Technical Documentation", "rel_path": "docs/ui_design_system.md", "description": "Exact five-theme color palettes, tokens, and typography rules."},
    "ui_upgrade_report": {"title": "UI Upgrade Report", "group": "Technical Documentation", "rel_path": "docs/ui_upgrade_report.md", "description": "Initial Next.js frontend upgrade summary and dependencies."},
    "ui_refinement_report": {"title": "UI Refinement Report", "group": "Technical Documentation", "rel_path": "docs/ui_refinement_report.md", "description": "Minimal redesign, five new themes, and visual polish summary."},
    "ui_testing_report": {"title": "UI Testing Report", "group": "Technical Documentation", "rel_path": "docs/ui_testing_report.md", "description": "Build, proxy integration, backend tests, and visual check status."},
    "frontend_component_attributions": {"title": "Component Attributions", "group": "Technical Documentation", "rel_path": "docs/frontend_component_attributions.md", "description": "Aceternity UI integrations and custom Haystack components."},
    # Submission & Viva
    "final_submission_checklist": {"title": "Final Submission Checklist", "group": "Submission & Viva", "rel_path": "docs/final_submission_checklist.md", "description": "Pre-publish verification, screenshots, and portal checklist."},
    "deliverables_checklist": {"title": "Deliverables Checklist", "group": "Submission & Viva", "rel_path": "docs/deliverables_checklist.md", "description": "Complete Week 1–4 internship deliverable status tracker."},
    "viva_preparation": {"title": "Viva Preparation Guide", "group": "Submission & Viva", "rel_path": "docs/viva_preparation.md", "description": "28 project-grounded viva questions with technical answers."},
    "demo_script": {"title": "5-Minute Demo Script", "group": "Submission & Viva", "rel_path": "docs/demo_script.md", "description": "Structured live presentation walkthrough across UI and API."},
}


def _sanitize_json(value: Any) -> Any:
    """Recursively convert NaN/Infinity and NumPy scalars into strict RFC-8259 JSON values."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _read_csv_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return _sanitize_json(df.to_dict(orient="records"))


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return _sanitize_json(json.loads(path.read_text(encoding="utf-8")))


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


# ------------------------------------------------------------------
# Read-only frontend support endpoints (safe, zero filesystem exposure)
# ------------------------------------------------------------------
@app.get("/dataset/stats")
def dataset_stats() -> Dict[str, Any]:
    """Return real corpus, category, feature, and relevance-pair summary statistics."""
    state = _initialize_state()
    df: pd.DataFrame = state["docs_df"]
    num_cols = ["word_count", "char_count", "avg_word_length", "unique_word_ratio", "keyword_count"]

    cat_counts = (
        df["category"]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    numeric_summary: Dict[str, Dict[str, float]] = {}
    for col in num_cols:
        s = df[col].astype(float)
        numeric_summary[col] = {
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "max": round(float(s.max()), 4),
        }

    pairs_path = DATA_DIR / "relevance_pairs.csv"
    splits_path = DATA_DIR / "query_splits.csv"
    pairs_info: Dict[str, Any] = {}
    if pairs_path.exists():
        pdf = pd.read_csv(pairs_path)
        pairs_info = {
            "total_pairs": int(len(pdf)),
            "unique_queries": int(pdf["query_id"].nunique()),
            "relevant_pairs": int((pdf["relevance_label"] == 1).sum()),
            "irrelevant_pairs": int((pdf["relevance_label"] == 0).sum()),
        }
    if splits_path.exists():
        sdf = pd.read_csv(splits_path)
        pairs_info["train_queries"] = int((sdf["split"] == "train").sum())
        pairs_info["test_queries"] = int((sdf["split"] == "test").sum())

    return {
        "provenance": "CYNARIS Synthetic Educational KB v1.0",
        "is_synthetic": True,
        "total_documents": int(len(df)),
        "indexed_chunks": int(state["doc_store"].count_documents()),
        "total_categories": int(df["category"].nunique()),
        "null_values_cleaned": int(df.isna().sum().sum()),
        "category_counts": [{"category": str(k), "count": int(v)} for k, v in cat_counts.items()],
        "numeric_summary": numeric_summary,
        "relevance_dataset": pairs_info,
    }


@app.get("/documents")
def list_documents(
    q: Optional[str] = Query(default=None, max_length=200),
    category: Optional[str] = Query(default=None, max_length=120),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=18, ge=1, le=200),
) -> Dict[str, Any]:
    """Searchable, filterable, paginated list of cleaned knowledge-base documents."""
    state = _initialize_state()
    df: pd.DataFrame = state["docs_df"].copy()

    if category and category != "All categories":
        df = df[df["category"] == category]
    if q and q.strip():
        needle = q.strip().lower()
        mask = (
            df["title"].astype(str).str.lower().str.contains(needle, regex=False)
            | df["content"].astype(str).str.lower().str.contains(needle, regex=False)
            | df["keywords"].astype(str).str.lower().str.contains(needle, regex=False)
            | df["document_id"].astype(str).str.lower().str.contains(needle, regex=False)
        )
        df = df[mask]

    total = int(len(df))
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end]

    items = []
    for row in page_df.to_dict(orient="records"):
        items.append(
            _sanitize_json(
                {
                    "document_id": row["document_id"],
                    "title": row["title"],
                    "content": row["content"],
                    "category": row["category"],
                    "source": row["source"],
                    "keywords": row["keywords"],
                    "word_count": row.get("word_count"),
                    "char_count": row.get("char_count"),
                    "avg_word_length": row.get("avg_word_length"),
                    "unique_word_ratio": row.get("unique_word_ratio"),
                    "keyword_count": row.get("keyword_count"),
                }
            )
        )

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(math.ceil(total / page_size), 1),
        "categories": sorted(state["docs_df"]["category"].unique().tolist()),
        "items": items,
    }


@app.get("/documents/{document_id}")
def get_document(document_id: str) -> Dict[str, Any]:
    """Return full details and keyword-related documents for one document_id."""
    state = _initialize_state()
    df: pd.DataFrame = state["docs_df"]
    match = df[df["document_id"] == document_id]
    if match.empty:
        raise HTTPException(status_code=404, detail="Document not found.")

    row = _sanitize_json(match.iloc[0].to_dict())
    kw_set = {
        k.strip().lower()
        for k in str(row.get("keywords", "")).split(";")
        if k.strip() and k.strip().lower() != "not specified"
    }

    related = []
    for other in df.to_dict(orient="records"):
        oid = str(other["document_id"])
        if oid == document_id:
            continue
        okw = {
            k.strip().lower()
            for k in str(other.get("keywords", "")).split(";")
            if k.strip() and k.strip().lower() != "not specified"
        }
        shared = sorted(kw_set & okw)
        if shared or other["category"] == row["category"]:
            related.append(
                {
                    "document_id": oid,
                    "title": other["title"],
                    "category": other["category"],
                    "shared_keywords": shared,
                    "score": len(shared) * 2 + (1 if other["category"] == row["category"] else 0),
                }
            )
    related.sort(key=lambda r: (-r["score"], r["document_id"]))

    return {"document": row, "related": related[:6]}


@app.get("/analytics")
def get_analytics() -> Dict[str, Any]:
    """Return actual saved ML evaluation, CV, tuning, feature importance, and ranking metrics."""
    eval_details = _read_json_safe(MODELS_DIR / "evaluation_details.json")
    ranking_eval = _read_json_safe(MODELS_DIR / "ranking_evaluation.json")
    tuning_summary = _read_json_safe(MODELS_DIR / "tuning_summary.json")
    prod_meta = _read_json_safe(PRODUCTION_META_PATH)

    # Extract actual feature importances & LR coefficients straight from fitted models.
    feature_importances: Dict[str, List[Dict[str, Any]]] = {}
    dt_path = MODELS_DIR / "decision_tree.pkl"
    rf_path = MODELS_DIR / "random_forest.pkl"
    lr_base_path = MODELS_DIR / "best_model.pkl"
    lr_tuned_path = MODELS_DIR / "tuned_model.pkl"

    if dt_path.exists():
        dt_m = joblib.load(dt_path).named_steps["model"]
        feature_importances["decision_tree"] = [
            {"feature": f, "importance": round(float(v), 6)}
            for f, v in zip(MODEL_FEATURES, dt_m.feature_importances_)
        ]
    if rf_path.exists():
        rf_m = joblib.load(rf_path).named_steps["model"]
        feature_importances["random_forest"] = [
            {"feature": f, "importance": round(float(v), 6)}
            for f, v in zip(MODEL_FEATURES, rf_m.feature_importances_)
        ]
    lr_coefficients: List[Dict[str, Any]] = []
    if lr_base_path.exists() and lr_tuned_path.exists():
        b_coef = joblib.load(lr_base_path).named_steps["model"].coef_[0]
        t_coef = joblib.load(lr_tuned_path).named_steps["model"].coef_[0]
        lr_coefficients = [
            {
                "feature": f,
                "baseline_coef": round(float(b), 6),
                "tuned_l1_coef": round(float(t), 6),
            }
            for f, b, t in zip(MODEL_FEATURES, b_coef, t_coef)
        ]

    rules_path = MODELS_DIR / "decision_tree_rules.txt"
    rules_text = rules_path.read_text(encoding="utf-8") if rules_path.exists() else ""

    return _sanitize_json(
        {
            "results": _read_csv_records(MODELS_DIR / "results.csv"),
            "baseline_vs_tuned": _read_csv_records(MODELS_DIR / "baseline_vs_tuned.csv"),
            "cross_validation": _read_csv_records(MODELS_DIR / "cross_validation_results.csv"),
            "learning_curve": _read_csv_records(MODELS_DIR / "learning_curve_results.csv"),
            "hyperparameter_search": _read_csv_records(MODELS_DIR / "hyperparameter_search_results.csv"),
            "ranking_results": _read_csv_records(MODELS_DIR / "ranking_results.csv"),
            "ranking_per_query": _read_csv_records(MODELS_DIR / "ranking_per_query.csv"),
            "ranking_evaluation": ranking_eval,
            "evaluation_details": eval_details,
            "tuning_summary": tuning_summary,
            "production_metadata": prod_meta,
            "feature_importances": feature_importances,
            "lr_coefficients": lr_coefficients,
            "decision_tree_rules": rules_text,
        }
    )


@app.get("/knowledge-graph")
def knowledge_graph(max_edges: int = Query(default=280, ge=20, le=800)) -> Dict[str, Any]:
    """Return deterministic 3D category/keyword-based knowledge graph (NOT semantic embeddings)."""
    state = _initialize_state()
    df: pd.DataFrame = state["docs_df"]
    categories = sorted(df["category"].unique().tolist())
    n_cats = len(categories)

    # Place 12 categories evenly on a double-ring 3D sphere for clear visual clustering.
    cluster_centers: Dict[str, List[float]] = {}
    for idx, cat in enumerate(categories):
        angle = (2.0 * math.pi * idx) / n_cats
        ring_radius = 9.5
        elev = math.sin(idx * 1.15) * 3.8
        cluster_centers[cat] = [
            round(math.cos(angle) * ring_radius, 3),
            round(elev, 3),
            round(math.sin(angle) * ring_radius, 3),
        ]

    cat_offsets: Dict[str, int] = {c: 0 for c in categories}
    nodes: List[Dict[str, Any]] = []
    kw_maps: Dict[str, set] = {}

    for row in df.to_dict(orient="records"):
        doc_id = str(row["document_id"])
        cat = str(row["category"])
        i = cat_offsets[cat]
        cat_offsets[cat] += 1
        cx, cy, cz = cluster_centers[cat]

        # Deterministic Fibonacci-like mini-shell inside each category cluster.
        theta = i * 2.399963229728653  # golden angle
        phi = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * ((i + 0.5) / 15.0))))
        local_r = 1.65 + ((int(row.get("word_count", 55)) - 42) / 55.0) * 1.15

        x = cx + local_r * math.sin(phi) * math.cos(theta)
        y = cy + local_r * math.cos(phi)
        z = cz + local_r * math.sin(phi) * math.sin(theta)

        kws = [
            k.strip().lower()
            for k in str(row.get("keywords", "")).split(";")
            if k.strip() and k.strip().lower() != "not specified"
        ]
        kw_maps[doc_id] = set(kws)

        nodes.append(
            {
                "id": doc_id,
                "title": str(row["title"]),
                "category": cat,
                "source": str(row["source"]),
                "keywords": kws,
                "word_count": int(row.get("word_count", 0)),
                "excerpt": str(row["content"])[:220],
                "position": [round(x, 3), round(y, 3), round(z, 3)],
            }
        )

    # Real keyword-overlap edges (share >= 2 curated keywords).
    edge_candidates: List[Dict[str, Any]] = []
    doc_ids = [n["id"] for n in nodes]
    cat_of = {n["id"]: n["category"] for n in nodes}

    for i in range(len(doc_ids)):
        id_a = doc_ids[i]
        set_a = kw_maps[id_a]
        if not set_a:
            continue
        for j in range(i + 1, len(doc_ids)):
            id_b = doc_ids[j]
            shared = set_a & kw_maps[id_b]
            if len(shared) >= 2:
                edge_candidates.append(
                    {
                        "source": id_a,
                        "target": id_b,
                        "weight": len(shared),
                        "shared_keywords": sorted(shared),
                        "relationship_type": (
                            "cross_category_keyword_overlap"
                            if cat_of[id_a] != cat_of[id_b]
                            else "keyword_overlap"
                        ),
                    }
                )

    edge_candidates.sort(key=lambda e: (-e["weight"], e["source"], e["target"]))
    edges = edge_candidates[:max_edges]

    return {
        "layout_method": "category_cluster_deterministic_3d",
        "layout_disclaimer": (
            "Spatial positions reflect curated category clusters and deterministic offsets, "
            "NOT semantic neural embeddings. Edges connect documents sharing >= 2 curated keywords."
        ),
        "categories": [
            {"name": cat, "center": cluster_centers[cat], "count": cat_offsets[cat]}
            for cat in categories
        ],
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
    }


@app.get("/docs-list")
def list_project_docs() -> Dict[str, Any]:
    """Return the allowlisted project markdown documents."""
    items = []
    for slug, info in DOCS_ALLOWLIST.items():
        path = PROJECT_ROOT / info["rel_path"]
        if path.exists():
            items.append(
                {
                    "slug": slug,
                    "title": info["title"],
                    "group": info["group"],
                    "description": info.get("description", ""),
                    "size_bytes": path.stat().st_size,
                }
            )
    return {"items": items}


@app.get("/docs-content/{doc_slug}")
def read_project_doc(doc_slug: str) -> Dict[str, Any]:
    """Safely return Markdown content for an allowlisted project document."""
    info = DOCS_ALLOWLIST.get(doc_slug)
    if not info:
        raise HTTPException(status_code=404, detail="Document not found in allowlist.")
    path = PROJECT_ROOT / info["rel_path"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Document file is unavailable.")
    return {
        "slug": doc_slug,
        "title": info["title"],
        "group": info["group"],
        "content": path.read_text(encoding="utf-8"),
    }
