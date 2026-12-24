"""Streamlit UI — Haystack: Intelligent Document Search & Question Answering.

Kept separate from ``api.py`` (FastAPI REST service). Both reuse the exact same
modular backend in ``preprocessing/`` and ``src/``.

Launch with:
    venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.pipeline import build_search_index_from_csv
from src.ingestion import DEFAULT_KEYWORDS_FALLBACK
from src.question_answering import answer_question
from src.reranking import (
    DEFAULT_MODEL_PATHS,
    MODE_BASELINE_ML,
    MODE_BM25,
    MODE_LABELS,
    MODE_TUNED_ML,
    SCORE_DISCLAIMER,
    VALID_MODES,
    build_doc_feature_lookup,
    load_reranker_model,
    search_and_rerank,
)

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
SAMPLE_CSV = DATA_DIR / "sample_dataset.csv"


@st.cache_resource(show_spinner="Loading Haystack index and ML models...")
def load_app_resources() -> Dict[str, Any]:
    """Load preprocessed corpus, Haystack BM25 pipeline, and fitted ML models once."""
    processed_df, chunked_df, doc_store, retrieval_pipeline = build_search_index_from_csv(
        str(SAMPLE_CSV), top_k=20
    )
    doc_lookup = build_doc_feature_lookup(processed_df)

    models: Dict[str, Any] = {MODE_BM25: None}
    for mode, path in DEFAULT_MODEL_PATHS.items():
        models[mode] = load_reranker_model(path) if path.exists() else None

    return {
        "processed_df": processed_df,
        "chunked_df": chunked_df,
        "doc_store": doc_store,
        "retrieval_pipeline": retrieval_pipeline,
        "doc_lookup": doc_lookup,
        "models": models,
    }


@st.cache_data
def load_csv_if_exists(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_json_if_exists(path_str: str) -> Dict[str, Any]:
    path = Path(path_str)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _render_search_tab(res: Dict[str, Any], selected_mode: str, top_k: int, selected_category: str) -> None:
    st.subheader("Intelligent Document Search")
    st.caption(
        "Retrieve candidate documents with Haystack BM25 and optionally rerank using "
        "fitted Logistic Regression pipelines."
    )

    example_queries = [
        "BM25 keyword retrieval in Haystack pipeline",
        "handling class imbalance and data leakage",
        "StandardScaler and MinMaxScaler feature scaling",
        "FastAPI Pydantic validation and Uvicorn serving",
        "RAG chunk size overlap and source citations",
        "confusion matrix precision recall and f1 score",
    ]
    chosen_example = st.selectbox(
        "Optional example query",
        ["(Type your own query below)"] + example_queries,
        index=0,
    )
    default_q = (
        chosen_example
        if chosen_example != "(Type your own query below)"
        else "BM25 keyword retrieval in Haystack pipeline"
    )

    col_q, col_btn = st.columns([4.5, 1.0])
    with col_q:
        query = st.text_input("Search query", value=default_q, placeholder="Enter keywords or a question...")
    with col_btn:
        st.write("")
        st.write("")
        run_clicked = st.button("Search", type="primary", width="stretch")

    if run_clicked or query.strip():
        clean_query = query.strip()
        if not clean_query:
            st.warning("Please enter a non-empty search query.")
            return

        model_obj = res["models"].get(selected_mode)
        if selected_mode != MODE_BM25 and model_obj is None:
            st.error(f"Model artifact for mode `{selected_mode}` is missing.")
            return

        t0 = time.perf_counter()
        results = search_and_rerank(
            query=clean_query,
            document_store=res["doc_store"],
            retrieval_pipeline=res["retrieval_pipeline"],
            docs_df=res["processed_df"],
            mode=selected_mode,
            top_k=top_k,
            model=model_obj,
            category_filter=selected_category,
            doc_feature_lookup=res["doc_lookup"],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Results Returned", len(results))
        m2.metric("Retrieval Mode", selected_mode)
        m3.metric("Execution Time", f"{elapsed_ms:.1f} ms")

        if not results:
            st.info("No matching documents found. Try another query or reset the category filter.")
            return

        if selected_mode != MODE_BM25:
            st.caption(f"Note: {SCORE_DISCLAIMER}")

        table_rows: List[Dict[str, Any]] = []
        for item in results:
            ml_score_txt = (
                f"{item['ml_relevance_score']:.4f}"
                if item["ml_relevance_score"] is not None
                else "N/A"
            )
            header = (
                f"#{item['rank']} — {item['title']} | "
                f"BM25: {item['bm25_score']:.4f}"
                + (f" | ML Est. Score: {ml_score_txt}" if item["ml_relevance_score"] is not None else "")
                + f" | [{item['category']}]"
            )
            with st.expander(header, expanded=(item["rank"] <= 2)):
                st.write(item["content"])
                kw_part = (
                    f" • **Keywords:** {item['keywords']}"
                    if item["keywords"] and item["keywords"] != DEFAULT_KEYWORDS_FALLBACK
                    else ""
                )
                st.caption(
                    f"**ID:** `{item['document_id']}` • **Category:** {item['category']} • "
                    f"**Source:** {item['source']}{kw_part}"
                )

            table_rows.append(
                {
                    "Rank": item["rank"],
                    "Document ID": item["document_id"],
                    "Title": item["title"],
                    "Category": item["category"],
                    "BM25 Score": round(item["bm25_score"], 4),
                    "ML Est. Relevance": (
                        round(item["ml_relevance_score"], 4)
                        if item["ml_relevance_score"] is not None
                        else None
                    ),
                }
            )

        st.markdown("#### Ranked Results Summary Table")
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)


def _render_qa_tab(res: Dict[str, Any], selected_mode: str) -> None:
    st.subheader("Extractive Question Answering")
    st.caption(
        "Selects the best-matching sentence directly from retrieved knowledge-base passages "
        "(extractive selection — NOT generative LLM question answering)."
    )

    sample_questions = [
        "How does BM25 rank documents?",
        "Why does accuracy fail on imbalanced classification?",
        "What is the difference between StandardScaler and MinMaxScaler?",
        "What is Retrieval-Augmented Generation?",
        "What is the current stock price of Apple today?",
    ]
    selected_q = st.selectbox(
        "Optional example question (last item tests abstention)",
        ["(Type your own question below)"] + sample_questions,
        index=0,
    )
    default_question = (
        selected_q if selected_q != "(Type your own question below)" else "How does BM25 rank documents?"
    )

    question = st.text_input("Your question", value=default_question)
    if st.button("Get Extractive Answer", type="primary") or question.strip():
        clean_q = question.strip()
        if not clean_q:
            st.warning("Please enter a non-empty question.")
            return

        model_obj = res["models"].get(selected_mode)
        qa_out = answer_question(
            question=clean_q,
            document_store=res["doc_store"],
            retrieval_pipeline=res["retrieval_pipeline"],
            docs_df=res["processed_df"],
            mode=selected_mode,
            top_k_docs=8,
            model=model_obj,
            doc_feature_lookup=res["doc_lookup"],
        )

        if qa_out["answered"]:
            st.success(f"**Extracted Answer:** {qa_out['answer']}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Source Document", qa_out["source_document_id"])
            c2.metric("BM25 Score", f"{qa_out['bm25_score']:.4f}")
            c3.metric(
                "ML Est. Relevance",
                f"{qa_out['ml_relevance_score']:.4f}"
                if qa_out["ml_relevance_score"] is not None
                else "N/A",
            )
            st.markdown(f"**Source Title:** {qa_out['source_title']} (`{qa_out['source_category']}`)")
            with st.expander("View full supporting passage", expanded=True):
                st.write(qa_out["supporting_text"])
        else:
            st.warning(qa_out["answer"])
            st.caption("No answer or source was fabricated.")


def _render_performance_tab() -> None:
    st.subheader("Model & Ranking Performance")
    st.info(
        "Classification metrics (`F1`, `ROC-AUC`, `Recall`) evaluate binary query-document pairs independently. "
        "Ranking metrics (`P@K`, `R@K`, `MRR`, `nDCG@K`) evaluate actual document ordering within each query. "
        "They are presented separately below."
    )

    st.markdown("### 1. Classification Models (Query-Grouped Split, 27 Train / 9 Held-Out Queries)")
    results_df = load_csv_if_exists(str(MODELS_DIR / "results.csv"))
    if not results_df.empty:
        display_cols = [
            "task_type", "display_name", "cv_f1_mean", "cv_f1_std",
            "cv_roc_auc_mean", "test_accuracy", "test_precision",
            "test_recall", "test_f1", "test_roc_auc", "test_mae", "test_rmse", "test_r2",
        ]
        avail = [c for c in display_cols if c in results_df.columns]
        st.dataframe(results_df[avail], width="stretch", hide_index=True)

    comp_df = load_csv_if_exists(str(MODELS_DIR / "baseline_vs_tuned.csv"))
    if not comp_df.empty:
        st.markdown("#### Baseline vs. Tuned Logistic Regression")
        st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        p = FIGURES_DIR / "week4_learning_curve.png"
        if p.exists():
            st.image(str(p), caption="Query-Grouped Learning Curve (Baseline LR)", width="stretch")
    with c2:
        p = FIGURES_DIR / "week4_baseline_vs_tuned_roc.png"
        if p.exists():
            st.image(str(p), caption="Held-Out ROC Curve: Baseline vs. Tuned LR", width="stretch")

    st.divider()
    st.markdown("### 2. Retrieval Ranking Evaluation (9 Held-Out Queries, Identical Pools)")
    ranking_df = load_csv_if_exists(str(MODELS_DIR / "ranking_results.csv"))
    if not ranking_df.empty:
        st.dataframe(ranking_df, width="stretch", hide_index=True)
        st.caption(
            "Honest finding: Pure BM25 achieved the highest ranking scores on this synthetic lexical corpus "
            "(P@1=1.0000, MRR=1.0000). Between ML rerankers, tuned L1 LR outperformed baseline LR on nDCG@5. "
            "Full-corpus metrics treat unjudged documents (170 of 180 per query) as 0 solely as a lower bound."
        )

    rp = FIGURES_DIR / "ranking_comparison.png"
    if rp.exists():
        st.image(str(rp), caption="BM25 vs. Baseline ML vs. Tuned L1 ML Ranking Comparison", width="stretch")


def _render_dataset_tab(res: Dict[str, Any]) -> None:
    st.subheader("Dataset Overview")
    df = res["processed_df"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Documents", len(df))
    k2.metric("Indexed Chunks", res["doc_store"].count_documents())
    k3.metric("Categories", df["category"].nunique())
    k4.metric("Null Values (Cleaned)", int(df.isna().sum().sum()))

    left, right = st.columns([1.2, 1.0])
    with left:
        cat_counts = df["category"].value_counts().sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        bars = ax.barh(cat_counts.index, cat_counts.values, color="#2E6F95")
        ax.set_title("Documents per Technical Category")
        ax.set_xlabel("Document Count")
        ax.set_xlim(0, cat_counts.max() + 2.5)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Numeric Feature Summary**")
        num_cols = ["word_count", "char_count", "avg_word_length", "unique_word_ratio", "keyword_count"]
        st.dataframe(df[num_cols].describe().round(2), width="stretch")

    st.markdown("**Sample Records (`data/cleaned_dataset.csv`)**")
    st.dataframe(df[["document_id", "title", "category", "source", "word_count", "keyword_count"]].head(12), width="stretch", hide_index=True)


def _render_about_tab() -> None:
    st.subheader("About the Project")
    st.markdown(
        """
**Haystack — Intelligent Document Search & Question Answering** is a local, CPU-only
CYNARIS AI/ML Internship Practice Project built with:

- **Haystack AI (`3.3.0`)**: `InMemoryDocumentStore`, `InMemoryBM25Retriever`, `Pipeline`
- **Scikit-learn (`1.7.2`)**: `SimpleImputer`, `StandardScaler`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`
- **Streamlit (`1.65.0`)**: Interactive UI (`app.py`)
- **FastAPI (`0.162.5`) + Uvicorn**: Separate REST API entry point (`api.py`)

### Key Architecture Principles
- **Default retrieval vs. packaged ML model:** Default document search uses **`bm25_only`** (best evaluated ranking in Phase 6). **`models/production_pipeline.pkl`** (tuned L1 Logistic Regression) powers `POST /predict` and optional `bm25_tuned_ml` reranking.
- **Two separate entry points:** `app.py` (Streamlit UI) and `api.py` (FastAPI REST API) share identical backend modules in `src/` and `preprocessing/`.
- **Offline & zero API keys:** No paid APIs, external LLM calls, or large neural model downloads.
- **Query-grouped validation:** All splits and 5-fold `StratifiedGroupKFold` CV group by `query_id` with zero overlap.
- **Synthetic educational notice:** All 180 documents and 360 relevance pairs are originally authored synthetic educational records (`CYNARIS Synthetic Educational KB v1.0`). No external citations are fabricated.
"""
    )
    meta = load_json_if_exists(str(MODELS_DIR / "production_metadata.json"))
    if meta:
        st.markdown("### Production Package Summary (`models/production_pipeline.pkl`)")
        st.json(
            {
                "model_name": meta.get("model_name"),
                "model_version": meta.get("model_version"),
                "feature_names": meta.get("feature_names"),
                "active_nonzero_features": meta.get("active_nonzero_features"),
                "best_hyperparameters": meta.get("best_hyperparameters"),
                "limitations": meta.get("limitations"),
            }
        )


def main() -> None:
    st.set_page_config(
        page_title="Haystack — Intelligent Document Search & QA",
        page_icon="🔎",
        layout="wide",
    )

    st.title("Haystack — Intelligent Document Search & Question Answering")
    st.caption("CYNARIS AI/ML Internship | NLP and Machine Learning Practice Project")
    st.info(
        "**Educational Notice:** This application searches a **synthetic educational knowledge base** "
        "(180 documents, 12 categories). Model scores are estimated relevance scores — not calibrated confidence percentages."
    )

    if not SAMPLE_CSV.exists():
        st.error(f"Dataset not found at `{SAMPLE_CSV}`.")
        st.stop()

    res = load_app_resources()

    # Sidebar controls shared across Search & QA tabs
    st.sidebar.header("Search Controls")
    selected_mode = st.sidebar.selectbox(
        "Retrieval mode",
        list(VALID_MODES),
        index=list(VALID_MODES).index(MODE_BM25),
        format_func=lambda m: MODE_LABELS[m],
    )
    st.sidebar.caption(
        "Default: **bm25_only** (strongest ranking in Phase 6 evaluation). "
        "ML reranking modes remain selectable for comparison; `POST /predict` uses "
        "`models/production_pipeline.pkl` (tuned L1 Logistic Regression)."
    )
    top_k = st.sidebar.slider("Top-K results", min_value=1, max_value=15, value=5)
    categories = ["All categories"] + sorted(res["processed_df"]["category"].unique().tolist())
    selected_category = st.sidebar.selectbox("Category filter (Search tab)", categories)
    st.sidebar.divider()
    st.sidebar.caption("FastAPI backend runs separately via `api.py` on `127.0.0.1:8000`.")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Intelligent Search",
            "Question Answering",
            "Model Performance",
            "Dataset Overview",
            "About the Project",
        ]
    )
    with tab1:
        _render_search_tab(res, selected_mode, top_k, selected_category)
    with tab2:
        _render_qa_tab(res, selected_mode)
    with tab3:
        _render_performance_tab()
    with tab4:
        _render_dataset_tab(res)
    with tab5:
        _render_about_tab()


if __name__ == "__main__":
    main()
