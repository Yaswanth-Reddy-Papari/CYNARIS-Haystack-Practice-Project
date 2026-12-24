# Week 3 Day 5 — Enhancement Plan: ML-Powered Haystack Reranking

**Project:** Haystack — Intelligent Document Search and Question Answering System  
**Program:** CYNARIS AI/ML Internship Practice Project  
**Status:** Design specification only (integration deferred to the next phase)

---

## 1. Limitations of Current BM25-Only Search

The Phase 3 baseline uses Haystack's `InMemoryBM25Retriever` directly against `data/sample_dataset.csv` (`180` documents). While fast and transparent, pure BM25 has notable limitations:

1. **Unbounded, query-dependent scores:** Raw BM25 scores vary across query length and IDF rarity, making it hard to communicate a consistent relevance confidence level (`0`–`1`) to end users.
2. **No multi-signal fusion:** BM25 relies solely on term frequency, IDF, and document length normalization—it cannot weigh keyword richness (`keyword_count`), normalized lexical overlap (`query_doc_jaccard`), lexical richness (`unique_word_ratio`), or query-length interactions jointly.
3. **Hard-negative sensitivity:** Documents from adjacent categories (e.g., *Haystack* vs *Information retrieval*) can receive elevated BM25 scores from one or two shared high-IDF terms even when another document matches more query concepts cleanly.

---

## 2. Planned Two-Stage Retrieval & Reranking Architecture

```mermaid
flowchart LR
    Q["User Query"] --> R1["Stage 1: InMemoryBM25Retriever<br/>(top_k_candidates = 15..20)"]
    S["InMemoryDocumentStore<br/>(180 cleaned docs)"] --> R1
    R1 --> F["Stage 2: Query-Document<br/>Feature Extraction (9 features)"]
    F --> M["Stage 3: models/best_model.pkl<br/>(Logistic Regression Pipeline)"]
    M --> RR["Stage 4: Sort by<br/>relevance_probability DESC"]
    RR --> UI["Streamlit Search UI<br/>(BM25 + ML Score Comparison)"]
```

### Step-by-Step Flow

1. **Candidate retrieval:** Keep `InMemoryBM25Retriever` as Stage 1 to retrieve a compact candidate pool (e.g., `top_k_candidates = 15` or `20`) so latency stays well under tens of milliseconds on CPU.
2. **Feature generation:** Reuse `src/features.py` (`compute_document_features` + `tokenize_simple`) to build the exact `9` numerical input features (`MODEL_FEATURES` from `src/modeling.py`) for every `(query, candidate_doc)` pair using the **same** `InMemoryDocumentStore` BM25 score.
3. **Relevance estimation:** Load the complete fitted pipeline `models/best_model.pkl` (currently **Logistic Regression** wrapped with `SimpleImputer(strategy="median")` + `StandardScaler`) and compute `predict_proba(X_candidates)[:, 1]` as `relevance_probability`.
4. **Reranking:** Sort candidates descending by `relevance_probability`, using `bm25_score` as a deterministic tie-breaker, and return the top `k` requested by the user.
5. **Streamlit display:** Show both the raw **BM25 Score** and **ML Relevance Score (probability)** side by side inside result cards and the summary table, with an optional toggle ("BM25 baseline" vs "ML-reranked") so reviewers can compare rank changes interactively.

---

## 3. Baseline vs. Enhanced Retrieval Evaluation Plan

To compare BM25-only vs. BM25 + ML reranking honestly without data leakage:

- **Evaluation split:** Use **only** the `9` held-out test queries saved in `data/query_splits.csv` (`Q_009`, `Q_013`, `Q_014`, `Q_017`, `Q_022`, `Q_027`, `Q_031`, `Q_032`, `Q_036`) when evaluating the trained classifier—never report ranking gains computed on the `27` training queries as unbiased evaluation.
- **Planned ranking metrics (computed at `K = 3`, `5`, and `10`):**
  - **Precision@K:** Fraction of top-K retrieved documents labeled relevant (`1`).
  - **Recall@K:** Fraction of each query's known relevant documents (`4` per query) recovered inside top-K.
  - **MRR (Mean Reciprocal Rank):** Average of `1 / rank_of_first_relevant_doc` across held-out queries.
  - **nDCG@K (Normalized Discounted Cumulative Gain):** Position-weighted ranking quality normalized against the ideal ordering.
- **Known Coverage Limitation:** `data/relevance_pairs.csv` labels `10` candidate documents per query out of `180` corpus documents (`170` unlabeled documents per query). During full-corpus ranking evaluation:
  - Report **judged-pool metrics** (reranking the 10 labeled candidates per query) separately from **full-corpus metrics** (treating unlabeled hits explicitly as *unjudged*, not falsely asserting they are definitely irrelevant).

---

## 4. Expected Implementation Files (Next Phase)

- `src/reranker.py` — custom Haystack `@component` (e.g., `MLRelevanceReranker`) wrapping `models/best_model.pkl` and feature generation cleanly.
- `src/evaluate_ranking.py` — offline evaluation script computing Precision@K, Recall@K, MRR, and nDCG@K on held-out queries (`data/query_splits.csv`) for both BM25 and ML-reranked pipelines, saving outputs to `outputs/metrics/`.
- `app.py` — minimal UI update adding the baseline vs. ML-reranked toggle and side-by-side BM25 / ML probability columns.
- `tests/test_reranking.py` — unit and integration tests verifying pipeline wiring, deterministic tie-breaking, and held-out metric computation.

---

## 5. Limitations of Synthetic Data & Current Model

- **Curated lexical bias:** Because synthetic queries share key technical terms with their target category documents, both BM25 and lexical-overlap ML models score strongly here; real user queries with typos, acronyms, or semantic paraphrases will require dense/hybrid retrieval and human relevance labels.
- **Small query set (`36` total, `9` held-out):** Ranking metrics on `9` held-out queries have wide variance; larger real-world query logs will be needed before drawing strong statistical conclusions.
- **No semantic embeddings yet:** Adding a compact local bi-encoder or cross-encoder (compatible with an RTX 4050 6 GB laptop GPU) is a natural future extension after validating the tabular ML reranker.
- **Scored full-dataset audit:** Complete predictions for all `360` pairs are saved in `data/scored_records.csv` with explicit `evaluation_scope` tags (`in_sample_train` vs `held_out_test`) to prevent mixing training scores with held-out evidence.
