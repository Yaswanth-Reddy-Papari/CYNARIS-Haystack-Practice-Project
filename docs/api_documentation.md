# FastAPI Documentation — Haystack Search & Relevance Scoring API

**Entry point:** `api.py` (separate from Streamlit `app.py` so the REST API can be served and tested independently without loading Streamlit's widget runtime).

**Local Launch Command (not publicly exposed):**

```powershell
venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs`

---

## Endpoints

### `GET /`
Returns basic API metadata, version, `default_search_mode` (`"bm25_only"`), `production_ml_model`, docs URL, and available routes.

### `GET /health`
Returns service readiness without exposing local paths or secrets:
- `status` (`"ok"`)
- `model_available` (`bool`)
- `baseline_model_available` (`bool`)
- `tuned_model_available` (`bool`)
- `model_version` (`"1.0.0"`)
- `indexed_documents` (`180`)

### `GET /model-info`
Returns packaged model name, version, 9-feature contract (`feature_names`), active non-zero L1 features (`bm25_score`, `query_doc_jaccard`), best hyperparameters, dataset provenance, actual classification metrics, ranking snapshot, and limitations.

### `POST /predict`
Accepts the exact 9 validated numeric features and returns:
- `predicted_label` (`0` or `1`)
- `relevance_score` (`float` in `[0, 1]` — estimated relevance score, **not** calibrated confidence!)
- `model_version` (`"1.0.0"`)
- `score_note`

### `POST /search`
Request JSON:
```json
{
  "query": "BM25 keyword retrieval in Haystack pipeline",
  "top_k": 5,
  "mode": "bm25_only",
  "category": null
}
```
Supported `mode` values: `"bm25_only"` (**default** — strongest evaluated ranking), `"bm25_baseline_ml"`, `"bm25_tuned_ml"`.  
Returns `query`, `mode`, `top_k`, `result_count`, `execution_time_ms`, `score_note`, and ranked `results` with `rank`, `document_id`, `title`, `content`, `category`, `source`, `keywords`, `bm25_score`, `ml_relevance_score`, and `retrieval_mode`.

### `POST /answer`
Request JSON:
```json
{
  "question": "How does BM25 rank documents?",
  "mode": "bm25_only",
  "top_k_docs": 8
}
```
Returns an **extractive** sentence-level answer grounded in retrieved passages (`answered`, `answer`, `supporting_text`, `source_document_id`, `source_title`, `source_category`, `bm25_score`, `ml_relevance_score`, `sentence_match_score`, `qa_method`), or `answered: false` with a clear insufficient-evidence message (no fabricated answers or sources).

---

## Error Handling
- Blank queries/questions, `top_k` outside `[1, 50]`, invalid retrieval mode, missing feature fields, or out-of-range `query_doc_jaccard`/`unique_word_ratio` return HTTP **`422 Unprocessable Entity`**.
- Unavailable models return HTTP **`503 Service Unavailable`** with no filesystem path leakage.
- Unexpected inference errors return HTTP **`500`** without exposing internal stack traces.
