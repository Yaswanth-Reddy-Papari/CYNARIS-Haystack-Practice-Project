# Viva Preparation Guide — Haystack Search & Question Answering

28 concise, project-grounded questions and answers strictly based on the verified implementation.

---

### 1. What is the problem statement of your project?
Keyword search engines like BM25 return fast results with unbounded lexical scores, but lack a modular pipeline for supervised relevance scoring, ranking evaluation, and grounded question answering. This project implements a local, CPU-only **document search, ML relevance scoring, and extractive QA** system with both a Streamlit UI and FastAPI REST API.

### 2. Why did you select Haystack AI?
Haystack (`haystack-ai==3.3.0`) provides clean, composable abstractions (`Document`, `Pipeline`, `InMemoryDocumentStore`, `InMemoryBM25Retriever`) that run locally with zero paid API keys and allow swapping or extending retrieval components cleanly without rewriting application code.

### 3. Did you clone the upstream `deepset-ai/haystack` repository?
Yes — it is cloned separately as a read-only reference at `C:\Users\mr027\OneDrive\Documents\CYNARIS\Haystack_Official_Reference` (verified commit `604d296`, `origin` `https://github.com/deepset-ai/haystack.git`). However, upstream repository examples were **not** executed; the working project runs the official `haystack-ai==3.3.0` PyPI package installed in `venv\`.

### 4. How does the BM25 algorithm work?
Okapi BM25 scores documents against a query using three signals: **term frequency (TF)** with diminishing returns (parameter `k1`), **inverse document frequency (IDF)** to boost rare distinctive terms, and **document length normalization** (parameter `b`) so long documents do not automatically dominate short focused passages.

### 5. What is your dataset provenance? Is it real-world data?
It is an originally authored **synthetic educational knowledge base** (`CYNARIS Synthetic Educational KB v1.0`) containing `180` unique documents across `12` balanced technical categories (`15` each), generated reproducibly by `src/build_datasets.py`, plus `360` curated query-document pairs (`36` queries × `10` candidates). No external URLs or citations were fabricated.

### 6. How did you handle missing values and duplicates?
`src/ingestion.py` drops rows missing essential `document_id` or `content`, fills optional `source` blanks (`4` rows) with `"Unknown"`, fills optional `keywords` blanks (`5` rows) with `"Not specified"` (keeping `keyword_count=0` without inventing keywords), applies NFKC Unicode/whitespace normalization, and deduplicates by `document_id` and normalized `content`. `data/cleaned_dataset.csv` loads with `0` nulls in pandas.

### 7. What preprocessing pipeline did you build?
`preprocessing/pipeline.py` exposes `preprocess_pipeline(csv_path)` (load → validate → clean → engineer document features) and `build_ml_preprocessor(...)` (unfitted scikit-learn `ColumnTransformer` combining median imputation, scaling, and `OneHotEncoder(handle_unknown="ignore")` for leak-free train-only fitting).

### 8. Why did you keep `data/scaled_dataset.csv` separate from model evaluation?
`data/scaled_dataset.csv` demonstrates `StandardScaler` and `MinMaxScaler` globally for exploratory visualization. Fitting a scaler on combined train+test data leaks validation statistics, so all ML evaluation uses scalers **inside sklearn `Pipeline` objects fitted strictly on training folds**.

### 9. Which 9 input features are fed into your ML relevance models?
`bm25_score`, `query_doc_token_overlap`, `query_doc_jaccard`, `query_length`, `word_count`, `char_count`, `avg_word_length`, `unique_word_ratio`, and `keyword_count`. Identifiers, raw text, `category`, `source`, `label_rationale`, `split`, and `relevance_label` are explicitly excluded to prevent leakage.

### 10. Why did you use `query_id` grouping for train/test splitting?
If pairs sharing the same query appeared in both train and test sets, the model would memorize query-specific traits and yield artificially inflated metrics. `GroupShuffleSplit(test_size=0.25, random_state=42)` puts `27` queries (`270` pairs) in train and `9` completely unseen queries (`90` pairs) in held-out test (`0` overlap).

### 11. Why did you include Linear Regression if this is a classification task?
It was adapted as the Week 3 Day 1 educational continuous baseline predicting numeric `relevance_label` (`0`/`1`), because this project has no temporal forecasting target. It achieved held-out `MAE=0.3139`, `MSE=0.1398`, `RMSE=0.3738`, `R²=0.4177` and is **not** treated as a calibrated probability classifier.

### 12. How does Logistic Regression work here and why did it win Phase 4?
Logistic Regression applies a sigmoid to a weighted linear sum of standardized features to output scores in `[0, 1]`. With `class_weight="balanced"`, it achieved the highest Phase 4 train-only CV F1 (`0.7261 ± 0.0893`) and CV ROC-AUC (`0.8516 ± 0.0829`) while remaining the simplest, most interpretable model.

### 13. What did your Decision Tree (`max_depth=4`) reveal?
Exported rules in `models/decision_tree_rules.txt` showed that `query_doc_jaccard > 0.0320` AND `bm25_score > 6.3880` consistently predicts relevant (`1`), while `bm25_score <= 0.1056` on normal-length documents predicts irrelevant (`0`). It also revealed a tiny overfitting leaf, explaining its lower CV ROC-AUC (`0.7386`).

### 14. How was Random Forest tuned in Phase 4, and did it beat Logistic Regression?
We evaluated `n_estimators` ∈ `{50, 100, 200}` using train-only 5-fold `StratifiedGroupKFold`. `n_estimators=200` scored best among RF candidates (`CV F1=0.7180 ± 0.0634`, `CV ROC-AUC=0.8364 ± 0.0587`), which was still **slightly below** Logistic Regression (`0.7261`, `0.8516`), so we did not falsely claim RF outperformed LR.

### 15. How did you verify zero data leakage in cross-validation?
Every fold uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `query_id`, explicitly asserts `train_queries.isdisjoint(val_queries)`, and clones the full sklearn `Pipeline` so imputation and scaling are fit strictly on fold-training data.

### 16. What did your query-grouped learning curve tell you?
As training queries increased from `6` to `21`, training F1 moved from `0.8125` to `0.7401` while validation F1 climbed monotonically from `0.6707` to `0.7246`, collapsing the generalization gap from `0.1418` to `0.0156`. Persistent fold variance (`±0.0822`) suggests more diverse real-world labeled queries would help most.

### 17. How did you perform hyperparameter tuning in Week 4?
`RandomizedSearchCV(n_iter=20, scoring=['f1','roc_auc',...], refit='f1', random_state=42)` over compatible `(solver, penalty)` dicts for scikit-learn `1.7.2` (`lbfgs`/`l2`, `liblinear`/`l1`&`l2`, `saga`/`l1`&`l2`), `C` from `0.005` to `25.0`, and `class_weight` options — strictly on the `27` training queries (`2.826s`).

### 18. What were the best hyperparameters and what surprised you?
`C=0.05`, `penalty='l1'`, `solver='saga'`, `class_weight={0: 1.0, 1: 2.0}`. Strong L1 regularization zeroed out **7 of 9 features**, keeping only `bm25_score` (`+0.6252`) and `query_doc_jaccard` (`+0.7222`).

### 19. Why did tuned Logistic Regression drop in Test Accuracy/F1 while improving Test ROC-AUC?
Heavier positive weighting (`{0:1.0, 1:2.0}`) raised the intercept (`+0.043 → +0.2268`), lowering the effective `0.50` classification threshold so Recall climbed (`0.8056 → 0.8611`) and False Positives increased (`11 → 19`), depressing Precision/Accuracy at cutoff `0.50` — even though **threshold-independent ranking separation (ROC-AUC)** improved on both CV (`0.8516 → 0.8718`) and held-out test (`0.8642 → 0.8807`).

### 20. Which classification metrics matter most for this project and why?
**F1-score** (balances false alarms vs. missed docs under 40/60 imbalance), **Recall** (missed relevant docs break downstream QA), and **ROC-AUC** (threshold-independent ranking separation). **Precision** and **Accuracy** are supporting metrics.

### 21. Why don't classification metrics prove document ranking improved?
Binary metrics treat each `(query, doc)` pair independently and ignore **intra-query rank order**. Search quality depends on putting relevant items in ranks 1–3, which requires ranking metrics: **`Precision@K`**, **`Recall@K`**, **`MRR`**, and **`nDCG@K`**.

### 22. What were your actual ranking evaluation results, and why did BM25 win?
On the 9 held-out queries:
- Judged pool (10 docs/query): `bm25_only` `nDCG@5=0.8691` vs. `bm25_tuned_ml` `0.8642` vs. `bm25_baseline_ml` `0.8474` (`P@1=1.0000`, `MRR=1.0000` for all three).
- Full corpus top-20 pool (`recall@20=86.1%`, unjudged=0 lower bound): `bm25_only` `P@1=1.0000`, `MRR=1.0000`, `nDCG@5=0.7746` vs. `bm25_tuned_ml` `nDCG@5=0.7081` vs. `bm25_baseline_ml` `0.6970`.
Pure BM25 won because on this small synthetic lexical corpus, queries reuse exact document terms and BM25 already puts a relevant doc at Rank 1 for 9/9 queries; adding length-sensitive Jaccard slightly elevated shorter adjacent/unjudged docs on one query.

### 23. Why is `bm25_only` the default search mode while `models/production_pipeline.pkl` is still packaged?
Because engineering decisions follow evidence: `bm25_only` achieved the strongest evaluated ranking, so it is the honest default search mode. `models/production_pipeline.pkl` (tuned L1 Logistic Regression) powers `POST /predict` and optional `bm25_tuned_ml` reranking for comparison.

### 24. How does your extractive question-answering module work (and avoid hallucination)?
`src/question_answering.py` splits retrieved passages into sentences, applies lightweight singular/plural/suffix normalization (`documents→document`, `ranking→rank`), computes in-pool IDF and technical-term weights (`bm25`, `ndcg@k`), combines sentence overlap (`0.55`), title overlap (`0.30`), and retrieval prior (`0.15`), and returns **`answered=False`** when evidence falls below thresholds (never calling an LLM or fabricating text/sources).

### 25. What bug did you catch and fix in QA during Phase 7?
`"How does BM25 rank documents?"` originally returned `DOC_095` (*NDCG@k*) instead of `DOC_091` (*How the BM25 Probabilistic Ranking Algorithm Works*) because exact unstemmed tokens missed `"rank"`/`"ranking"` and `"documents"`/`"document"` and didn't weight technical terms like `bm25`. Adding general normalization, IDF + technical-term weighting, and title relevance fixed it cleanly without hardcoding any Q&A or document IDs.

### 26. Why are Streamlit (`app.py`) and FastAPI (`api.py`) separate entry points?
Streamlit runs a browser UI widget runtime, while FastAPI exposes a lightweight, typed ASGI REST API (`/`, `/health`, `/model-info`, `/predict`, `/search`, `/answer`, Swagger `/docs`). Separating them keeps API testing, deployment, and client integrations decoupled while sharing identical `src/` and `preprocessing/` modules.

### 27. How did you verify production pipeline packaging?
`src/package_model.py` serialized the already-fitted `models/tuned_model.pkl` via `joblib.dump` (no retraining on holdout, no double scaling) into `models/production_pipeline.pkl` and verified **exact prediction parity (`max_abs_prob_diff = 0.0`)** across all `90` held-out test rows.

### 28. What are the main limitations and future improvements?
Limitations: synthetic corpus with lexical shortcuts, small independent query set (`36` total, `9` held-out repeatedly evaluated across Phases 4–6), incomplete full-corpus labels (`10/180` docs/query), uncalibrated `predict_proba` scores, and extractive-only QA. Future improvements: real human-labeled query logs, hybrid dense+BM25 retrieval (compact local bi-encoder/cross-encoder on RTX 4050 6 GB), persistent vector store, probability calibration, and containerization.
