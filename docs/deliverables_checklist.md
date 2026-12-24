# Deliverables Checklist — CYNARIS AI/ML Internship (Weeks 1–4)

Legend: `[x]` Complete & verified | `[ ]` Pending manual user action

---

## Week 1 — Foundation, Setup & Initial Application
- [x] Isolated Python `3.10.11` virtual environment (`venv\`) verified (`pip check` clean)
- [x] Independent Git repository initialized on `main` (no unrelated remote)
- [x] Project folder structure (`data/`, `docs/`, `models/`, `notebooks/`, `outputs/figures/`, `preprocessing/`, `src/`, `tests/`)
- [x] `README.md`, `requirements.txt`, `.gitignore`, empty `.env.example`, `src/__init__.py`
- [x] Haystack `3.3.0` BM25 smoke test (`tests/smoke_test_haystack.py`)
- [x] Working Streamlit search application (`app.py`)
- [x] Draft Week 1 report (`docs/week1_report.md`)
- [x] `docs/week1_output.png` present on disk (captured by user)
- [ ] **Manual:** Capture updated search/QA/performance/Swagger screenshots (see `docs/final_submission_checklist.md`)
- [x] Official upstream `deepset-ai/haystack` reference clone verified separately at `C:\Users\mr027\OneDrive\Documents\CYNARIS\Haystack_Official_Reference` (commit `604d296`, read-only reference; project executes `haystack-ai==3.3.0` PyPI package — upstream repo examples not executed)

## Week 2 — Dataset, EDA, Feature Engineering & Preprocessing
- [x] Official raw dataset (`data/sample_dataset.csv` — 180 unique docs, 12 categories)
- [x] Curated relevance pairs (`data/relevance_pairs.csv` — 360 pairs, 36 queries)
- [x] Missing-value audit & cleaned dataset (`data/cleaned_dataset.csv` — 0 nulls)
- [x] Executed EDA notebook (`notebooks/week2_day1_eda.ipynb`) + 4 EDA figures
- [x] Executed feature engineering notebook (`notebooks/feature_engineering.ipynb`) + figure
- [x] Executed scaling notebook (`notebooks/scaling.ipynb`) + `data/scaled_dataset.csv` + figure
- [x] End-to-end preprocessing pipeline (`preprocessing/pipeline.py`) + `data/processed_dataset.csv`
- [x] Modular ingestion & features (`src/ingestion.py`, `src/features.py`)
- [x] Phase 3 test suite (`tests/test_phase3.py` — 15/15 passing)
- [x] Draft Week 2 report (`docs/week2_report.md`)

## Week 3 — ML Modeling, Comparison & Enhancement Plan
- [x] ML training dataset & reusable query-grouped splits (`data/ml_training_dataset.csv`, `data/query_splits.csv`, `models/split_metadata.json`)
- [x] Day 1: Linear Regression baseline + `models/linear_predictions.csv` + figure
- [x] Day 2: Balanced Logistic Regression + `models/logistic_regression.pkl` + `data/scored_records.csv`
- [x] Day 3: Decision Tree (`max_depth=4`) + `models/decision_tree.pkl` + `models/decision_tree_rules.txt` + `models/feature_importances.png`
- [x] Day 4: Random Forest CV search + `models/random_forest.pkl` + `models/best_model.pkl` + `models/results.csv` + `models/model_card.md`
- [x] Day 5: Enhancement plan (`docs/enhancement_plan.md`)
- [x] Modular training scripts (`src/modeling.py`, `src/train_models.py`) + executed `notebooks/week3_model_training.ipynb`
- [x] Phase 4 test suite (`tests/test_phase4.py` — 8/8 passing)
- [x] Draft Week 3 report (`docs/week3_report.md`)

## Week 4 — Evaluation, Tuning, Integration, Packaging & Deployment
- [x] Day 1: 5-fold `StratifiedGroupKFold` CV (`models/cross_validation_results.csv`) + query-grouped learning curve (`models/learning_curve_results.csv`, `models/learning_curve.png`, `outputs/figures/week4_learning_curve.png`)
- [x] Day 2: `RandomizedSearchCV` (`n_iter=20`) tuning (`models/hyperparameter_search_results.csv`, `models/tuning_summary.json`, `models/tuned_model.pkl`, `models/baseline_vs_tuned.csv` + 3 comparison figures)
- [x] Day 3: Metrics & performance report (`docs/model_performance.md`), executed `notebooks/week4_model_evaluation.ipynb`, Phase 5 tests (`tests/test_phase5.py` — 8/8 passing)
- [x] Day 4: ML reranking (`src/reranking.py`), honest ranking evaluation (`src/evaluate_ranking.py`, `models/ranking_results.csv`, `models/ranking_per_query.csv`, `models/ranking_evaluation.json`, `outputs/figures/ranking_comparison.png`, `docs/ranking_evaluation.md`), extractive QA (`src/question_answering.py`), upgraded 5-tab Streamlit UI (`app.py`)
- [x] Day 5: Production package (`src/package_model.py`, `models/production_pipeline.pkl`, `models/production_metadata.json`, `tests/test_production_pipeline.py`), FastAPI deployment (`api.py`), Phase 6 test suite (`tests/test_phase6.py`), `docs/api_documentation.md`, `docs/user_guide.md`, `docs/final_project_report.md`, updated `docs/week4_report.md`, updated `README.md`

## Final Submission / Publishing (Manual Actions — Not Performed)
- [ ] **Manual:** Capture updated screenshots for search/QA/performance/Swagger (note: `docs/week1_output.png` already exists)
- [x] Official upstream `deepset-ai/haystack` reference clone verified separately (commit `604d296`; distinct from running upstream examples)
- [ ] **Manual:** Review changes, stage, and commit to Git (`main`)
- [ ] **Manual:** Create/link remote repository and push to GitHub
- [ ] **Manual:** Submit weekly reports and final project on the CYNARIS internship portal
