export type RetrievalMode = "bm25_only" | "bm25_baseline_ml" | "bm25_tuned_ml";

export interface HealthResponse {
  status: string;
  model_available: boolean;
  baseline_model_available: boolean;
  tuned_model_available: boolean;
  model_version: string;
  indexed_documents: number;
}

export interface SearchResultItem {
  rank: number;
  document_id: string;
  title: string;
  content: string;
  category: string;
  source: string;
  keywords: string;
  bm25_score: number;
  ml_relevance_score: number | null;
  retrieval_mode: string;
}

export interface SearchResponse {
  query: string;
  mode: RetrievalMode;
  top_k: number;
  result_count: number;
  execution_time_ms: number;
  score_note: string;
  results: SearchResultItem[];
}

export interface AnswerResponse {
  answered: boolean;
  question: string;
  answer: string;
  supporting_text: string | null;
  source_document_id: string | null;
  source_title: string | null;
  source_category: string | null;
  retrieval_mode: RetrievalMode;
  bm25_score: number | null;
  ml_relevance_score: number | null;
  sentence_match_score: number;
  qa_method: string;
  score_note: string;
}

export interface PredictRequest {
  bm25_score: number;
  query_doc_token_overlap: number;
  query_doc_jaccard: number;
  query_length: number;
  word_count: number;
  char_count: number;
  avg_word_length: number;
  unique_word_ratio: number;
  keyword_count: number;
}

export interface PredictResponse {
  predicted_label: number;
  relevance_score: number;
  model_version: string;
  score_note: string;
}

export interface DatasetStats {
  provenance: string;
  is_synthetic: boolean;
  total_documents: number;
  indexed_chunks: number;
  total_categories: number;
  null_values_cleaned: number;
  category_counts: { category: string; count: number }[];
  numeric_summary: Record<
    string,
    { min: number; median: number; mean: number; std: number; max: number }
  >;
  relevance_dataset: {
    total_pairs?: number;
    unique_queries?: number;
    relevant_pairs?: number;
    irrelevant_pairs?: number;
    train_queries?: number;
    test_queries?: number;
  };
}

export interface DocumentRecord {
  document_id: string;
  title: string;
  content: string;
  category: string;
  source: string;
  keywords: string;
  word_count?: number;
  char_count?: number;
  avg_word_length?: number;
  unique_word_ratio?: number;
  keyword_count?: number;
}

export interface DocumentsListResponse {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  categories: string[];
  items: DocumentRecord[];
}

export interface DocumentDetailResponse {
  document: DocumentRecord;
  related: {
    document_id: string;
    title: string;
    category: string;
    shared_keywords: string[];
    score: number;
  }[];
}

export interface KnowledgeGraphNode {
  id: string;
  title: string;
  category: string;
  source: string;
  keywords: string[];
  word_count: number;
  excerpt: string;
  position: [number, number, number];
}

export interface KnowledgeGraphEdge {
  source: string;
  target: string;
  weight: number;
  shared_keywords: string[];
  relationship_type: string;
}

export interface KnowledgeGraphResponse {
  layout_method: string;
  layout_disclaimer: string;
  categories: { name: string; center: [number, number, number]; count: number }[];
  node_count: number;
  edge_count: number;
  nodes: KnowledgeGraphNode[];
  edges: KnowledgeGraphEdge[];
}

export interface AnalyticsResponse {
  results: Record<string, string | number | boolean | null>[];
  baseline_vs_tuned: {
    metric: string;
    baseline: number;
    baseline_std: number | null;
    tuned: number;
    tuned_std: number | null;
    delta_abs: number;
    delta_pp: number;
  }[];
  cross_validation: {
    fold: string;
    n_train_queries: number;
    n_val_queries: number;
    query_overlap: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    roc_auc: number;
  }[];
  learning_curve: {
    n_train_queries: number;
    mean_train_rows: number;
    train_f1_mean: number;
    train_f1_std: number;
    val_f1_mean: number;
    val_f1_std: number;
    generalization_gap: number;
  }[];
  hyperparameter_search: Record<string, string | number | null>[];
  ranking_results: {
    protocol: string;
    mode: string;
    "p@1": number;
    "p@3": number;
    "p@5": number;
    "r@3": number;
    "r@5": number;
    mrr: number;
    "ndcg@3": number;
    "ndcg@5": number;
    judgment_coverage_at_5: number;
    judgment_coverage_at_10: number;
  }[];
  ranking_evaluation: {
    heldout_query_ids: string[];
    n_heldout_queries: number;
    coverage: {
      candidate_pool_size: number;
      total_known_relevant: number;
      known_relevant_in_top20: number;
      candidate_recall_at_20: number;
      bm25_cov_at_5: number;
      bm25_unjudged_at_5: number;
      bm25_cov_at_10: number;
      bm25_unjudged_at_10: number;
    };
    limitations: string[];
  };
  evaluation_details: {
    linear_regression?: {
      train: { mae: number; mse: number; rmse: number; r2: number };
      test: { mae: number; mse: number; rmse: number; r2: number };
    };
    logistic_regression?: { test: { confusion_matrix: number[][] } };
    decision_tree?: { test: { confusion_matrix: number[][] } };
    random_forest?: { best_n_estimators: number; test: { confusion_matrix: number[][] } };
  };
  tuning_summary: {
    best_params: Record<string, unknown>;
    best_cv_f1: number;
    n_candidates_evaluated: number;
    training_duration_seconds: number;
    tuned_holdout?: { confusion_matrix: number[][] };
    recommendation_rationale: string;
    recommended_for_phase6: string;
  };
  production_metadata: {
    model_name: string;
    model_version: string;
    feature_names: string[];
    active_nonzero_features: string[];
    best_hyperparameters: Record<string, unknown>;
    selection_rationale: string;
    package_versions: Record<string, string>;
    limitations: string[];
    parity_check?: { verified_rows: number; max_abs_prob_diff: number };
  };
  feature_importances: {
    decision_tree?: { feature: string; importance: number }[];
    random_forest?: { feature: string; importance: number }[];
  };
  lr_coefficients: {
    feature: string;
    baseline_coef: number;
    tuned_l1_coef: number;
  }[];
  decision_tree_rules: string;
}

export interface DocListItem {
  slug: string;
  title: string;
  group: string;
  description?: string;
  size_bytes: number;
}

export interface DocContentResponse {
  slug: string;
  title: string;
  group: string;
  content: string;
}
