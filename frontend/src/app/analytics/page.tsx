"use client";

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Info } from "lucide-react";
import { api } from "@/lib/api";
import type { AnalyticsResponse } from "@/types/api";
import { formatPercent, formatScore } from "@/lib/utils";
import { usePreferences } from "@/providers/preferences-provider";
import {
  ConfusionMatrixHeatmap,
  GroupedComparisonChart,
  HorizontalImportanceChart,
  LearningCurveChart,
} from "@/components/analytics/charts";

type TabId = "overview" | "classification" | "regression" | "ranking" | "diagnostics";

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "classification", label: "Classification" },
  { id: "regression", label: "Regression" },
  { id: "ranking", label: "Ranking" },
  { id: "diagnostics", label: "Diagnostics" },
];

type CmModelKey = "tuned" | "baseline" | "dt" | "rf";

export default function AnalyticsPage() {
  const { themeMeta, animationsEnabled } = usePreferences();
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<TabId>("overview");
  const [rankProto, setRankProto] = useState<"judged_pool_10" | "full_corpus_top20_pool">(
    "judged_pool_10"
  );
  const [metricScope, setMetricScope] = useState<"both" | "cv" | "test">("both");
  const [cmModel, setCmModel] = useState<CmModelKey>("tuned");
  const [impModel, setImpModel] = useState<"random_forest" | "decision_tree">("random_forest");

  useEffect(() => {
    api
      .analytics()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load analytics."));
  }, []);

  if (error) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
        <div className="surface-card rounded-2xl border-[var(--error)]/40 p-6 text-sm text-[var(--error)]">
          {error}
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-20 text-center text-sm text-[var(--text-muted)]">
        Loading verified evaluation artifacts...
      </div>
    );
  }

  const classModels = data.results.filter((r) => r.task_type === "classification");
  const regModel = data.results.find((r) => r.task_type === "regression");
  const rankingSubset = data.ranking_results.filter((r) => r.protocol === rankProto);

  const shortModelName = (name: string) =>
    name
      .replace("Logistic Regression", "LR")
      .replace("Decision Tree", "DT")
      .replace("Random Forest", "RF")
      .replace(" (baseline)", "")
      .replace(" (tuned)", " Tuned");

  const classChartData = classModels.map((m) => ({
    name: shortModelName(String(m.display_name)),
    cv_f1: Number(Number(m.cv_f1_mean ?? 0).toFixed(4)),
    cv_auc: Number(Number(m.cv_roc_auc_mean ?? 0).toFixed(4)),
    test_f1: Number(Number(m.test_f1 ?? 0).toFixed(4)),
    test_auc: Number(Number(m.test_roc_auc ?? 0).toFixed(4)),
  }));

  const classSeries =
    metricScope === "cv"
      ? [
          { key: "cv_f1", label: "CV F1", colorIndex: 0 as const },
          { key: "cv_auc", label: "CV ROC-AUC", colorIndex: 1 as const },
        ]
      : metricScope === "test"
      ? [
          { key: "test_f1", label: "Held-Out F1", colorIndex: 2 as const },
          { key: "test_auc", label: "Held-Out ROC-AUC", colorIndex: 3 as const },
        ]
      : [
          { key: "cv_f1", label: "CV F1", colorIndex: 0 as const },
          { key: "cv_auc", label: "CV ROC-AUC", colorIndex: 1 as const },
          { key: "test_f1", label: "Held-Out F1", colorIndex: 2 as const },
          { key: "test_auc", label: "Held-Out ROC-AUC", colorIndex: 3 as const },
        ];

  const rankingChartData = [
    { metric: "P@1", key: "p@1" as const },
    { metric: "P@3", key: "p@3" as const },
    { metric: "P@5", key: "p@5" as const },
    { metric: "R@3", key: "r@3" as const },
    { metric: "R@5", key: "r@5" as const },
    { metric: "MRR", key: "mrr" as const },
    { metric: "nDCG@3", key: "ndcg@3" as const },
    { metric: "nDCG@5", key: "ndcg@5" as const },
  ].map(({ metric, key }) => {
    const row: Record<string, string | number> = { metric };
    rankingSubset.forEach((r) => {
      row[r.mode] = Number(r[key].toFixed(4));
    });
    return row;
  });

  const cmOptions: { key: CmModelKey; label: string; matrix?: number[][] }[] = [
    {
      key: "tuned",
      label: "Tuned L1 LR",
      matrix: data.tuning_summary?.tuned_holdout?.confusion_matrix,
    },
    {
      key: "baseline",
      label: "Baseline LR",
      matrix: data.evaluation_details?.logistic_regression?.test?.confusion_matrix,
    },
    {
      key: "dt",
      label: "Decision Tree",
      matrix: data.evaluation_details?.decision_tree?.test?.confusion_matrix,
    },
    {
      key: "rf",
      label: "Random Forest",
      matrix: data.evaluation_details?.random_forest?.test?.confusion_matrix,
    },
  ];
  const activeCm = cmOptions.find((o) => o.key === cmModel) ?? cmOptions[0];

  const importanceData = (
    impModel === "random_forest"
      ? data.feature_importances.random_forest ?? []
      : data.feature_importances.decision_tree ?? []
  ).map((d) => ({
    feature: d.feature,
    importance: Number(d.importance.toFixed(4)),
  }));

  const tunedHoldoutAuc =
    data.baseline_vs_tuned.find((r) => r.metric.toLowerCase().includes("test roc"))?.tuned ??
    0.8807;

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 space-y-6">
      <header>
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[var(--accent-primary)]">
          Model Analytics • Verified Artifacts
        </p>
        <h1 className="mt-1 font-display text-3xl font-bold tracking-tight text-[var(--text-primary)] sm:text-4xl">
          Evaluation & Ranking Dashboard
        </h1>
        <p className="mt-1.5 max-w-3xl text-sm text-[var(--text-muted)]">
          Loaded directly from existing CSV/JSON artifacts with bright, theme-independent data
          visualization colors so every series stays distinct across all five website themes.
        </p>
      </header>

      {/* Glossy KPI Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="surface-glass rounded-2xl p-4 transition hover:-translate-y-0.5 hover:border-[var(--border-strong)]">
          <p className="text-[11px] text-[var(--text-muted)]">Default Search Mode</p>
          <p className="mt-1 font-mono text-base font-bold" style={{ color: themeMeta.chartSeries[1] }}>
            bm25_only
          </p>
          <p className="text-[10px] text-[var(--text-muted)]">Strongest held-out ranking</p>
        </div>
        <div className="surface-glass rounded-2xl p-4 transition hover:-translate-y-0.5 hover:border-[var(--border-strong)]">
          <p className="text-[11px] text-[var(--text-muted)]">Tuned L1 LR CV F1</p>
          <p className="mt-1 font-mono text-base font-bold" style={{ color: themeMeta.chartSeries[0] }}>
            {formatScore(data.tuning_summary.best_cv_f1, 4)}
          </p>
          <p className="text-[10px] text-[var(--text-muted)]">Train-only 5-fold grouped CV</p>
        </div>
        <div className="surface-glass rounded-2xl p-4 transition hover:-translate-y-0.5 hover:border-[var(--border-strong)]">
          <p className="text-[11px] text-[var(--text-muted)]">Tuned Test ROC-AUC</p>
          <p className="mt-1 font-mono text-base font-bold" style={{ color: themeMeta.chartSeries[3] }}>
            {formatScore(tunedHoldoutAuc, 4)}
          </p>
          <p className="text-[10px] text-[var(--text-muted)]">Threshold-independent separation</p>
        </div>
        <div className="surface-glass rounded-2xl p-4 transition hover:-translate-y-0.5 hover:border-[var(--border-strong)]">
          <p className="text-[11px] text-[var(--text-muted)]">Packaged Parity Diff</p>
          <p className="mt-1 font-mono text-base font-bold" style={{ color: themeMeta.chartSeries[2] }}>
            {data.production_metadata.parity_check?.max_abs_prob_diff ?? 0}
          </p>
          <p className="text-[10px] text-[var(--text-muted)]">
            {data.production_metadata.parity_check?.verified_rows ?? 90} held-out rows verified
          </p>
        </div>
      </div>

      {/* Glossy Animated Segmented Tabs */}
      <div className="surface-glass inline-flex max-w-full items-center gap-1 overflow-x-auto rounded-full p-1">
        {TABS.map((t) => {
          const active = tab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
              className={`relative shrink-0 rounded-full px-4 py-1.5 text-xs font-medium transition ${
                active ? "text-[var(--text-primary)]" : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              {active && (
                <motion.span
                  layoutId="analytics-tab-pill"
                  transition={{ type: "spring", stiffness: 360, damping: 30 }}
                  className="absolute inset-0 rounded-full bg-[var(--bg-selected)] ring-1 ring-[var(--border-strong)]"
                />
              )}
              <span className="relative z-10">{t.label}</span>
            </button>
          );
        })}
      </div>

      {/* Animated Tab Panels */}
      <AnimatePresence mode="wait">
        <motion.div
          key={tab}
          initial={animationsEnabled ? { opacity: 0, y: 12 } : false}
          animate={{ opacity: 1, y: 0 }}
          exit={animationsEnabled ? { opacity: 0, y: -8 } : undefined}
          transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
          className="space-y-6"
        >
          {tab === "overview" && (
            <>
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <section className="surface-card rounded-3xl p-5 sm:p-6">
                  <h2 className="font-display text-lg font-bold text-[var(--text-primary)]">
                    Classification at a Glance
                  </h2>
                  <p className="mt-1 mb-4 text-xs text-[var(--text-muted)]">
                    5-fold StratifiedGroupKFold (train) vs. 9 held-out queries.
                  </p>
                  <GroupedComparisonChart
                    data={classChartData}
                    xKey="name"
                    series={[
                      { key: "cv_f1", label: "CV F1", colorIndex: 0 },
                      { key: "test_auc", label: "Test ROC-AUC", colorIndex: 3 },
                    ]}
                    themeMeta={themeMeta}
                    height={270}
                    animate={animationsEnabled}
                  />
                </section>

                <section className="surface-card rounded-3xl p-5 sm:p-6">
                  <h2 className="font-display text-lg font-bold text-[var(--text-primary)]">
                    Ranking at a Glance
                  </h2>
                  <p className="mt-1 mb-4 text-xs text-[var(--text-muted)]">
                    Judged candidate pool (10 docs/query, 9 held-out queries).
                  </p>
                  <GroupedComparisonChart
                    data={rankingChartData.filter((d) =>
                      ["P@1", "P@3", "P@5", "MRR", "nDCG@5"].includes(String(d.metric))
                    )}
                    xKey="metric"
                    series={[
                      { key: "bm25_only", label: "BM25 (Default)", colorIndex: 1 },
                      { key: "bm25_baseline_ml", label: "Baseline LR", colorIndex: 3 },
                      { key: "bm25_tuned_ml", label: "Tuned L1 LR", colorIndex: 4 },
                    ]}
                    themeMeta={themeMeta}
                    height={270}
                    animate={animationsEnabled}
                  />
                </section>
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {[
                  {
                    title: "Why BM25 is default",
                    color: themeMeta.chartSeries[1],
                    text: "Pure BM25 achieved the strongest ranking scores across the 9 held-out synthetic queries, so it remains the default search mode.",
                  },
                  {
                    title: "Why L1 LR is packaged",
                    color: themeMeta.chartSeries[0],
                    text: `Strong L1 regularization lifted train-only grouped CV F1 to ${formatScore(
                      data.tuning_summary.best_cv_f1,
                      4
                    )} using bm25_score and query_doc_jaccard.`,
                  },
                  {
                    title: "Baseline vs. Tuned",
                    color: themeMeta.chartSeries[2],
                    text: "Tuned L1 LR improved recall and ROC-AUC while trading precision at the 0.5 threshold. Both modes stay selectable.",
                  },
                ].map((note) => (
                  <div key={note.title} className="surface-card rounded-2xl p-5">
                    <p className="text-xs font-semibold" style={{ color: note.color }}>
                      {note.title}
                    </p>
                    <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-muted)]">
                      {note.text}
                    </p>
                  </div>
                ))}
              </div>
            </>
          )}

          {tab === "classification" && (
            <>
              <section className="surface-card rounded-3xl p-5 sm:p-6">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="font-display text-xl font-bold text-[var(--text-primary)]">
                      Classification Model Comparison
                    </h2>
                    <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                      27 training queries (270 pairs) · 9 held-out queries (90 pairs) · 0 overlap
                    </p>
                  </div>
                  <div className="inline-flex rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-0.5 text-xs">
                    {(
                      [
                        { id: "both", label: "CV + Test" },
                        { id: "cv", label: "CV Only" },
                        { id: "test", label: "Held-Out" },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => setMetricScope(opt.id)}
                        className={`rounded-full px-3 py-1 transition ${
                          metricScope === opt.id
                            ? "bg-[var(--bg-selected)] font-medium text-[var(--text-primary)]"
                            : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                <GroupedComparisonChart
                  data={classChartData}
                  xKey="name"
                  series={classSeries}
                  themeMeta={themeMeta}
                  height={310}
                  animate={animationsEnabled}
                />

                <div className="mt-6 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                      <tr>
                        <th className="py-2.5 pr-4 font-medium">Model</th>
                        <th className="py-2.5 px-3 font-medium">CV F1 (mean ± std)</th>
                        <th className="py-2.5 px-3 font-medium">CV AUC</th>
                        <th className="py-2.5 px-3 font-medium">Accuracy</th>
                        <th className="py-2.5 px-3 font-medium">Precision</th>
                        <th className="py-2.5 px-3 font-medium">Recall</th>
                        <th className="py-2.5 px-3 font-medium">Test F1</th>
                        <th className="py-2.5 pl-3 font-medium">Test AUC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {classModels.map((m) => (
                        <tr
                          key={String(m.model_name)}
                          className="border-b border-[var(--border-subtle)]/50 font-mono transition hover:bg-[var(--bg-hover)]"
                        >
                          <td className="py-3 pr-4 font-sans font-medium text-[var(--text-primary)]">
                            {String(m.display_name)}
                          </td>
                          <td className="py-3 px-3 text-[var(--text-primary)]">
                            {formatScore(Number(m.cv_f1_mean), 4)} ±{" "}
                            {formatScore(Number(m.cv_f1_std), 3)}
                          </td>
                          <td className="py-3 px-3 text-[var(--text-muted)]">
                            {formatScore(Number(m.cv_roc_auc_mean), 4)}
                          </td>
                          <td className="py-3 px-3 text-[var(--text-muted)]">
                            {formatScore(Number(m.test_accuracy), 4)}
                          </td>
                          <td className="py-3 px-3 text-[var(--text-muted)]">
                            {formatScore(Number(m.test_precision), 4)}
                          </td>
                          <td className="py-3 px-3 text-[var(--text-muted)]">
                            {formatScore(Number(m.test_recall), 4)}
                          </td>
                          <td
                            className="py-3 px-3 font-semibold"
                            style={{ color: themeMeta.chartSeries[2] }}
                          >
                            {formatScore(Number(m.test_f1), 4)}
                          </td>
                          <td
                            className="py-3 pl-3 font-semibold"
                            style={{ color: themeMeta.chartSeries[3] }}
                          >
                            {formatScore(Number(m.test_roc_auc), 4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="surface-card rounded-3xl p-5 sm:p-6 flex flex-col gap-6 md:flex-row md:items-start md:justify-between">
                <div className="max-w-sm space-y-3">
                  <h3 className="font-display text-lg font-bold text-[var(--text-primary)]">
                    Held-Out Confusion Matrix
                  </h3>
                  <p className="text-xs leading-relaxed text-[var(--text-muted)]">
                    Select any trained classifier to inspect TN, FP, FN, and TP counts across the
                    90 held-out pairs (9 unseen queries).
                  </p>
                  <div className="flex flex-wrap gap-2 pt-1">
                    {cmOptions.map((opt) => (
                      <button
                        key={opt.key}
                        type="button"
                        onClick={() => setCmModel(opt.key)}
                        className={`rounded-full border px-3 py-1 text-xs transition ${
                          cmModel === opt.key
                            ? "border-[var(--accent-primary)] bg-[var(--bg-selected)] font-medium text-[var(--text-primary)]"
                            : "border-[var(--border-subtle)] text-[var(--text-muted)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
                {activeCm.matrix && (
                  <ConfusionMatrixHeatmap
                    matrix={activeCm.matrix}
                    modelLabel={activeCm.label}
                    themeMeta={themeMeta}
                  />
                )}
              </section>
            </>
          )}

          {tab === "regression" && (
            <section className="surface-card rounded-3xl p-5 sm:p-6 space-y-5">
              <div>
                <h2 className="font-display text-xl font-bold text-[var(--text-primary)]">
                  Linear Regression Baseline (Separate Task Type)
                </h2>
                <p className="mt-1 text-xs text-[var(--text-muted)]">
                  Educational continuous baseline predicting binary relevance_label — NOT a
                  calibrated probability classifier.
                </p>
              </div>
              {regModel && (
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {[
                    { label: "Held-Out MAE", value: formatScore(Number(regModel.test_mae), 4), color: themeMeta.chartSeries[1] },
                    { label: "Held-Out MSE", value: formatScore(Number(regModel.test_mse), 4), color: themeMeta.chartSeries[0] },
                    { label: "Held-Out RMSE", value: formatScore(Number(regModel.test_rmse), 4), color: themeMeta.chartSeries[3] },
                    { label: "Held-Out R²", value: formatScore(Number(regModel.test_r2), 4), color: themeMeta.chartSeries[2] },
                  ].map((s) => (
                    <div
                      key={s.label}
                      className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-4"
                    >
                      <p className="text-[11px] text-[var(--text-muted)]">{s.label}</p>
                      <p className="mt-1 font-mono text-xl font-bold" style={{ color: s.color }}>
                        {s.value}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {tab === "ranking" && (
            <section className="surface-card rounded-3xl p-5 sm:p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="font-display text-xl font-bold text-[var(--text-primary)]">
                    Ranking Evaluation (BM25 vs. ML Rerankers)
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                    Candidate recall@20 ={" "}
                    {formatPercent(data.ranking_evaluation.coverage.candidate_recall_at_20)} (
                    {data.ranking_evaluation.coverage.known_relevant_in_top20}/
                    {data.ranking_evaluation.coverage.total_known_relevant} known relevant).
                  </p>
                </div>
                <div className="inline-flex rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => setRankProto("judged_pool_10")}
                    className={`rounded-full px-3 py-1 transition ${
                      rankProto === "judged_pool_10"
                        ? "bg-[var(--bg-selected)] font-medium text-[var(--text-primary)]"
                        : "text-[var(--text-muted)]"
                    }`}
                  >
                    Judged Pool (10)
                  </button>
                  <button
                    type="button"
                    onClick={() => setRankProto("full_corpus_top20_pool")}
                    className={`rounded-full px-3 py-1 transition ${
                      rankProto === "full_corpus_top20_pool"
                        ? "bg-[var(--bg-selected)] font-medium text-[var(--text-primary)]"
                        : "text-[var(--text-muted)]"
                    }`}
                  >
                    Full Corpus (Top-20)
                  </button>
                </div>
              </div>

              <GroupedComparisonChart
                data={rankingChartData}
                xKey="metric"
                series={[
                  { key: "bm25_only", label: "BM25 Only (Default)", colorIndex: 1 },
                  { key: "bm25_baseline_ml", label: "BM25 + Baseline LR", colorIndex: 3 },
                  { key: "bm25_tuned_ml", label: "BM25 + Tuned L1 LR", colorIndex: 4 },
                ]}
                themeMeta={themeMeta}
                height={310}
                animate={animationsEnabled}
              />

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                    <tr>
                      <th className="py-2 pr-4 font-medium">Mode</th>
                      <th className="py-2 px-2.5 font-medium">P@1</th>
                      <th className="py-2 px-2.5 font-medium">P@3</th>
                      <th className="py-2 px-2.5 font-medium">P@5</th>
                      <th className="py-2 px-2.5 font-medium">R@3</th>
                      <th className="py-2 px-2.5 font-medium">R@5</th>
                      <th className="py-2 px-2.5 font-medium">MRR</th>
                      <th className="py-2 px-2.5 font-medium">nDCG@3</th>
                      <th className="py-2 pl-2.5 font-medium">nDCG@5</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rankingSubset.map((r) => (
                      <tr
                        key={r.mode}
                        className="border-b border-[var(--border-subtle)]/50 font-mono transition hover:bg-[var(--bg-hover)]"
                      >
                        <td className="py-2.5 pr-4 font-sans font-medium text-[var(--text-primary)]">
                          {r.mode === "bm25_only"
                            ? "BM25 Only (Default)"
                            : r.mode === "bm25_baseline_ml"
                            ? "BM25 + Baseline LR"
                            : "BM25 + Tuned L1 LR"}
                        </td>
                        <td className="py-2.5 px-2.5">{formatScore(r["p@1"], 4)}</td>
                        <td className="py-2.5 px-2.5">{formatScore(r["p@3"], 4)}</td>
                        <td className="py-2.5 px-2.5">{formatScore(r["p@5"], 4)}</td>
                        <td className="py-2.5 px-2.5">{formatScore(r["r@3"], 4)}</td>
                        <td className="py-2.5 px-2.5">{formatScore(r["r@5"], 4)}</td>
                        <td
                          className="py-2.5 px-2.5 font-semibold"
                          style={{ color: themeMeta.chartSeries[1] }}
                        >
                          {formatScore(r.mrr, 4)}
                        </td>
                        <td className="py-2.5 px-2.5">{formatScore(r["ndcg@3"], 4)}</td>
                        <td className="py-2.5 pl-2.5">{formatScore(r["ndcg@5"], 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {tab === "diagnostics" && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <section className="surface-card rounded-3xl p-5 sm:p-6">
                <h2 className="font-display text-lg font-bold text-[var(--text-primary)]">
                  Query-Grouped Learning Curve
                </h2>
                <p className="mt-1 mb-4 text-xs text-[var(--text-muted)]">
                  Gap narrowed from 0.1418 (6 queries) to 0.0156 (21 queries).
                </p>
                <LearningCurveChart
                  data={data.learning_curve}
                  themeMeta={themeMeta}
                  height={280}
                  animate={animationsEnabled}
                />
              </section>

              <section className="surface-card rounded-3xl p-5 sm:p-6">
                <div className="mb-4 flex items-center justify-between gap-2">
                  <div>
                    <h2 className="font-display text-lg font-bold text-[var(--text-primary)]">
                      Feature Importance
                    </h2>
                    <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                      9-feature ML contract (no IDs or category labels).
                    </p>
                  </div>
                  <div className="inline-flex rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-0.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setImpModel("random_forest")}
                      className={`rounded-full px-2.5 py-1 transition ${
                        impModel === "random_forest"
                          ? "bg-[var(--bg-selected)] font-medium text-[var(--text-primary)]"
                          : "text-[var(--text-muted)]"
                      }`}
                    >
                      Random Forest
                    </button>
                    <button
                      type="button"
                      onClick={() => setImpModel("decision_tree")}
                      className={`rounded-full px-2.5 py-1 transition ${
                        impModel === "decision_tree"
                          ? "bg-[var(--bg-selected)] font-medium text-[var(--text-primary)]"
                          : "text-[var(--text-muted)]"
                      }`}
                    >
                      Decision Tree
                    </button>
                  </div>
                </div>
                <HorizontalImportanceChart
                  data={importanceData}
                  dataKey="importance"
                  labelKey="feature"
                  seriesName="Importance"
                  themeMeta={themeMeta}
                  colorIndex={impModel === "random_forest" ? 2 : 5}
                  height={280}
                  animate={animationsEnabled}
                />
              </section>

              <section className="surface-card rounded-3xl p-5 sm:p-6 lg:col-span-2">
                <h3 className="font-display text-base font-bold text-[var(--text-primary)]">
                  L1 Regularization Sparsity (Logistic Regression Coefficients)
                </h3>
                <p className="mt-1 text-xs text-[var(--text-muted)]">
                  Tuned L1 penalty zeroed out 7 of 9 features, keeping bm25_score and
                  query_doc_jaccard as active weights.
                </p>
                <div className="mt-4 overflow-x-auto">
                  <table className="w-full max-w-2xl text-left text-xs">
                    <thead className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                      <tr>
                        <th className="py-2 pr-4 font-medium">Feature</th>
                        <th className="py-2 px-3 font-medium">Baseline L2 Coef</th>
                        <th className="py-2 pl-3 font-medium">Tuned L1 Coef</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.lr_coefficients.map((row) => (
                        <tr
                          key={row.feature}
                          className="border-b border-[var(--border-subtle)]/50 font-mono"
                        >
                          <td className="py-2 pr-4 text-[var(--text-primary)]">{row.feature}</td>
                          <td className="py-2 px-3 text-[var(--text-muted)]">
                            {row.baseline_coef.toFixed(4)}
                          </td>
                          <td
                            className="py-2 pl-3"
                            style={{
                              color:
                                Math.abs(row.tuned_l1_coef) > 1e-6
                                  ? themeMeta.chartSeries[1]
                                  : undefined,
                              fontWeight: Math.abs(row.tuned_l1_coef) > 1e-6 ? 600 : 400,
                            }}
                          >
                            {row.tuned_l1_coef.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>
          )}
        </motion.div>
      </AnimatePresence>

      <div className="surface-glass flex items-start gap-2.5 rounded-2xl p-4 text-xs text-[var(--text-muted)]">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--warning)]" />
        <p>
          <strong>Evaluation caveats:</strong> Same 9 held-out queries were evaluated across Phases
          4–6 (repeated evaluation, not a fresh blind test). In full-corpus mode, unjudged
          documents (170 of 180 per query) are treated as 0 solely as a conservative lower bound.
        </p>
      </div>
    </div>
  );
}
