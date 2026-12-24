"use client";

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ChevronLeft, ChevronRight, Grid, List, Search, X } from "lucide-react";
import { api } from "@/lib/api";
import type {
  DatasetStats,
  DocumentDetailResponse,
  DocumentsListResponse,
} from "@/types/api";
import { usePreferences } from "@/providers/preferences-provider";

export default function KnowledgePage() {
  const { themeMeta, animationsEnabled } = usePreferences();
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [data, setData] = useState<DocumentsListResponse | null>(null);
  const [q, setQ] = useState("");
  const [category, setCategory] = useState("All categories");
  const [page, setPage] = useState(1);
  const [view, setView] = useState<"grid" | "list">("grid");
  const [selected, setSelected] = useState<DocumentDetailResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.datasetStats().then(setStats).catch(() => setStats(null));
  }, []);

  useEffect(() => {
    api
      .documents({ q, category, page, page_size: 12 })
      .then((res) => {
        setData(res);
        setError(null);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load documents."));
  }, [q, category, page]);

  const openDoc = async (docId: string) => {
    try {
      const detail = await api.documentDetail(docId);
      setSelected(detail);
    } catch {
      // Ignore
    }
  };

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6">
      <div className="mb-6">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[var(--accent-primary)]">
          Knowledge Base Explorer
        </p>
        <h1 className="mt-1 font-display text-3xl font-bold tracking-tight text-[var(--text-primary)] sm:text-4xl">
          Synthetic Technical Corpus
        </h1>
        <p className="mt-1.5 text-sm text-[var(--text-muted)]">
          Browse all cleaned records from{" "}
          <code className="font-mono text-[var(--accent-primary)]">data/cleaned_dataset.csv</code>{" "}
          (provenance: {stats?.provenance ?? "CYNARIS Synthetic Educational KB v1.0"}).
        </p>
      </div>

      {/* KPIs + Bright Theme-Independent Category Chart */}
      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="grid grid-cols-2 gap-3 lg:col-span-4">
          {[
            { label: "Documents", value: stats?.total_documents ?? "—" },
            { label: "Categories", value: stats?.total_categories ?? "—" },
            { label: "Indexed Chunks", value: stats?.indexed_chunks ?? "—" },
            { label: "Null Values", value: stats?.null_values_cleaned ?? "—" },
          ].map((k) => (
            <div
              key={k.label}
              className="surface-glass flex flex-col justify-center rounded-2xl p-4 transition hover:-translate-y-0.5 hover:border-[var(--border-strong)]"
            >
              <p className="font-mono text-2xl font-bold text-[var(--text-primary)]">{k.value}</p>
              <p className="mt-0.5 text-xs text-[var(--text-muted)]">{k.label}</p>
            </div>
          ))}
        </div>

        <div className="surface-card rounded-2xl p-4 lg:col-span-8">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Category Distribution
          </h2>
          <div className="h-[220px] w-full">
            {stats ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={stats.category_counts}
                  margin={{ top: 6, right: 8, left: -16, bottom: 44 }}
                >
                  <CartesianGrid stroke={themeMeta.chartGrid} strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="category"
                    tick={{ fill: themeMeta.chartText, fontSize: 10 }}
                    angle={-26}
                    textAnchor="end"
                    interval={0}
                    axisLine={{ stroke: themeMeta.chartGrid }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: themeMeta.chartText, fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: themeMeta.tooltipBg,
                      borderColor: themeMeta.tooltipBorder,
                      borderRadius: 12,
                      color: themeMeta.tooltipText,
                      fontSize: 12,
                    }}
                    cursor={{ fill: "rgba(128,128,128,0.1)" }}
                  />
                  <Bar
                    dataKey="count"
                    radius={[6, 6, 0, 0]}
                    isAnimationActive={animationsEnabled}
                  >
                    {stats.category_counts.map((entry, idx) => (
                      <Cell
                        key={entry.category}
                        fill={themeMeta.chartSeries[idx % themeMeta.chartSeries.length]}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : null}
          </div>
        </div>
      </div>

      {/* Filters & View Toggle */}
      <div className="surface-glass mb-5 flex flex-col gap-3 rounded-2xl p-3.5 sm:flex-row sm:items-center">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setPage(1);
            }}
            placeholder="Filter by title, keyword, or document ID..."
            className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-input)] py-2 pl-9 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
          />
        </div>
        <select
          value={category}
          onChange={(e) => {
            setCategory(e.target.value);
            setPage(1);
          }}
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-xs text-[var(--text-primary)]"
        >
          <option value="All categories">All categories</option>
          {(data?.categories ?? []).map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <div className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
          <button
            type="button"
            onClick={() => setView("grid")}
            aria-label="Grid view"
            className={`rounded-lg p-1.5 transition ${
              view === "grid"
                ? "bg-[var(--bg-selected)] text-[var(--accent-primary)]"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Grid className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setView("list")}
            aria-label="List view"
            className={`rounded-lg p-1.5 transition ${
              view === "list"
                ? "bg-[var(--bg-selected)] text-[var(--accent-primary)]"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <List className="h-4 w-4" />
          </button>
        </div>
      </div>

      {error && (
        <div className="surface-card mb-4 rounded-2xl border-[var(--error)]/40 p-4 text-xs text-[var(--error)]">
          {error}
        </div>
      )}

      {/* Grid or Table */}
      {view === "grid" ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {(data?.items ?? []).map((doc, idx) => (
            <motion.button
              key={doc.document_id}
              type="button"
              onClick={() => openDoc(doc.document_id)}
              initial={animationsEnabled ? { opacity: 0, y: 10 } : false}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25, delay: animationsEnabled ? idx * 0.025 : 0 }}
              className="surface-card flex flex-col justify-between rounded-2xl p-4 text-left transition hover:-translate-y-1 hover:border-[var(--border-strong)] hover:shadow-[0_12px_28px_var(--glow-soft)]"
            >
              <div>
                <div className="flex items-center justify-between gap-2 text-[10px]">
                  <span className="font-mono font-semibold text-[var(--accent-primary)]">
                    {doc.document_id}
                  </span>
                  <span className="truncate rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[var(--text-muted)]">
                    {doc.category}
                  </span>
                </div>
                <h3 className="mt-2 font-display text-sm font-semibold text-[var(--text-primary)]">
                  {doc.title}
                </h3>
                <p className="mt-1.5 line-clamp-3 text-xs leading-relaxed text-[var(--text-muted)]">
                  {doc.content}
                </p>
              </div>
              <div className="mt-3 flex items-center justify-between border-t border-[var(--border-subtle)] pt-2 font-mono text-[10px] text-[var(--text-muted)]">
                <span>{doc.word_count ?? 0} words</span>
                <span>{doc.keyword_count ?? 0} keywords</span>
              </div>
            </motion.button>
          ))}
        </div>
      ) : (
        <div className="surface-card overflow-x-auto rounded-2xl">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)]/70 text-[var(--text-muted)]">
              <tr>
                <th className="px-4 py-3">ID</th>
                <th className="px-4 py-3">Title</th>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3">Words</th>
                <th className="px-4 py-3">Source</th>
              </tr>
            </thead>
            <tbody>
              {(data?.items ?? []).map((doc) => (
                <tr
                  key={doc.document_id}
                  onClick={() => openDoc(doc.document_id)}
                  className="cursor-pointer border-b border-[var(--border-subtle)]/60 transition hover:bg-[var(--bg-hover)]"
                >
                  <td className="px-4 py-2.5 font-mono text-[var(--accent-primary)]">
                    {doc.document_id}
                  </td>
                  <td className="px-4 py-2.5 font-medium text-[var(--text-primary)]">
                    {doc.title}
                  </td>
                  <td className="px-4 py-2.5 text-[var(--text-muted)]">{doc.category}</td>
                  <td className="px-4 py-2.5 font-mono text-[var(--text-muted)]">
                    {doc.word_count}
                  </td>
                  <td className="px-4 py-2.5 text-[var(--text-muted)]">{doc.source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Pagination */}
      {data && (
        <div className="mt-5 flex items-center justify-between text-xs text-[var(--text-muted)]">
          <span>
            Page <strong className="font-mono text-[var(--text-primary)]">{data.page}</strong> of{" "}
            <strong className="font-mono text-[var(--text-primary)]">{data.total_pages}</strong> (
            {data.total} docs)
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => p - 1)}
              className="surface-glass inline-flex items-center gap-1 rounded-full px-3 py-1.5 disabled:opacity-40 hover:border-[var(--border-strong)]"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Prev
            </button>
            <button
              type="button"
              disabled={page >= data.total_pages}
              onClick={() => setPage((p) => p + 1)}
              className="surface-glass inline-flex items-center gap-1 rounded-full px-3 py-1.5 disabled:opacity-40 hover:border-[var(--border-strong)]"
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Animated Preview Modal */}
      <AnimatePresence>
        {selected && (
          <motion.div
            role="dialog"
            aria-modal="true"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
            onClick={() => setSelected(null)}
          >
            <motion.div
              initial={animationsEnabled ? { opacity: 0, scale: 0.95, y: 12 } : false}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={animationsEnabled ? { opacity: 0, scale: 0.96, y: 8 } : undefined}
              transition={{ duration: 0.2 }}
              className="surface-glass max-h-[86vh] w-full max-w-2xl overflow-y-auto rounded-3xl p-6 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-start justify-between gap-3">
                <div>
                  <span className="font-mono text-xs text-[var(--accent-primary)]">
                    {selected.document.document_id} • {selected.document.category}
                  </span>
                  <h2 className="mt-1 font-display text-xl font-bold text-[var(--text-primary)]">
                    {selected.document.title}
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => setSelected(null)}
                  aria-label="Close document preview"
                  className="rounded-full p-1.5 text-[var(--text-muted)] transition hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <p className="mt-4 text-sm leading-relaxed text-[var(--text-muted)]">
                {selected.document.content}
              </p>
              <div className="mt-4 flex flex-wrap gap-2 text-[11px] text-[var(--text-muted)]">
                <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-0.5">
                  Source: {selected.document.source}
                </span>
                <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-0.5">
                  Keywords: {selected.document.keywords}
                </span>
                <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-0.5 font-mono">
                  {selected.document.word_count} words • {selected.document.char_count} chars
                </span>
              </div>
              {selected.related.length > 0 && (
                <div className="mt-5 border-t border-[var(--border-subtle)] pt-4">
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
                    Related Documents (Keyword / Category)
                  </h3>
                  <div className="space-y-1.5">
                    {selected.related.map((r) => (
                      <button
                        key={r.document_id}
                        type="button"
                        onClick={() => openDoc(r.document_id)}
                        className="flex w-full items-center justify-between rounded-xl bg-[var(--bg-elevated)]/60 px-3 py-2 text-left text-xs transition hover:bg-[var(--bg-hover)]"
                      >
                        <span className="text-[var(--text-primary)]">
                          <span className="font-mono text-[var(--accent-primary)]">
                            {r.document_id}
                          </span>{" "}
                          {r.title}
                        </span>
                        <span className="text-[10px] text-[var(--text-muted)]">{r.category}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
