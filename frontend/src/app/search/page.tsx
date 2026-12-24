"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  History,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api, ApiError } from "@/lib/api";
import type { RetrievalMode, SearchResponse, SearchResultItem } from "@/types/api";
import { formatScore } from "@/lib/utils";
import { usePreferences } from "@/providers/preferences-provider";
import { HoverBorderGradient } from "@/components/aceternity/hover-border-gradient";
import { KnowledgeLoader } from "@/components/search/knowledge-loader";

const EXAMPLE_QUERIES = [
  "BM25 keyword retrieval in Haystack pipeline",
  "handling class imbalance and data leakage",
  "StandardScaler and MinMaxScaler feature scaling",
  "FastAPI Pydantic validation and Uvicorn ASGI server",
  "RAG chunk size overlap and source citations",
  "confusion matrix precision recall and f1 score",
];

const MODE_OPTIONS: { value: RetrievalMode; label: string; hint: string }[] = [
  { value: "bm25_only", label: "BM25 Only (Default)", hint: "Best evaluated ranking on this corpus" },
  { value: "bm25_baseline_ml", label: "BM25 + Baseline LR", hint: "Balanced Logistic Regression reranker" },
  { value: "bm25_tuned_ml", label: "BM25 + Tuned L1 LR", hint: "2-feature L1 tuned reranker" },
];

function highlightText(text: string, query: string): React.ReactNode {
  const terms = Array.from(
    new Set(
      query
        .toLowerCase()
        .split(/\s+/)
        .map((t) => t.replace(/[^a-z0-9@_+.-]/g, ""))
        .filter((t) => t.length >= 3)
    )
  );
  if (terms.length === 0) return text;
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = text.split(regex);
  return parts.map((part, idx) =>
    terms.some((t) => t === part.toLowerCase()) ? (
      <mark
        key={idx}
        className="rounded bg-[var(--accent-primary)]/22 px-0.5 text-[var(--text-primary)]"
      >
        {part}
      </mark>
    ) : (
      <React.Fragment key={idx}>{part}</React.Fragment>
    )
  );
}

export default function SearchPage() {
  const { searchHistory, addSearchHistory, clearSearchHistory, animationsEnabled } = usePreferences();
  const [query, setQuery] = useState("BM25 keyword retrieval in Haystack pipeline");
  const [mode, setMode] = useState<RetrievalMode>("bm25_only");
  const [topK, setTopK] = useState(5);
  const [category, setCategory] = useState("All categories");
  const [categories, setCategories] = useState<string[]>([]);
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    api
      .datasetStats()
      .then((s) => setCategories(s.category_counts.map((c) => c.category)))
      .catch(() => setCategories([]));
  }, []);

  const runSearch = async (overrideQuery?: string, overrideMode?: RetrievalMode) => {
    const q = (overrideQuery ?? query).trim();
    const m = overrideMode ?? mode;
    if (!q) {
      setError("Please enter a non-empty search query.");
      setResponse(null);
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const data = await api.search(
        {
          query: q,
          top_k: topK,
          mode: m,
          category: category === "All categories" ? null : category,
        },
        controller.signal
      );
      setResponse(data);
      setExpandedId(data.results[0]?.document_id ?? null);
      addSearchHistory({ query: q, mode: m, resultCount: data.result_count });
    } catch (err) {
      if (err instanceof ApiError && err.message.includes("cancelled")) return;
      setResponse(null);
      setError(err instanceof Error ? err.message : "Search failed.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      runSearch("BM25 keyword retrieval in Haystack pipeline", "bm25_only");
    });
    return () => cancelAnimationFrame(frame);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleCopy = async (item: SearchResultItem) => {
    try {
      await navigator.clipboard.writeText(
        `[${item.document_id}] ${item.title}\nCategory: ${item.category}\n${item.content}`
      );
      setCopiedId(item.document_id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  const activeModeMeta = useMemo(() => MODE_OPTIONS.find((o) => o.value === mode), [mode]);

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
      <div className="mb-6">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[var(--accent-primary)]">
          Workspace • Intelligent Search
        </p>
        <h1 className="mt-1 font-display text-3xl font-bold tracking-tight text-[var(--text-primary)] sm:text-4xl">
          Search the knowledge base
        </h1>
        <p className="mt-1.5 text-sm text-[var(--text-muted)]">
          Default retrieval uses{" "}
          <code className="font-mono text-[var(--accent-primary)]">bm25_only</code> (best evaluated
          ranking in Phase 6). Switch modes to compare baseline and tuned ML relevance rerankers.
        </p>
      </div>

      {/* Glossy Liquid Glass Search Bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          runSearch();
        }}
        className="surface-glass rounded-3xl p-4 sm:p-5 transition-shadow focus-within:border-[var(--border-strong)] focus-within:shadow-[0_0_32px_var(--glow-soft)]"
      >
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-4 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search technical documents, algorithms, pipelines..."
              aria-label="Search query"
              className="w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-input)] py-3 pl-11 pr-4 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] transition focus:border-[var(--accent-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--focus-ring)]"
            />
          </div>
          <HoverBorderGradient
            as="button"
            containerClassName="rounded-2xl shrink-0"
            className="inline-flex w-full items-center justify-center gap-2 bg-[var(--bg-primary)] px-6 py-3 text-sm font-semibold text-[var(--text-primary)] sm:w-auto"
          >
            <Sparkles className="h-4 w-4 text-[var(--accent-primary)]" />
            Search Documents
          </HoverBorderGradient>
        </div>

        {/* Controls */}
        <div className="mt-4 grid grid-cols-1 gap-3 border-t border-[var(--border-subtle)] pt-4 sm:grid-cols-3">
          <label className="block">
            <span className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]">
              Retrieval Mode
            </span>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as RetrievalMode)}
              className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-xs text-[var(--text-primary)] transition hover:border-[var(--border-strong)] focus:border-[var(--accent-primary)] focus:outline-none"
            >
              {MODE_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]">
              Category Filter
            </span>
            <select
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-xs text-[var(--text-primary)] transition hover:border-[var(--border-strong)] focus:border-[var(--accent-primary)] focus:outline-none"
            >
              <option value="All categories">All categories</option>
              {categories.map((cat) => (
                <option key={cat} value={cat}>
                  {cat}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="mb-1 flex justify-between text-[11px] font-medium text-[var(--text-muted)]">
              <span>Top-K Results</span>
              <span className="font-mono text-[var(--accent-primary)]">{topK}</span>
            </span>
            <input
              type="range"
              min={1}
              max={15}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="mt-2 w-full accent-[var(--accent-primary)]"
            />
          </label>
        </div>

        {/* Animated example query chips */}
        <div className="mt-4 flex flex-wrap gap-1.5">
          {EXAMPLE_QUERIES.map((eq) => (
            <motion.button
              key={eq}
              type="button"
              whileHover={animationsEnabled ? { y: -1, scale: 1.02 } : undefined}
              whileTap={animationsEnabled ? { scale: 0.97 } : undefined}
              onClick={() => {
                setQuery(eq);
                runSearch(eq);
              }}
              className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 px-3 py-1 text-[11px] text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
            >
              {eq}
            </motion.button>
          ))}
        </div>
      </form>

      {/* Main layout: Results + Search History Sidebar */}
      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-9 space-y-4">
          {loading && <KnowledgeLoader label="Searching knowledge base and scoring relevance..." />}

          {!loading && error && (
            <div className="surface-card flex items-start gap-3 rounded-2xl border-[var(--error)]/40 p-5">
              <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-[var(--error)]" />
              <div className="flex-1">
                <p className="text-sm font-semibold text-[var(--text-primary)]">Search Error</p>
                <p className="mt-1 text-xs text-[var(--text-muted)]">{error}</p>
                <button
                  type="button"
                  onClick={() => runSearch()}
                  className="mt-3 inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--border-strong)]"
                >
                  <RefreshCw className="h-3 w-3" /> Retry
                </button>
              </div>
            </div>
          )}

          {!loading && !error && response && (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-[var(--text-muted)]">
                <span>
                  Showing{" "}
                  <strong className="font-mono text-[var(--text-primary)]">
                    {response.result_count}
                  </strong>{" "}
                  result(s) via{" "}
                  <code className="font-mono text-[var(--accent-primary)]">{response.mode}</code>
                  {activeModeMeta && (
                    <span className="hidden sm:inline"> • {activeModeMeta.hint}</span>
                  )}
                </span>
                <span className="inline-flex items-center gap-1 font-mono text-[11px]">
                  <Clock className="h-3 w-3 text-[var(--accent-primary)]" />
                  {response.execution_time_ms.toFixed(1)} ms
                </span>
              </div>

              <p className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3.5 py-2 text-[11px] text-[var(--text-muted)]">
                {response.score_note} Scores are raw retrieval/model outputs — not calibrated
                confidence percentages.
              </p>

              {response.results.length === 0 ? (
                <div className="surface-card rounded-2xl p-8 text-center">
                  <p className="text-sm font-medium text-[var(--text-primary)]">
                    No matching documents found.
                  </p>
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    Try broader keywords or switch the category filter back to All categories.
                  </p>
                </div>
              ) : (
                <div className="space-y-3">
                  {response.results.map((item, idx) => {
                    const isOpen = expandedId === item.document_id;
                    return (
                      <motion.article
                        key={item.document_id}
                        initial={animationsEnabled ? { opacity: 0, y: 14 } : false}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{
                          duration: 0.3,
                          delay: animationsEnabled ? idx * 0.045 : 0,
                          ease: [0.22, 1, 0.36, 1],
                        }}
                        className="surface-card rounded-2xl p-4 sm:p-5 transition hover:-translate-y-0.5 hover:border-[var(--border-strong)] hover:shadow-[0_12px_32px_var(--glow-soft)]"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-2 text-[11px]">
                              <span className="rounded-full bg-[var(--bg-selected)] px-2.5 py-0.5 font-mono font-bold text-[var(--accent-primary)]">
                                #{item.rank}
                              </span>
                              <span className="font-mono text-[var(--text-muted)]">
                                {item.document_id}
                              </span>
                              <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-0.5 text-[var(--text-primary)]">
                                {item.category}
                              </span>
                            </div>
                            <h2 className="mt-2 font-display text-lg font-semibold text-[var(--text-primary)]">
                              {item.title}
                            </h2>
                          </div>

                          <div className="flex shrink-0 items-center gap-2">
                            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-right">
                              <span className="block text-[9px] uppercase tracking-wider text-[var(--text-muted)]">
                                BM25
                              </span>
                              <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                                {formatScore(item.bm25_score, 3)}
                              </span>
                            </div>
                            {item.ml_relevance_score !== null && (
                              <div className="rounded-xl border border-[var(--border-strong)] bg-[var(--bg-selected)] px-2.5 py-1.5 text-right">
                                <span className="block text-[9px] uppercase tracking-wider text-[var(--accent-primary)]">
                                  ML Est.
                                </span>
                                <span className="font-mono text-xs font-semibold text-[var(--accent-primary)]">
                                  {formatScore(item.ml_relevance_score, 4)}
                                </span>
                              </div>
                            )}
                          </div>
                        </div>

                        <p className="mt-2.5 text-sm leading-relaxed text-[var(--text-muted)]">
                          {isOpen
                            ? highlightText(item.content, response.query)
                            : highlightText(
                                item.content.slice(0, 210) +
                                  (item.content.length > 210 ? "…" : ""),
                                response.query
                              )}
                        </p>

                        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-3 text-[11px] text-[var(--text-muted)]">
                          <span className="truncate">
                            Source:{" "}
                            <strong className="font-medium text-[var(--text-primary)]">
                              {item.source}
                            </strong>
                          </span>
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => handleCopy(item)}
                              className="inline-flex items-center gap-1 rounded-full border border-[var(--border-subtle)] px-2.5 py-1 transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                            >
                              {copiedId === item.document_id ? (
                                <>
                                  <Check className="h-3 w-3 text-[var(--status-ok)]" /> Copied
                                </>
                              ) : (
                                <>
                                  <Copy className="h-3 w-3" /> Copy
                                </>
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={() => setExpandedId(isOpen ? null : item.document_id)}
                              className="inline-flex items-center gap-1 rounded-full border border-[var(--border-subtle)] px-2.5 py-1 transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                            >
                              {isOpen ? (
                                <>
                                  Collapse <ChevronUp className="h-3 w-3" />
                                </>
                              ) : (
                                <>
                                  Expand <ChevronDown className="h-3 w-3" />
                                </>
                              )}
                            </button>
                          </div>
                        </div>
                      </motion.article>
                    );
                  })}
                </div>
              )}
            </>
          )}
        </div>

        {/* Local Search History */}
        <aside className="lg:col-span-3">
          <div className="surface-glass sticky top-20 rounded-2xl p-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
                <History className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
                Recent Searches
              </h3>
              {searchHistory.length > 0 && (
                <button
                  type="button"
                  onClick={clearSearchHistory}
                  aria-label="Clear search history"
                  className="text-[var(--text-muted)] transition hover:text-[var(--error)]"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
            {searchHistory.length === 0 ? (
              <p className="text-xs text-[var(--text-muted)]">
                Queries run in this browser will appear here (stored locally only).
              </p>
            ) : (
              <ul className="space-y-1.5">
                {searchHistory.slice(0, 8).map((h, i) => (
                  <li key={`${h.query}-${i}`}>
                    <button
                      type="button"
                      onClick={() => {
                        setQuery(h.query);
                        setMode(h.mode as RetrievalMode);
                        runSearch(h.query, h.mode as RetrievalMode);
                      }}
                      className="w-full rounded-xl border border-transparent bg-[var(--bg-elevated)]/55 px-3 py-2 text-left transition hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]"
                    >
                      <span className="block truncate text-xs font-medium text-[var(--text-primary)]">
                        {h.query}
                      </span>
                      <span className="mt-0.5 block font-mono text-[10px] text-[var(--text-muted)]">
                        {h.mode} • {h.resultCount} hits
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
