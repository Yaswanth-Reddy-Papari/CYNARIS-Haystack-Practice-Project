"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Cpu,
  Database,
  FileSearch,
  Filter,
  MessageSquareText,
  Server,
  Sparkles,
  User,
} from "lucide-react";
import { usePreferences } from "@/providers/preferences-provider";

const STAGES = [
  {
    id: "query",
    title: "User Query / Question",
    badge: "Input",
    module: "app.py / api.py",
    icon: User,
    summary:
      "Accepted via the Streamlit UI (app.py) or typed FastAPI Pydantic schema (api.py) with non-empty validation.",
    details: [
      "Supports search queries (POST /search) and natural questions (POST /answer).",
      "Default mode is bm25_only (best evaluated ranking in Phase 6).",
    ],
  },
  {
    id: "store",
    title: "Haystack Document Store",
    badge: "haystack-ai 3.3.0",
    module: "preprocessing/pipeline.py",
    icon: Database,
    summary:
      "180 cleaned, deduplicated educational documents indexed into InMemoryDocumentStore with metadata preserved.",
    details: [
      "Unicode NFKC normalization, duplicate checks, non-null sentinels (source='Unknown', keywords='Not specified').",
      "Chunked safely via src/ingestion.py preserving parent_document_id & category.",
    ],
  },
  {
    id: "bm25",
    title: "BM25 Candidate Retrieval",
    badge: "Default Mode",
    module: "src/ingestion.py",
    icon: FileSearch,
    summary:
      "InMemoryBM25Retriever scores term frequency, IDF, and length normalization to retrieve top-k candidates.",
    details: [
      "Achieved P@1=1.0000 and MRR=1.0000 across the 9 held-out synthetic queries.",
      "Known-relevant candidate recall@20 = 86.1% (31/36).",
    ],
  },
  {
    id: "features",
    title: "9-Feature Extraction",
    badge: "Optional ML Path",
    module: "src/features.py & src/reranking.py",
    icon: Filter,
    summary:
      "Builds the exact 9-feature contract (no category labels, ground-truth labels, or query IDs).",
    details: [
      "Query-doc: bm25_score, query_doc_token_overlap, query_doc_jaccard, query_length.",
      "Doc-level: word_count, char_count, avg_word_length, unique_word_ratio, keyword_count.",
    ],
  },
  {
    id: "ml",
    title: "ML Relevance Scoring",
    badge: "production_pipeline.pkl",
    module: "models/production_pipeline.pkl",
    icon: Sparkles,
    summary:
      "Fitted SimpleImputer(median) → StandardScaler → L1 Logistic Regression pipeline (powers POST /predict & optional reranking).",
    details: [
      "Tuned via 5-fold StratifiedGroupKFold: CV F1=0.7531 ± 0.0695, CV ROC-AUC=0.8718 ± 0.0674.",
      "Strong L1 regularization retained bm25_score and query_doc_jaccard as active weights.",
    ],
  },
  {
    id: "qa",
    title: "Reranking & Extractive QA",
    badge: "Grounded Output",
    module: "src/question_answering.py",
    icon: MessageSquareText,
    summary:
      "Deterministic tie-breaking ranks results; QA applies suffix normalization, IDF/technical-term weights, and abstention.",
    details: [
      "Zero external LLMs or fabricated citations.",
      "Returns answered=False whenever supporting evidence falls below threshold.",
    ],
  },
  {
    id: "serving",
    title: "Dual Delivery Layer",
    badge: "UI + REST API",
    module: "app.py & api.py + frontend/",
    icon: Server,
    summary:
      "Next.js Knowledge Platform consumes FastAPI via same-origin proxy; Streamlit remains preserved as fallback.",
    details: [
      "FastAPI: http://127.0.0.1:8000/docs (6 core + 7 read-only endpoints).",
      "Streamlit fallback: venv\\Scripts\\python.exe -m streamlit run app.py.",
    ],
  },
];

export default function ArchitecturePage() {
  const { animationsEnabled } = usePreferences();
  const [activeId, setActiveId] = useState(STAGES[2].id);
  const active = STAGES.find((s) => s.id === activeId) ?? STAGES[0];
  const activeIndex = STAGES.findIndex((s) => s.id === activeId);

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
      <div className="mb-8">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[var(--accent-primary)]">
          Interactive System Flow
        </p>
        <h1 className="mt-1 font-display text-3xl font-bold tracking-tight text-[var(--text-primary)] sm:text-4xl">
          Verified End-to-End Pipeline
        </h1>
        <p className="mt-1.5 max-w-2xl text-sm text-[var(--text-muted)]">
          Click any stage below to inspect its exact Python module, data contract, and verified
          behavior. Animated flow indicators illustrate the data path.
        </p>
      </div>

      <div className="surface-card rounded-3xl p-5 sm:p-8">
        {/* Flowing Pipeline Bar (desktop overview) */}
        <div className="mb-6 hidden lg:flex items-center justify-between px-4">
          {STAGES.map((stage, idx) => {
            const isPastOrActive = idx <= activeIndex;
            const isActive = stage.id === activeId;
            return (
              <div key={stage.id} className="flex flex-1 items-center last:flex-none">
                <button
                  type="button"
                  onClick={() => setActiveId(stage.id)}
                  aria-label={`Select stage ${idx + 1}: ${stage.title}`}
                  className={`relative z-10 flex h-8 w-8 items-center justify-center rounded-full border font-mono text-[11px] font-semibold transition-all duration-300 ${
                    isActive
                      ? "scale-110 border-[var(--accent-primary)] bg-[var(--accent-primary)] text-[var(--accent-fg)] shadow-[0_0_20px_var(--glow-soft)]"
                      : isPastOrActive
                      ? "border-[var(--border-strong)] bg-[var(--bg-selected)] text-[var(--text-primary)]"
                      : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  {idx + 1}
                </button>
                {idx < STAGES.length - 1 && (
                  <svg
                    viewBox="0 0 100 10"
                    className="mx-1 h-2.5 flex-1 overflow-visible"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                  >
                    <line
                      x1="0"
                      y1="5"
                      x2="100"
                      y2="5"
                      stroke="var(--border-subtle)"
                      strokeWidth="2"
                    />
                    <line
                      x1="0"
                      y1="5"
                      x2="100"
                      y2="5"
                      stroke={idx < activeIndex ? "var(--accent-primary)" : "var(--accent-secondary)"}
                      strokeOpacity={idx < activeIndex ? 0.9 : 0.45}
                      strokeWidth="2"
                      className={animationsEnabled ? "flow-connector-animated" : undefined}
                    />
                  </svg>
                )}
              </div>
            );
          })}
        </div>

        {/* Interactive Node Grid */}
        <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 lg:grid-cols-4">
          {STAGES.map((stage, idx) => {
            const Icon = stage.icon;
            const isActive = stage.id === activeId;
            return (
              <motion.button
                key={stage.id}
                type="button"
                onClick={() => setActiveId(stage.id)}
                whileHover={animationsEnabled ? { y: -4, scale: 1.015 } : undefined}
                whileTap={animationsEnabled ? { scale: 0.985 } : undefined}
                className={`group relative flex flex-col items-start rounded-2xl border p-4 text-left transition-all duration-200 ${
                  isActive
                    ? "border-[var(--border-strong)] bg-[var(--bg-selected)] shadow-[0_0_28px_var(--glow-soft)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/55 hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                {isActive && (
                  <motion.span
                    layoutId="flow-active-glow"
                    transition={{ type: "spring", stiffness: 320, damping: 28 }}
                    className="pointer-events-none absolute inset-0 rounded-2xl ring-1 ring-[var(--accent-primary)]/60"
                  />
                )}

                <div className="mb-3 flex w-full items-center justify-between">
                  <span
                    className={`flex h-9 w-9 items-center justify-center rounded-xl transition ${
                      isActive
                        ? "bg-[var(--accent-primary)] text-[var(--accent-fg)] shadow-[0_4px_14px_var(--glow-soft)]"
                        : "bg-[var(--bg-primary)]/80 text-[var(--accent-primary)] group-hover:scale-105"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                  </span>
                  <span className="font-mono text-[10px] text-[var(--text-muted)]">
                    0{idx + 1}
                  </span>
                </div>

                <p className="font-display text-sm font-semibold text-[var(--text-primary)]">
                  {stage.title}
                </p>
                <span className="mt-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-primary)]/55 px-2.5 py-0.5 font-mono text-[9px] text-[var(--text-muted)]">
                  {stage.badge}
                </span>

                {/* Animated directional connector indicator between adjacent cards */}
                {idx < STAGES.length - 1 && idx % 4 !== 3 && (
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute -right-2.5 top-1/2 hidden -translate-y-1/2 lg:flex items-center"
                  >
                    <span className="relative h-2 w-2 rounded-full bg-[var(--accent-primary)]">
                      {animationsEnabled && (
                        <span className="absolute inset-0 animate-ping rounded-full bg-[var(--accent-primary)] opacity-55" />
                      )}
                    </span>
                  </span>
                )}
              </motion.button>
            );
          })}
        </div>

        {/* Animated Stage Inspector Drawer */}
        <div className="surface-glass mt-6 rounded-2xl border border-[var(--border-strong)] p-5 sm:p-6">
          <AnimatePresence mode="wait">
            <motion.div
              key={active.id}
              initial={animationsEnabled ? { opacity: 0, y: 10 } : false}
              animate={{ opacity: 1, y: 0 }}
              exit={animationsEnabled ? { opacity: 0, y: -6 } : undefined}
              transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <Cpu className="h-5 w-5 text-[var(--accent-primary)]" />
                  <h2 className="font-display text-xl font-bold text-[var(--text-primary)]">
                    {active.title}
                  </h2>
                </div>
                <span className="rounded-full border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-3 py-1 font-mono text-xs text-[var(--accent-primary)]">
                  {active.module}
                </span>
              </div>
              <p className="mt-3 text-sm leading-relaxed text-[var(--text-muted)]">
                {active.summary}
              </p>
              <ul className="mt-4 space-y-2 text-xs text-[var(--text-primary)]">
                {active.details.map((d) => (
                  <li key={d} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--accent-primary)]" />
                    <span>{d}</span>
                  </li>
                ))}
              </ul>
            </motion.div>
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
