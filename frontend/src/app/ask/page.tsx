"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  MessageSquarePlus,
  Send,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api } from "@/lib/api";
import type { RetrievalMode } from "@/types/api";
import { formatScore } from "@/lib/utils";
import { usePreferences } from "@/providers/preferences-provider";
import { TextGenerateEffect } from "@/components/aceternity/text-generate-effect";
import { HoverBorderGradient } from "@/components/aceternity/hover-border-gradient";
import { KnowledgeLoader } from "@/components/search/knowledge-loader";

const SUGGESTED_QUESTIONS = [
  "How does BM25 rank documents?",
  "Why does accuracy fail on imbalanced classification?",
  "What is Retrieval-Augmented Generation?",
  "How does FastAPI validate request payloads?",
  "What is the difference between StandardScaler and MinMaxScaler?",
  "What is the current stock price of Apple today?",
];

export default function AskPage() {
  const { qaHistory, addQaTurn, clearQaHistory, animationsEnabled } = usePreferences();
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("bm25_only");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [openCiteId, setOpenCiteId] = useState<string | null>(null);

  const ask = async (text?: string) => {
    const q = (text ?? question).trim();
    if (!q) return;
    setQuestion("");
    setLoading(true);
    setError(null);
    try {
      const res = await api.answer({ question: q, mode, top_k_docs: 8 });
      addQaTurn({
        question: q,
        answered: res.answered,
        answer: res.answer,
        supporting_text: res.supporting_text,
        source_document_id: res.source_document_id,
        source_title: res.source_title,
        source_category: res.source_category,
        retrieval_mode: res.retrieval_mode,
        bm25_score: res.bm25_score,
        ml_relevance_score: res.ml_relevance_score,
        sentence_match_score: res.sentence_match_score,
        qa_method: res.qa_method,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch extractive answer.");
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  return (
    <div className="mx-auto max-w-4xl px-4 py-8 sm:px-6">
      <div className="mb-6 flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[var(--accent-primary)]">
            <Sparkles className="h-3.5 w-3.5" />
            Ask Haystack • Extractive QA
          </p>
          <h1 className="mt-1 font-display text-3xl font-bold tracking-tight text-[var(--text-primary)] sm:text-4xl">
            Ask grounded questions
          </h1>
          <p className="mt-1.5 max-w-2xl text-xs leading-relaxed text-[var(--text-muted)] sm:text-sm">
            Uses deterministic{" "}
            <strong className="text-[var(--text-primary)]">extractive sentence selection</strong>{" "}
            directly on retrieved documents —{" "}
            <strong className="text-[var(--text-primary)]">not</strong> a generative LLM. History is
            stored locally in your browser.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <motion.button
            type="button"
            whileHover={animationsEnabled ? { scale: 1.04 } : undefined}
            whileTap={animationsEnabled ? { scale: 0.96 } : undefined}
            onClick={clearQaHistory}
            className="surface-glass inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          >
            <MessageSquarePlus className="h-3.5 w-3.5 text-[var(--accent-primary)]" /> New
          </motion.button>
          {qaHistory.length > 0 && (
            <motion.button
              type="button"
              whileHover={animationsEnabled ? { scale: 1.04 } : undefined}
              whileTap={animationsEnabled ? { scale: 0.96 } : undefined}
              onClick={clearQaHistory}
              className="surface-glass inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium text-[var(--text-muted)] transition hover:border-[var(--error)]/50 hover:text-[var(--error)]"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear
            </motion.button>
          )}
        </div>
      </div>

      {/* Animated Suggested Questions */}
      <div className="mb-6 flex flex-wrap gap-2">
        {SUGGESTED_QUESTIONS.map((sq, idx) => (
          <motion.button
            key={sq}
            type="button"
            onClick={() => ask(sq)}
            disabled={loading}
            initial={animationsEnabled ? { opacity: 0, y: 8 } : false}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25, delay: animationsEnabled ? idx * 0.04 : 0 }}
            whileHover={animationsEnabled ? { y: -2, scale: 1.02 } : undefined}
            whileTap={animationsEnabled ? { scale: 0.97 } : undefined}
            className="surface-glass rounded-full px-3.5 py-1.5 text-xs text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] hover:shadow-[0_4px_18px_var(--glow-soft)] disabled:opacity-50"
          >
            {sq}
          </motion.button>
        ))}
      </div>

      {/* Conversation Thread */}
      <div className="mb-6 space-y-4">
        {qaHistory.length === 0 && !loading && (
          <motion.div
            initial={animationsEnabled ? { opacity: 0, scale: 0.98 } : false}
            animate={{ opacity: 1, scale: 1 }}
            className="surface-card rounded-3xl p-8 text-center"
          >
            <Sparkles className="mx-auto mb-3 h-7 w-7 text-[var(--accent-primary)] opacity-85" />
            <p className="font-display text-lg font-semibold text-[var(--text-primary)]">
              Ready for your first question
            </p>
            <p className="mt-1.5 text-xs text-[var(--text-muted)]">
              Try asking about BM25, imbalanced classification, or RAG — or test abstention with an
              out-of-domain question like Apple&apos;s stock price.
            </p>
          </motion.div>
        )}

        <AnimatePresence initial={false}>
          {qaHistory.map((turn, idx) => {
            const isLatest = idx === qaHistory.length - 1;
            const citeOpen = openCiteId === turn.id;
            return (
              <motion.div
                key={turn.id}
                initial={animationsEnabled ? { opacity: 0, y: 14 } : false}
                animate={{ opacity: 1, y: 0 }}
                exit={animationsEnabled ? { opacity: 0, y: -8 } : undefined}
                transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
                className="space-y-2.5"
              >
                {/* User bubble */}
                <div className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-tr-sm border border-[var(--border-strong)] bg-[var(--bg-selected)] px-4 py-2.5 text-sm text-[var(--text-primary)] shadow-[0_6px_22px_var(--glow-soft)] backdrop-blur-md">
                    {turn.question}
                  </div>
                </div>

                {/* Assistant extractive answer */}
                <div className="surface-card rounded-2xl rounded-tl-sm p-4 sm:p-5 transition hover:border-[var(--border-strong)]">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
                    <span>
                      Extractive Answer • {turn.retrieval_mode}
                      {turn.bm25_score !== null ? ` • BM25 ${formatScore(turn.bm25_score, 2)}` : ""}
                      {turn.ml_relevance_score !== null
                        ? ` • ML ${formatScore(turn.ml_relevance_score, 3)}`
                        : ""}
                    </span>
                    <span
                      className={
                        turn.answered ? "text-[var(--status-ok)]" : "text-[var(--status-warn)]"
                      }
                    >
                      {turn.answered ? "Evidence Found" : "Insufficient Evidence"}
                    </span>
                  </div>

                  {turn.answered ? (
                    <div className="text-sm leading-relaxed text-[var(--text-primary)]">
                      {isLatest && animationsEnabled ? (
                        <TextGenerateEffect words={turn.answer} filter={false} duration={0.35} />
                      ) : (
                        <p>{turn.answer}</p>
                      )}
                    </div>
                  ) : (
                    <p className="text-sm text-[var(--status-warn)]">{turn.answer}</p>
                  )}

                  {turn.answered && turn.source_document_id && (
                    <div className="mt-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-3 transition hover:border-[var(--border-strong)]">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs">
                          <span className="font-mono font-semibold text-[var(--accent-primary)]">
                            [{turn.source_document_id}]
                          </span>{" "}
                          <span className="font-medium text-[var(--text-primary)]">
                            {turn.source_title}
                          </span>{" "}
                          <span className="text-[var(--text-muted)]">
                            • {turn.source_category}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() =>
                              handleCopy(
                                turn.id,
                                `${turn.answer}\n\nSource: [${turn.source_document_id}] ${turn.source_title}`
                              )
                            }
                            className="inline-flex items-center gap-1 rounded-full border border-[var(--border-subtle)] px-2.5 py-0.5 text-[11px] text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                          >
                            {copiedId === turn.id ? (
                              <Check className="h-3 w-3 text-[var(--status-ok)]" />
                            ) : (
                              <Copy className="h-3 w-3" />
                            )}
                            {copiedId === turn.id ? "Copied" : "Copy"}
                          </button>
                          <button
                            type="button"
                            onClick={() => setOpenCiteId(citeOpen ? null : turn.id)}
                            className="inline-flex items-center gap-1 rounded-full border border-[var(--border-subtle)] px-2.5 py-0.5 text-[11px] text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                          >
                            Citation{" "}
                            {citeOpen ? (
                              <ChevronUp className="h-3 w-3" />
                            ) : (
                              <ChevronDown className="h-3 w-3" />
                            )}
                          </button>
                        </div>
                      </div>

                      <AnimatePresence>
                        {citeOpen && turn.supporting_text && (
                          <motion.div
                            initial={animationsEnabled ? { opacity: 0, height: 0 } : false}
                            animate={{ opacity: 1, height: "auto" }}
                            exit={animationsEnabled ? { opacity: 0, height: 0 } : undefined}
                            transition={{ duration: 0.22 }}
                            className="overflow-hidden"
                          >
                            <p className="mt-2.5 border-t border-[var(--border-subtle)] pt-2.5 text-xs leading-relaxed text-[var(--text-muted)]">
                              {turn.supporting_text}
                            </p>
                          </motion.div>
                        )}
                      </AnimatePresence>
                    </div>
                  )}
                </div>
              </motion.div>
            );
          })}
        </AnimatePresence>

        {loading && (
          <KnowledgeLoader label="Retrieving passages and selecting grounded evidence..." />
        )}
        {error && (
          <div className="surface-card flex items-center gap-2.5 rounded-2xl border-[var(--error)]/40 p-4 text-xs text-[var(--error)]">
            <AlertCircle className="h-4 w-4 shrink-0" />
            {error}
          </div>
        )}
      </div>

      {/* Glossy Liquid Glass Animated Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask();
        }}
        className="surface-glass rounded-3xl p-3 sm:p-4 transition-shadow duration-300 focus-within:border-[var(--border-strong)] focus-within:shadow-[0_0_32px_var(--glow-soft)]"
      >
        <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question grounded in the 180-document knowledge base..."
            aria-label="Ask Haystack question"
            className="flex-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-input)] px-4 py-3 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] transition focus:border-[var(--accent-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--focus-ring)]"
          />
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as RetrievalMode)}
            aria-label="Retrieval mode for QA"
            className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-3 text-xs text-[var(--text-primary)] transition hover:border-[var(--border-strong)] focus:outline-none"
          >
            <option value="bm25_only">BM25 Only (Default)</option>
            <option value="bm25_baseline_ml">BM25 + Baseline LR</option>
            <option value="bm25_tuned_ml">BM25 + Tuned L1 LR</option>
          </select>
          <HoverBorderGradient
            as="button"
            containerClassName="rounded-2xl shrink-0"
            className="inline-flex w-full items-center justify-center gap-2 bg-[var(--bg-primary)] px-5 py-2.5 text-sm font-semibold text-[var(--text-primary)] disabled:opacity-50 sm:w-auto"
          >
            <Send className="h-4 w-4 text-[var(--accent-primary)]" />
            Ask
          </HoverBorderGradient>
        </div>
      </form>
    </div>
  );
}
