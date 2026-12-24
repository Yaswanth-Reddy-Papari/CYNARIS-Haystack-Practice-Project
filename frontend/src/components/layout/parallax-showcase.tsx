"use client";

import { useRef } from "react";
import Link from "next/link";
import { motion, useScroll, useTransform, useSpring } from "motion/react";
import {
  BarChart3,
  Cpu,
  Database,
  FileSearch,
  Layers,
  MessageSquareText,
  Orbit,
  Server,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { usePreferences } from "@/providers/preferences-provider";

const SHOWCASE_ITEMS = [
  { title: "BM25 Retrieval", desc: "Okapi BM25 ranking over 180 indexed technical docs", href: "/search", badge: "Default Mode", icon: FileSearch },
  { title: "Extractive QA", desc: "Source-grounded sentence selection with abstention", href: "/ask", badge: "Zero Hallucination", icon: MessageSquareText },
  { title: "ML Reranking", desc: "Balanced & tuned L1 Logistic Regression pipelines", href: "/analytics", badge: "ROC-AUC 0.8807", icon: Sparkles },
  { title: "Knowledge Base", desc: "Searchable explorer across 12 technical categories", href: "/knowledge", badge: "180 Documents", icon: Database },
  { title: "Knowledge Galaxy", desc: "Interactive 3D cluster & keyword graph in Three.js", href: "/galaxy", badge: "WebGL 3D", icon: Orbit },
  { title: "Model Analytics", desc: "CV, learning curve, ROC, confusion matrices & tuning", href: "/analytics", badge: "5-Fold Grouped CV", icon: BarChart3 },
  { title: "Ranking Evaluation", desc: "Honest P@K, R@K, MRR & nDCG@K comparison", href: "/analytics", badge: "9 Held-Out Queries", icon: Layers },
  { title: "System Architecture", desc: "Interactive end-to-end retrieval & scoring pipeline", href: "/architecture", badge: "Live Flow", icon: Cpu },
  { title: "FastAPI Service", desc: "Typed REST API with Swagger UI & Pydantic validation", href: "/documentation", badge: "127.0.0.1:8000", icon: Server },
  { title: "Production Pipeline", desc: "Exact parity joblib package with 9-feature contract", href: "/analytics", badge: "Max Diff 0.0", icon: ShieldCheck },
];

export function HaystackParallaxShowcase() {
  const ref = useRef<HTMLDivElement>(null);
  const { animationsEnabled } = usePreferences();
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ["start end", "end start"],
  });
  const springConfig = { stiffness: 180, damping: 28, mass: 0.4 };
  const row1X = useSpring(useTransform(scrollYProgress, [0, 1], animationsEnabled ? [-40, 40] : [0, 0]), springConfig);
  const row2X = useSpring(useTransform(scrollYProgress, [0, 1], animationsEnabled ? [40, -40] : [0, 0]), springConfig);

  const firstRow = SHOWCASE_ITEMS.slice(0, 5);
  const secondRow = SHOWCASE_ITEMS.slice(5, 10);

  return (
    <section ref={ref} className="relative overflow-hidden py-20 sm:py-28">
      <div className="mx-auto max-w-7xl px-4 sm:px-6">
        <div className="mb-12 max-w-2xl">
          <p className="mb-2 font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[var(--accent-primary)]">
            Platform Capabilities
          </p>
          <h2 className="font-display text-3xl font-bold tracking-tight text-[var(--text-primary)] sm:text-4xl">
            Every stage of the knowledge pipeline, engineered to inspect.
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-[var(--text-muted)] sm:text-base">
            Scroll through the verified Haystack modules — from Okapi BM25 retrieval and extractive QA to grouped cross-validation, 3D exploration, and FastAPI deployment.
          </p>
        </div>
      </div>

      <div className="space-y-5">
        <motion.div style={{ x: row1X }} className="flex gap-4 px-4 overflow-x-auto pb-2 md:overflow-visible md:justify-center">
          {firstRow.map((item) => {
            const Icon = item.icon;
            return (
              <Link
                key={item.title}
                href={item.href}
                className="surface-card group relative flex w-[260px] shrink-0 flex-col justify-between rounded-2xl p-5 transition duration-300 hover:-translate-y-1 hover:border-[var(--border-strong)]"
              >
                <div>
                  <div className="mb-4 flex items-center justify-between">
                    <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--accent-primary)] transition group-hover:scale-105">
                      <Icon className="h-5 w-5" />
                    </span>
                    <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/80 px-2.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]">
                      {item.badge}
                    </span>
                  </div>
                  <h3 className="font-display text-base font-semibold text-[var(--text-primary)]">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-muted)]">
                    {item.desc}
                  </p>
                </div>
                <span className="mt-4 inline-flex items-center text-[11px] font-medium text-[var(--accent-primary)] opacity-80 transition group-hover:opacity-100">
                  Explore module →
                </span>
              </Link>
            );
          })}
        </motion.div>

        <motion.div style={{ x: row2X }} className="flex gap-4 px-4 overflow-x-auto pb-2 md:overflow-visible md:justify-center">
          {secondRow.map((item) => {
            const Icon = item.icon;
            return (
              <Link
                key={item.title}
                href={item.href}
                className="surface-card group relative flex w-[260px] shrink-0 flex-col justify-between rounded-2xl p-5 transition duration-300 hover:-translate-y-1 hover:border-[var(--border-strong)]"
              >
                <div>
                  <div className="mb-4 flex items-center justify-between">
                    <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--accent-secondary)] transition group-hover:scale-105">
                      <Icon className="h-5 w-5" />
                    </span>
                    <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/80 px-2.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]">
                      {item.badge}
                    </span>
                  </div>
                  <h3 className="font-display text-base font-semibold text-[var(--text-primary)]">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-muted)]">
                    {item.desc}
                  </p>
                </div>
                <span className="mt-4 inline-flex items-center text-[11px] font-medium text-[var(--accent-primary)] opacity-80 transition group-hover:opacity-100">
                  Explore module →
                </span>
              </Link>
            );
          })}
        </motion.div>
      </div>
    </section>
  );
}
