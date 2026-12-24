"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useEffect, useState } from "react";
import { ArrowRight, MessageSquareText, Play, ShieldCheck, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { DatasetStats, HealthResponse } from "@/types/api";
import { usePreferences } from "@/providers/preferences-provider";
import { TextGenerateEffect } from "@/components/aceternity/text-generate-effect";
import { HoverBorderGradient } from "@/components/aceternity/hover-border-gradient";
import { LiquidGlass } from "@/components/aceternity/liquid-glass";
import { HaystackParallaxShowcase } from "@/components/layout/parallax-showcase";
import { CinematicIntro } from "@/components/layout/cinematic-intro";

const BackgroundCubesGrid = dynamic(
  () =>
    import("@/components/aceternity/background-cubes-grid").then(
      (mod) => mod.BackgroundCubesGrid
    ),
  { ssr: false }
);

const KnowledgeCore3D = dynamic(
  () =>
    import("@/components/three/knowledge-core").then((mod) => mod.KnowledgeCore3D),
  { ssr: false }
);

const RaindropShader = dynamic(
  () =>
    import("@/components/aceternity/raindrop-shader").then(
      (mod) => mod.RaindropShader
    ),
  { ssr: false }
);

export default function HomePage() {
  const { themeMeta, animationsEnabled, advanced3DEnabled } = usePreferences();
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [showIntro, setShowIntro] = useState(false);

  useEffect(() => {
    api.datasetStats().then(setStats).catch(() => setStats(null));
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  const openReplay = () => setShowIntro(true);
  const closeIntro = () => setShowIntro(false);

  return (
    <div className="relative overflow-x-clip">
      <CinematicIntro open={showIntro} onClose={closeIntro} />

      {/* HERO SECTION — Restored interactive BackgroundCubesGrid + Clean Typography */}
      <section className="relative -mt-[4.25rem] flex min-h-[88vh] items-center overflow-hidden pt-24 pb-16">
        {advanced3DEnabled && (
          <div className="pointer-events-auto absolute inset-0 z-0 opacity-75">
            <BackgroundCubesGrid
              variant="isometric"
              cellSize={58}
              gap={0.08}
              topColor={themeMeta.cubeTop}
              leftColor={themeMeta.cubeLeft}
              rightColor={themeMeta.cubeRight}
              glowColor={themeMeta.glow}
              glow={0.95}
              amplitude={0.46}
              speed={0.58}
              idleRipples={animationsEnabled}
            />
          </div>
        )}
        {/* Gentle bottom fade only so the interactive cubes remain bright and alive */}
        <div
          className="pointer-events-none absolute inset-x-0 bottom-0 z-[1] h-40"
          style={{
            background: "linear-gradient(180deg, transparent 0%, var(--bg-primary) 100%)",
          }}
        />

        <div className="pointer-events-none relative z-10 mx-auto grid max-w-7xl grid-cols-1 items-center gap-10 px-4 sm:px-6 lg:grid-cols-12">
          <div className="pointer-events-auto lg:col-span-7">
            <div className="mb-5 inline-flex items-center">
              <LiquidGlass
                radius={999}
                scale={24}
                frost={0.65}
                tint={themeMeta.isLight ? 0.52 : 0.14}
                className="px-3.5 py-1.5"
                style={themeMeta.isLight ? undefined : { backgroundColor: "var(--bg-glass)", border: "1px solid var(--border-subtle)" }}
              >
                <span className="inline-flex items-center gap-2 text-[11px] font-medium text-[var(--text-primary)]">
                  <Sparkles className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
                  HAYSTACK • Knowledge Intelligence Platform
                </span>
              </LiquidGlass>
            </div>

            {/* Clean hero typography preserved + animated TextGenerateEffect */}
            <h1 className="font-display text-5xl font-bold leading-[1.05] tracking-tight text-[var(--text-primary)] sm:text-6xl lg:text-7xl">
              <TextGenerateEffect
                words="Knowledge, simplified."
                className="font-display"
                filter={animationsEnabled}
                duration={0.55}
              />
            </h1>

            <p className="mt-5 max-w-xl text-lg font-medium text-[var(--text-primary)]/90 sm:text-xl">
              Search documents. Discover insights. Find answers.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-3.5">
              <Link href="/search">
                <HoverBorderGradient
                  containerClassName="rounded-full"
                  className="inline-flex items-center gap-2 bg-[var(--bg-primary)] px-6 py-2.5 text-sm font-semibold text-[var(--text-primary)]"
                >
                  Start Exploring <ArrowRight className="h-4 w-4 text-[var(--accent-primary)]" />
                </HoverBorderGradient>
              </Link>

              <Link
                href="/ask"
                className="surface-glass inline-flex items-center gap-2 rounded-full px-5 py-2.5 text-sm font-medium text-[var(--text-primary)] transition hover:scale-[1.02] hover:border-[var(--border-strong)]"
              >
                <MessageSquareText className="h-4 w-4 text-[var(--accent-primary)]" />
                Ask Haystack
              </Link>

              <button
                type="button"
                onClick={openReplay}
                className="inline-flex items-center gap-1.5 rounded-full px-3 py-2 text-xs font-medium text-[var(--text-muted)] transition hover:text-[var(--text-primary)]"
              >
                <Play className="h-3.5 w-3.5" /> Play Intro
              </button>
            </div>

            {/* Live Verified Statistics Row */}
            <div className="mt-11 grid max-w-xl grid-cols-2 gap-3 sm:grid-cols-4">
              {[
                { label: "Documents", value: stats ? String(stats.total_documents) : "180" },
                { label: "Categories", value: stats ? String(stats.total_categories) : "12" },
                {
                  label: "Judged Pairs",
                  value: stats?.relevance_dataset?.total_pairs
                    ? String(stats.relevance_dataset.total_pairs)
                    : "360",
                },
                {
                  label: "API Status",
                  value: health?.status === "ok" ? "Online" : "Local",
                },
              ].map((stat) => (
                <div
                  key={stat.label}
                  className="surface-glass rounded-2xl px-3.5 py-3 transition hover:-translate-y-0.5 hover:border-[var(--border-strong)]"
                >
                  <p className="font-mono text-lg font-bold text-[var(--text-primary)]">
                    {stat.value}
                  </p>
                  <p className="text-[11px] text-[var(--text-muted)]">{stat.label}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="pointer-events-auto lg:col-span-5">
            <KnowledgeCore3D />
          </div>
        </div>
      </section>

      {/* RESTORED SCROLL-DRIVEN PARALLAX SHOWCASE */}
      <HaystackParallaxShowcase />

      {/* RESTORED SELECTIVE RAINDROP SHADER ATMOSPHERIC SECTION */}
      <section className="mx-auto max-w-7xl px-4 pb-16 sm:px-6">
        <div className="relative h-[300px] overflow-hidden rounded-3xl border border-[var(--border-subtle)] shadow-2xl sm:h-[340px]">
          {advanced3DEnabled ? (
            <RaindropShader
              src="/assets/knowledge-network-bg.svg"
              poster="/assets/knowledge-network-bg.svg"
              paused={!animationsEnabled}
              density={0.62}
              tintColor={themeMeta.tintRgb}
              tintAmount={0.28}
              frostBlur={20}
              className="h-full w-full"
            />
          ) : (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src="/assets/knowledge-network-bg.svg"
              alt="Abstract knowledge network backdrop"
              className="h-full w-full object-cover"
            />
          )}
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-[var(--bg-primary)]/42 p-6 text-center backdrop-blur-[2px]">
            <ShieldCheck className="mb-3 h-8 w-8 text-[var(--accent-primary)]" />
            <h2 className="font-display text-2xl font-bold text-[var(--text-primary)] sm:text-3xl">
              Built for honest, reproducible AI engineering.
            </h2>
            <p className="mt-2 max-w-xl text-sm text-[var(--text-muted)]">
              Every metric comes straight from verified evaluation artifacts. Pure BM25 leads on this synthetic corpus, while the packaged L1 Logistic Regression pipeline remains ready for ML scoring and comparison.
            </p>
            <div className="mt-6 flex flex-wrap justify-center gap-3">
              <Link
                href="/galaxy"
                className="surface-glass rounded-full px-5 py-2 text-xs font-semibold text-[var(--text-primary)] transition hover:scale-[1.03] hover:border-[var(--border-strong)]"
              >
                Open 3D Knowledge Galaxy
              </Link>
              <Link
                href="/analytics"
                className="surface-glass rounded-full px-5 py-2 text-xs font-semibold text-[var(--accent-primary)] transition hover:scale-[1.03] hover:border-[var(--border-strong)]"
              >
                View Model Analytics
              </Link>
            </div>
          </div>
        </div>
      </section>

      <footer className="mx-auto max-w-7xl border-t border-[var(--border-subtle)] px-4 py-8 text-center sm:px-6">
        <p className="text-xs text-[var(--text-muted)]">
          Developed by <strong className="text-[var(--text-primary)]">Yaswanth Reddy</strong> — CYNARIS AI/ML Internship Project •{" "}
          <Link href="/documentation" className="hover:text-[var(--accent-primary)] transition">
            Documentation
          </Link>{" "}
          •{" "}
          <a
            href="https://github.com/Yaswanth-Reddy-Papari/CYNARIS-Haystack-Practice-Project"
            target="_blank"
            rel="noreferrer"
            className="hover:text-[var(--accent-primary)] transition"
          >
            GitHub
          </a>
        </p>
      </footer>
    </div>
  );
}
