"use client";

import dynamic from "next/dynamic";
import { useEffect, useMemo, useState } from "react";
import { motion } from "motion/react";
import { RotateCcw, Search, Box, Layers } from "lucide-react";
import { api } from "@/lib/api";
import type { KnowledgeGraphNode, KnowledgeGraphResponse } from "@/types/api";
import { usePreferences } from "@/providers/preferences-provider";

const GalaxyScene = dynamic(
  () => import("@/components/three/galaxy-scene").then((m) => m.GalaxyScene),
  { ssr: false }
);

export default function GalaxyPage() {
  const { themeMeta, animationsEnabled, advanced3DEnabled } = usePreferences();
  const [graph, setGraph] = useState<KnowledgeGraphResponse | null>(null);
  const [category, setCategory] = useState("All categories");
  const [filterText, setFilterText] = useState("");
  const [selected, setSelected] = useState<KnowledgeGraphNode | null>(null);
  const [fallback2D, setFallback2D] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .knowledgeGraph(260)
      .then((g) => {
        setGraph(g);
        setSelected(g.nodes.find((n) => n.id === "DOC_091") ?? g.nodes[0] ?? null);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load knowledge graph."));
  }, []);

  const highlightIds = useMemo(() => {
    if (!graph || !filterText.trim()) return new Set<string>();
    const needle = filterText.trim().toLowerCase();
    return new Set(
      graph.nodes
        .filter(
          (n) =>
            n.title.toLowerCase().includes(needle) ||
            n.id.toLowerCase().includes(needle) ||
            n.keywords.some((k) => k.includes(needle))
        )
        .map((n) => n.id)
    );
  }, [graph, filterText]);

  const use2D = fallback2D || !advanced3DEnabled;

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6">
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[var(--accent-primary)]">
            Interactive 3D Explorer
          </p>
          <h1 className="mt-1 font-display text-3xl font-bold tracking-tight text-[var(--text-primary)] sm:text-4xl">
            Knowledge Galaxy
          </h1>
          <p className="mt-1 max-w-2xl text-xs text-[var(--text-muted)] sm:text-sm">
            Spatial clustering of all{" "}
            <strong className="text-[var(--text-primary)]">{graph?.node_count ?? 180}</strong>{" "}
            documents and{" "}
            <strong className="text-[var(--text-primary)]">{graph?.edge_count ?? 0}</strong>{" "}
            shared-keyword edges.{" "}
            <span className="text-[var(--warning)]">
              Positions reflect category clusters — NOT semantic neural embeddings.
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setFallback2D((v) => !v)}
            className="surface-glass inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--border-strong)]"
          >
            {use2D ? (
              <Box className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
            ) : (
              <Layers className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
            )}
            {use2D ? "Switch to 3D" : "2D Fallback"}
          </button>
          {!use2D && (
            <button
              type="button"
              onClick={() => setResetSignal((s) => s + 1)}
              className="surface-glass inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--border-strong)]"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset Camera
            </button>
          )}
        </div>
      </div>

      {/* Controls */}
      <div className="surface-glass mb-4 flex flex-col gap-3 rounded-2xl p-3 sm:flex-row sm:items-center">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder="Highlight matching document nodes (e.g., bm25, fastapi, scaler)..."
            className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-input)] py-2 pl-9 pr-3 text-xs text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none"
          />
        </div>
        <select
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-xs text-[var(--text-primary)]"
        >
          <option value="All categories">All categories</option>
          {(graph?.categories ?? []).map((c) => (
            <option key={c.name} value={c.name}>
              {c.name} ({c.count})
            </option>
          ))}
        </select>
      </div>

      {error && (
        <div className="surface-card rounded-2xl border-[var(--error)]/40 p-5 text-xs text-[var(--error)]">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="surface-card relative h-[500px] overflow-hidden rounded-3xl lg:col-span-8">
          {!graph ? (
            <div className="flex h-full items-center justify-center text-xs text-[var(--text-muted)]">
              Loading knowledge galaxy...
            </div>
          ) : use2D ? (
            <div className="h-full overflow-y-auto p-4">
              <p className="mb-3 text-[11px] text-[var(--text-muted)]">
                Accessible 2D Cluster View (category-based grouping)
              </p>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {graph.nodes
                  .filter((n) => category === "All categories" || n.category === category)
                  .filter((n) => highlightIds.size === 0 || highlightIds.has(n.id))
                  .map((n) => (
                    <button
                      key={n.id}
                      type="button"
                      onClick={() => setSelected(n)}
                      className={`rounded-xl border p-2.5 text-left text-xs transition ${
                        selected?.id === n.id
                          ? "border-[var(--accent-primary)] bg-[var(--bg-selected)]"
                          : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 hover:border-[var(--border-strong)]"
                      }`}
                    >
                      <span className="font-mono text-[10px] text-[var(--accent-primary)]">
                        {n.id}
                      </span>
                      <span className="block truncate font-medium text-[var(--text-primary)]">
                        {n.title}
                      </span>
                      <span className="text-[10px] text-[var(--text-muted)]">{n.category}</span>
                    </button>
                  ))}
              </div>
            </div>
          ) : (
            <GalaxyScene
              graph={graph}
              palette={themeMeta.nodePalette}
              accent={themeMeta.accent}
              activeCategory={category}
              highlightIds={highlightIds}
              selectedId={selected?.id ?? null}
              onSelect={setSelected}
              animate={animationsEnabled}
              resetSignal={resetSignal}
            />
          )}
        </div>

        {/* Selected node details & bright legend */}
        <div className="space-y-4 lg:col-span-4">
          <div className="surface-glass rounded-2xl p-5">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--accent-primary)]">
              Selected Document
            </h2>
            {selected ? (
              <motion.div
                key={selected.id}
                initial={animationsEnabled ? { opacity: 0, y: 6 } : false}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.2 }}
                className="mt-3"
              >
                <span className="font-mono text-[11px] text-[var(--text-muted)]">
                  {selected.id} • {selected.category}
                </span>
                <h3 className="mt-1 font-display text-base font-bold text-[var(--text-primary)]">
                  {selected.title}
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[var(--text-muted)]">
                  {selected.excerpt}…
                </p>
                <div className="mt-3 flex flex-wrap gap-1">
                  {selected.keywords.map((kw) => (
                    <span
                      key={kw}
                      className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 font-mono text-[10px] text-[var(--text-muted)]"
                    >
                      {kw}
                    </span>
                  ))}
                </div>
              </motion.div>
            ) : (
              <p className="mt-2 text-xs text-[var(--text-muted)]">
                Click any node in the galaxy to inspect its document.
              </p>
            )}
          </div>

          <div className="surface-card rounded-2xl p-4">
            <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-primary)]">
              Category Legend (12 Clusters)
            </h3>
            <div className="grid grid-cols-2 gap-1.5">
              {(graph?.categories ?? []).map((c, idx) => (
                <button
                  key={c.name}
                  type="button"
                  onClick={() => setCategory(category === c.name ? "All categories" : c.name)}
                  className={`flex items-center gap-1.5 rounded-lg px-2 py-1 text-left text-[10px] transition ${
                    category === c.name
                      ? "bg-[var(--bg-selected)] ring-1 ring-[var(--border-strong)]"
                      : "hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{
                      backgroundColor:
                        themeMeta.nodePalette[idx % themeMeta.nodePalette.length],
                    }}
                  />
                  <span className="truncate text-[var(--text-muted)]">{c.name}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
