"use client";

import { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowLeft,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  Download,
  ExternalLink,
  FileText,
  Search,
} from "lucide-react";
import { api } from "@/lib/api";
import type { DocContentResponse, DocListItem } from "@/types/api";

const GROUP_ORDER = [
  "Getting Started",
  "Internship Reports",
  "Machine Learning & Evaluation",
  "Technical Documentation",
  "Submission & Viva",
];

interface TocItem {
  level: number;
  text: string;
  id: string;
}

function slugifyHeading(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-");
}

function extractToc(markdown: string): TocItem[] {
  const lines = markdown.split(/\r?\n/);
  const items: TocItem[] = [];
  let inFence = false;
  for (const line of lines) {
    if (line.trim().startsWith("```")) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const match = line.match(/^(#{1,3})\s+(.+?)\s*#*\s*$/);
    if (match) {
      const level = match[1].length;
      const text = match[2].replace(/`/g, "").replace(/\*\*/g, "").trim();
      items.push({ level, text, id: slugifyHeading(text) });
    }
  }
  return items;
}

export default function DocumentationPage() {
  const [list, setList] = useState<DocListItem[]>([]);
  const [query, setQuery] = useState("");
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [activeSlug, setActiveSlug] = useState<string | null>(null);
  const [doc, setDoc] = useState<DocContentResponse | null>(null);
  const [loadingDoc, setLoadingDoc] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    api
      .docsList()
      .then((res) => setList(res.items))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load docs list."));
  }, []);

  useEffect(() => {
    if (!activeSlug) return;
    const frame = requestAnimationFrame(() => {
      setLoadingDoc(true);
      setError(null);
      setProgress(0);
    });
    api
      .docContent(activeSlug)
      .then((res) => {
        setDoc(res);
        setLoadingDoc(false);
        window.scrollTo({ top: 0, behavior: "smooth" });
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load document.");
        setLoadingDoc(false);
      });
    return () => cancelAnimationFrame(frame);
  }, [activeSlug]);

  useEffect(() => {
    if (!activeSlug) return;
    const onScroll = () => {
      const scrollTop = window.scrollY;
      const docHeight = Math.max(
        document.documentElement.scrollHeight - window.innerHeight,
        1
      );
      setProgress(Math.min(100, Math.max(0, (scrollTop / docHeight) * 100)));
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [activeSlug]);

  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? list.filter(
          (i) =>
            i.title.toLowerCase().includes(q) ||
            (i.description ?? "").toLowerCase().includes(q) ||
            i.group.toLowerCase().includes(q)
        )
      : list;

    const map = new Map<string, DocListItem[]>();
    for (const g of GROUP_ORDER) map.set(g, []);
    for (const item of filtered) {
      const arr = map.get(item.group) ?? [];
      arr.push(item);
      map.set(item.group, arr);
    }
    return Array.from(map.entries()).filter(([, items]) => items.length > 0);
  }, [list, query]);

  const toc = useMemo(() => (doc ? extractToc(doc.content) : []), [doc]);

  const handleCopy = async () => {
    if (!doc) return;
    await navigator.clipboard.writeText(doc.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    if (!doc) return;
    const blob = new Blob([doc.content], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${doc.slug}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  /* DEDICATED READER VIEW */
  if (activeSlug) {
    return (
      <div className="mx-auto max-w-[1280px] px-5 py-8 sm:px-8">
        {/* Reading progress bar */}
        <div
          aria-hidden="true"
          className="fixed inset-x-0 top-0 z-50 h-0.5 bg-transparent"
        >
          <div
            className="h-full bg-[var(--accent-primary)] transition-[width] duration-75"
            style={{ width: `${progress}%` }}
          />
        </div>

        {/* Reader toolbar */}
        <div className="mb-8 flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-4">
          <button
            type="button"
            onClick={() => {
              setActiveSlug(null);
              setDoc(null);
            }}
            className="inline-flex items-center gap-1.5 text-sm font-medium text-[var(--text-muted)] transition hover:text-[var(--text-primary)]"
          >
            <ArrowLeft className="h-4 w-4" />
            Back to Documentation
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              disabled={!doc}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] px-3 py-1.5 text-xs text-[var(--text-primary)] transition hover:border-[var(--border-strong)] disabled:opacity-50"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-[var(--accent-primary)]" /> : <Copy className="h-3.5 w-3.5" />}
              {copied ? "Copied" : "Copy"}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              disabled={!doc}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] px-3 py-1.5 text-xs text-[var(--text-primary)] transition hover:border-[var(--border-strong)] disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" />
              Download .md
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12">
          {/* Focused Markdown Reading Column */}
          <article className="lg:col-span-9 max-w-[760px]">
            {loadingDoc ? (
              <p className="py-12 text-sm text-[var(--text-muted)]">Loading document...</p>
            ) : error ? (
              <p className="py-12 text-sm text-[var(--error)]">{error}</p>
            ) : doc ? (
              <>
                <p className="mb-3 text-xs font-medium text-[var(--accent-primary)]">
                  {doc.group}
                </p>
                <div className="doc-prose">
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm]}
                    components={{
                      h1: ({ children, ...props }) => {
                        const text = String(children);
                        return (
                          <h1 id={slugifyHeading(text)} {...props}>
                            {children}
                          </h1>
                        );
                      },
                      h2: ({ children, ...props }) => {
                        const text = String(children);
                        return (
                          <h2 id={slugifyHeading(text)} {...props}>
                            {children}
                          </h2>
                        );
                      },
                      h3: ({ children, ...props }) => {
                        const text = String(children);
                        return (
                          <h3 id={slugifyHeading(text)} {...props}>
                            {children}
                          </h3>
                        );
                      },
                      code: ({ className, children, ...props }) => {
                        if (className === "language-mermaid") {
                          return (
                            <div className="my-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/70 p-4">
                              <p className="mb-2 font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                                Diagram source (Mermaid)
                              </p>
                              <pre className="!m-0 !border-0 !bg-transparent !p-0 text-xs">
                                <code>{children}</code>
                              </pre>
                            </div>
                          );
                        }
                        return (
                          <code className={className} {...props}>
                            {children}
                          </code>
                        );
                      },
                    }}
                  >
                    {doc.content}
                  </ReactMarkdown>
                </div>
              </>
            ) : null}
          </article>

          {/* Minimal Table of Contents */}
          <aside className="hidden lg:block lg:col-span-3">
            {toc.length > 0 && (
              <nav className="sticky top-24 max-h-[75vh] overflow-y-auto border-l border-[var(--border-subtle)] pl-4">
                <p className="mb-3 text-[11px] font-medium text-[var(--text-muted)]">
                  On this page
                </p>
                <ul className="space-y-2 text-xs">
                  {toc.slice(0, 24).map((item, idx) => (
                    <li key={`${item.id}-${idx}`} style={{ paddingLeft: `${(item.level - 1) * 10}px` }}>
                      <a
                        href={`#${item.id}`}
                        className="block leading-snug text-[var(--text-muted)] transition hover:text-[var(--text-primary)]"
                      >
                        {item.text}
                      </a>
                    </li>
                  ))}
                </ul>
              </nav>
            )}
          </aside>
        </div>
      </div>
    );
  }

  /* REPORT LIBRARY VIEW */
  return (
    <div className="mx-auto max-w-[1160px] px-5 py-10 sm:px-8">
      <header className="flex flex-wrap items-end justify-between gap-6">
        <div className="max-w-xl">
          <h1 className="font-display text-3xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-4xl">
            Documentation
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-[var(--text-muted)]">
            {list.length} project reports, guides, and evaluations served read-only from an
            allowlisted backend route.
          </p>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <a
            href="http://127.0.0.1:8000/docs"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-[var(--text-muted)] transition hover:text-[var(--accent-primary)]"
          >
            Swagger API <ExternalLink className="h-3 w-3" />
          </a>
          <span className="text-[var(--border-strong)]">·</span>
          <a
            href="https://github.com/Yaswanth-Reddy-Papari/CYNARIS-Haystack-Practice-Project"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-[var(--text-muted)] transition hover:text-[var(--accent-primary)]"
          >
            GitHub <ExternalLink className="h-3 w-3" />
          </a>
        </div>
      </header>

      {/* Search bar */}
      <div className="mt-8 relative max-w-md">
        <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter reports and guides..."
          aria-label="Filter documentation"
          className="w-full rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)]/50 py-2.5 pl-10 pr-4 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
        />
      </div>

      {error && <p className="mt-6 text-sm text-[var(--error)]">{error}</p>}

      {/* Grouped Category Lists */}
      <div className="mt-10 space-y-10">
        {grouped.map(([group, items]) => {
          const isCollapsed = Boolean(collapsed[group]) && !query.trim();
          return (
            <section key={group}>
              <button
                type="button"
                onClick={() =>
                  setCollapsed((prev) => ({ ...prev, [group]: !prev[group] }))
                }
                className="flex w-full items-center justify-between border-b border-[var(--border-subtle)] pb-2.5 text-left"
              >
                <span className="flex items-center gap-2.5 font-display text-base font-semibold text-[var(--text-primary)]">
                  <BookOpen className="h-4 w-4 text-[var(--accent-primary)]" />
                  {group}
                  <span className="font-mono text-xs font-normal text-[var(--text-muted)]">
                    {items.length}
                  </span>
                </span>
                <ChevronDown
                  className={`h-4 w-4 text-[var(--text-muted)] transition-transform ${
                    isCollapsed ? "-rotate-90" : ""
                  }`}
                />
              </button>

              {!isCollapsed && (
                <div className="grid grid-cols-1 gap-x-8 md:grid-cols-2 divide-y divide-[var(--border-subtle)]/50 md:divide-y-0">
                  {items.map((item) => (
                    <button
                      key={item.slug}
                      type="button"
                      onClick={() => setActiveSlug(item.slug)}
                      className="group flex items-start gap-3 py-4 text-left md:border-b md:border-[var(--border-subtle)]/50 transition"
                    >
                      <FileText className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-muted)] transition group-hover:text-[var(--accent-primary)]" />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-sm font-medium text-[var(--text-primary)] group-hover:text-[var(--accent-primary)] transition">
                            {item.title}
                          </span>
                          <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] opacity-0 transition group-hover:opacity-100" />
                        </div>
                        {item.description && (
                          <p className="mt-0.5 line-clamp-1 text-xs text-[var(--text-muted)]">
                            {item.description}
                          </p>
                        )}
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </section>
          );
        })}

        {grouped.length === 0 && list.length > 0 && (
          <p className="py-12 text-center text-sm text-[var(--text-muted)]">
            No documentation matches &ldquo;{query}&rdquo;.
          </p>
        )}
      </div>
    </div>
  );
}
