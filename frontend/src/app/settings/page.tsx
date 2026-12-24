"use client";

import { useEffect, useState } from "react";
import { Check, Monitor, RotateCcw, Trash2, Wifi, WifiOff } from "lucide-react";
import { THEME_LIST } from "@/lib/themes";
import { usePreferences } from "@/providers/preferences-provider";
import { api } from "@/lib/api";
import type { HealthResponse } from "@/types/api";

function ToggleSwitch({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: () => void;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={onChange}
      className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full border transition-colors ${
        checked
          ? "border-[var(--accent-primary)] bg-[var(--accent-primary)]"
          : "border-[var(--border-strong)] bg-[var(--bg-elevated)]"
      }`}
    >
      <span
        className={`inline-block h-4 w-4 transform rounded-full transition-transform ${
          checked
            ? "translate-x-5.5 bg-[var(--accent-fg)]"
            : "translate-x-1 bg-[var(--text-muted)]"
        }`}
      />
    </button>
  );
}

export default function SettingsPage() {
  const {
    theme,
    followSystem,
    animationsEnabled,
    advanced3DEnabled,
    reducedMotion,
    searchHistory,
    qaHistory,
    setTheme,
    setFollowSystem,
    setAnimationsEnabled,
    setAdvanced3DEnabled,
    setReducedMotion,
    clearSearchHistory,
    clearQaHistory,
    resetPreferences,
  } = usePreferences();

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        setOffline(false);
      })
      .catch(() => setOffline(true));
  }, []);

  return (
    <div className="mx-auto max-w-[920px] px-5 py-10 sm:px-8 space-y-12">
      <header>
        <h1 className="font-display text-3xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-4xl">
          Settings
        </h1>
        <p className="mt-2 text-sm text-[var(--text-muted)]">
          Choose one of five curated palettes, motion preferences, and inspect local backend
          status. Changes save automatically in your browser.
        </p>
      </header>

      {/* Appearance */}
      <section className="space-y-5">
        <div className="border-b border-[var(--border-subtle)] pb-2.5">
          <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
            Appearance
          </h2>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {THEME_LIST.map((t) => {
            const active = !followSystem && theme === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setTheme(t.id)}
                className={`group overflow-hidden rounded-2xl border text-left transition ${
                  active
                    ? "border-[var(--accent-primary)] ring-1 ring-[var(--accent-primary)]"
                    : "border-[var(--border-subtle)] hover:border-[var(--border-strong)]"
                }`}
              >
                {/* Miniature UI Preview */}
                <div
                  className="p-3.5"
                  style={{ backgroundColor: t.preview.bg, color: t.preview.text }}
                >
                  <div className="flex items-center justify-between mb-3">
                    <div className="flex items-center gap-1.5">
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: t.preview.accent }}
                      />
                      <span
                        className="h-1.5 w-10 rounded-full opacity-80"
                        style={{ backgroundColor: t.preview.text }}
                      />
                    </div>
                    {active && (
                      <span
                        className="flex h-4 w-4 items-center justify-center rounded-full"
                        style={{
                          backgroundColor: t.preview.accent,
                          color: t.accentFg,
                        }}
                      >
                        <Check className="h-2.5 w-2.5" />
                      </span>
                    )}
                  </div>
                  <div
                    className="rounded-lg p-2.5 space-y-1.5"
                    style={{ backgroundColor: t.preview.surface }}
                  >
                    <div
                      className="h-1.5 w-3/4 rounded-full opacity-90"
                      style={{ backgroundColor: t.preview.text }}
                    />
                    <div
                      className="h-1.5 w-1/2 rounded-full opacity-45"
                      style={{ backgroundColor: t.preview.text }}
                    />
                  </div>
                </div>

                {/* Exact Swatches + Meta */}
                <div className="bg-[var(--bg-surface)]/55 px-3.5 py-3">
                  <p className="text-sm font-medium text-[var(--text-primary)]">{t.name}</p>
                  <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">{t.tagline}</p>
                  <div className="mt-2.5 flex items-center gap-1.5">
                    {t.swatches.map((hex) => (
                      <span key={hex} className="inline-flex items-center gap-1" title={hex}>
                        <span
                          className="h-3 w-3 rounded-sm border border-black/15"
                          style={{ backgroundColor: hex }}
                        />
                      </span>
                    ))}
                    <span className="ml-auto font-mono text-[10px] text-[var(--text-muted)]">
                      {t.swatches[2]}
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        <div className="flex items-center justify-between gap-4 border-t border-[var(--border-subtle)] pt-4">
          <div className="flex items-center gap-3">
            <Monitor className="h-4 w-4 text-[var(--text-muted)]" />
            <div>
              <p className="text-sm font-medium text-[var(--text-primary)]">
                Match system appearance
              </p>
              <p className="text-xs text-[var(--text-muted)]">
                Maps dark mode to Violet Studio and light mode to Arctic Glass.
              </p>
            </div>
          </div>
          <ToggleSwitch
            checked={followSystem}
            onChange={() => setFollowSystem(!followSystem)}
            label="Match system appearance"
          />
        </div>
      </section>

      {/* Motion and Accessibility */}
      <section>
        <div className="border-b border-[var(--border-subtle)] pb-2.5">
          <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
            Motion and accessibility
          </h2>
        </div>

        <div className="divide-y divide-[var(--border-subtle)]">
          {[
            {
              label: "Interface animations",
              desc: "Smooth entrance transitions and subtle reveals.",
              value: animationsEnabled,
              onToggle: () => setAnimationsEnabled(!animationsEnabled),
            },
            {
              label: "3D & WebGL scenes",
              desc: "Interactive Knowledge Core and 3D Knowledge Galaxy.",
              value: advanced3DEnabled,
              onToggle: () => setAdvanced3DEnabled(!advanced3DEnabled),
            },
            {
              label: "Reduced motion",
              desc: "Minimize transitions for accessibility or lower GPU load.",
              value: reducedMotion,
              onToggle: () => setReducedMotion(!reducedMotion),
            },
          ].map((item) => (
            <div
              key={item.label}
              className="flex items-center justify-between gap-4 py-4"
            >
              <div>
                <p className="text-sm font-medium text-[var(--text-primary)]">{item.label}</p>
                <p className="text-xs text-[var(--text-muted)]">{item.desc}</p>
              </div>
              <ToggleSwitch
                checked={item.value}
                onChange={item.onToggle}
                label={item.label}
              />
            </div>
          ))}
        </div>
      </section>

      {/* Local Data & Backend Status */}
      <section className="grid grid-cols-1 gap-10 sm:grid-cols-2">
        <div>
          <div className="border-b border-[var(--border-subtle)] pb-2.5">
            <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
              Local browser data
            </h2>
          </div>
          <div className="divide-y divide-[var(--border-subtle)]">
            <button
              type="button"
              onClick={clearSearchHistory}
              className="flex w-full items-center justify-between py-3.5 text-sm text-[var(--text-primary)] transition hover:text-[var(--accent-primary)]"
            >
              <span>Clear search history ({searchHistory.length})</span>
              <Trash2 className="h-4 w-4 text-[var(--text-muted)]" />
            </button>
            <button
              type="button"
              onClick={clearQaHistory}
              className="flex w-full items-center justify-between py-3.5 text-sm text-[var(--text-primary)] transition hover:text-[var(--accent-primary)]"
            >
              <span>Clear question history ({qaHistory.length})</span>
              <Trash2 className="h-4 w-4 text-[var(--text-muted)]" />
            </button>
            <button
              type="button"
              onClick={resetPreferences}
              className="flex w-full items-center justify-between py-3.5 text-sm text-[var(--text-muted)] transition hover:text-[var(--text-primary)]"
            >
              <span>Reset all preferences</span>
              <RotateCcw className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div>
          <div className="border-b border-[var(--border-subtle)] pb-2.5">
            <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
              Backend connection
            </h2>
          </div>
          <div className="pt-4 text-sm">
            {offline ? (
              <p className="inline-flex items-center gap-2 text-[var(--error)]">
                <WifiOff className="h-4 w-4" />
                Offline — start FastAPI on 127.0.0.1:8000
              </p>
            ) : health ? (
              <dl className="space-y-2.5 text-xs">
                <div className="flex items-center justify-between">
                  <dt className="text-[var(--text-muted)]">Status</dt>
                  <dd className="inline-flex items-center gap-1.5 font-medium text-[var(--text-primary)]">
                    <Wifi className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
                    Connected
                  </dd>
                </div>
                <div className="flex items-center justify-between">
                  <dt className="text-[var(--text-muted)]">Indexed documents</dt>
                  <dd className="font-mono text-[var(--text-primary)]">
                    {health.indexed_documents}
                  </dd>
                </div>
                <div className="flex items-center justify-between">
                  <dt className="text-[var(--text-muted)]">Model version</dt>
                  <dd className="font-mono text-[var(--text-primary)]">
                    {health.model_version}
                  </dd>
                </div>
                <div className="flex items-center justify-between">
                  <dt className="text-[var(--text-muted)]">Production model</dt>
                  <dd className="font-mono text-[var(--text-primary)]">
                    {health.model_available ? "Loaded" : "Unavailable"}
                  </dd>
                </div>
              </dl>
            ) : (
              <p className="text-xs text-[var(--text-muted)]">Checking connection...</p>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
