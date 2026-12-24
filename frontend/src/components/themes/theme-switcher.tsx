"use client";

import { useState, useRef, useEffect } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Palette, Check, Monitor } from "lucide-react";
import { THEME_LIST } from "@/lib/themes";
import { usePreferences } from "@/providers/preferences-provider";
import { cn } from "@/lib/utils";

export function ThemeSwitcher() {
  const { theme, themeMeta, followSystem, setTheme, setFollowSystem } = usePreferences();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKey);
    };
  }, []);

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-label="Switch visual theme"
        aria-expanded={open}
        className="surface-glass inline-flex h-9 items-center gap-2 rounded-full px-3 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--border-strong)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]"
      >
        <Palette className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
        <span className="hidden sm:inline">
          {followSystem ? "System" : themeMeta.name}
        </span>
        <span
          className="h-2.5 w-2.5 rounded-full border border-white/25"
          style={{ backgroundColor: themeMeta.swatches[2] }}
          aria-hidden="true"
        />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            role="menu"
            initial={{ opacity: 0, y: 8, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 6, scale: 0.97 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            className="surface-glass absolute right-0 mt-2.5 w-64 rounded-2xl p-2 shadow-2xl z-50"
          >
            <p className="px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-widest text-[var(--text-muted)]">
              Select Theme (5)
            </p>
            <div className="space-y-1">
              {THEME_LIST.map((t) => {
                const active = !followSystem && theme === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setTheme(t.id);
                      setOpen(false);
                    }}
                    className={cn(
                      "flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left transition",
                      active
                        ? "bg-[var(--bg-selected)] ring-1 ring-[var(--border-strong)]"
                        : "hover:bg-[var(--bg-hover)]"
                    )}
                  >
                    <span className="flex shrink-0 overflow-hidden rounded-md border border-white/15">
                      {t.swatches.map((hex) => (
                        <span
                          key={hex}
                          className="h-5 w-2.5"
                          style={{ backgroundColor: hex }}
                        />
                      ))}
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-xs font-semibold text-[var(--text-primary)]">
                        {t.name}
                      </span>
                      <span className="block truncate text-[10px] text-[var(--text-muted)]">
                        {t.tagline}
                      </span>
                    </span>
                    {active && (
                      <Check className="h-3.5 w-3.5 shrink-0 text-[var(--accent-primary)]" />
                    )}
                  </button>
                );
              })}
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setFollowSystem(true);
                  setOpen(false);
                }}
                className={cn(
                  "flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left transition border-t border-[var(--border-subtle)] mt-1 pt-2.5",
                  followSystem ? "bg-[var(--bg-selected)]" : "hover:bg-[var(--bg-hover)]"
                )}
              >
                <Monitor className="h-4 w-4 text-[var(--accent-primary)] ml-1" />
                <span className="flex-1 text-xs font-medium text-[var(--text-primary)]">
                  Match System Appearance
                </span>
                {followSystem && (
                  <Check className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
                )}
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
