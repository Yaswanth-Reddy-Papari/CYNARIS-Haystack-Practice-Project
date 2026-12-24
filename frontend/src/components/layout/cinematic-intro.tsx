"use client";

import { useEffect } from "react";
import { AnimatePresence, motion } from "motion/react";
import { X } from "lucide-react";
import { usePreferences } from "@/providers/preferences-provider";

/**
 * Brief, skippable, replayable layered cinematic introduction inspired by
 * poster-style depth reveals — strictly original geometric Haystack artwork.
 * Never blocks interaction permanently.
 */
export function CinematicIntro({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const { animationsEnabled } = usePreferences();

  useEffect(() => {
    if (!open) return;
    const t = setTimeout(onClose, animationsEnabled ? 2600 : 800);
    return () => clearTimeout(t);
  }, [open, onClose, animationsEnabled]);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.4 }}
          className="fixed inset-0 z-[70] flex flex-col items-center justify-center overflow-hidden bg-[var(--bg-primary)]/95 backdrop-blur-xl"
          role="dialog"
          aria-modal="true"
          aria-label="Haystack cinematic introduction"
        >
          {/* Layered depth background rings */}
          <motion.div
            initial={{ scale: 0.65, opacity: 0 }}
            animate={{ scale: 1.15, opacity: 0.5 }}
            exit={{ scale: 1.4, opacity: 0 }}
            transition={{ duration: 2.0, ease: "easeOut" }}
            className="pointer-events-none absolute h-[420px] w-[420px] rounded-full border border-[var(--accent-primary)]/40"
            style={{ boxShadow: "0 0 120px var(--glow-soft)" }}
          />
          <motion.div
            initial={{ scale: 0.4, opacity: 0, rotate: -15 }}
            animate={{ scale: 1, opacity: 0.6, rotate: 20 }}
            exit={{ scale: 1.3, opacity: 0 }}
            transition={{ duration: 2.2, ease: "easeOut" }}
            className="pointer-events-none absolute h-[280px] w-[280px] rounded-[40px] border border-[var(--accent-secondary)]/45"
          />

          {/* Floating document layers */}
          <motion.div
            initial={{ y: 40, opacity: 0, rotateZ: -8 }}
            animate={{ y: -8, opacity: 1, rotateZ: 0 }}
            transition={{ duration: 0.85, ease: "easeOut" }}
            className="relative z-10 flex flex-col items-center text-center px-6"
          >
            <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] shadow-[0_0_40px_var(--glow-soft)]">
              <svg width="36" height="36" viewBox="0 0 64 64" fill="none" aria-hidden="true">
                <path d="M32 12 52 22 32 32 12 22 32 12Z" fill="var(--accent-primary)" />
                <path d="M12 32 32 42 52 32" stroke="var(--accent-primary)" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" />
                <path d="M12 42 32 52 52 42" stroke="var(--accent-secondary)" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </div>
            <motion.p
              initial={{ opacity: 0, letterSpacing: "0.5em" }}
              animate={{ opacity: 1, letterSpacing: "0.28em" }}
              transition={{ duration: 0.9, delay: 0.15 }}
              className="font-mono text-xs font-semibold uppercase text-[var(--accent-primary)]"
            >
              Knowledge Intelligence Platform
            </motion.p>
            <motion.h1
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.75, delay: 0.3 }}
              className="mt-3 font-display text-5xl font-bold tracking-tight sm:text-7xl"
            >
              <span className="accent-text">HAYSTACK</span>
            </motion.h1>
            <motion.p
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.7, delay: 0.55 }}
              className="mt-3 max-w-md text-sm text-[var(--text-muted)]"
            >
              Find clarity in complexity. Powered by Haystack BM25 & ML relevance ranking.
            </motion.p>
          </motion.div>

          <button
            type="button"
            onClick={onClose}
            className="surface-glass absolute right-6 top-6 inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--border-strong)]"
          >
            Skip Intro <X className="h-3.5 w-3.5" />
          </button>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
