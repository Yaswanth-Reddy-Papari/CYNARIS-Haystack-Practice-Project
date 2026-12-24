"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { Settings, Wifi, WifiOff } from "lucide-react";
import { api } from "@/lib/api";
import type { HealthResponse } from "@/types/api";
import { HaystackLogo } from "@/components/layout/haystack-logo";
import { ThemeSwitcher } from "@/components/themes/theme-switcher";

export function TopHeader() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let mounted = true;
    api
      .health()
      .then((h) => {
        if (mounted) {
          setHealth(h);
          setOffline(false);
        }
      })
      .catch(() => {
        if (mounted) {
          setHealth(null);
          setOffline(true);
        }
      });
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <header className="sticky top-0 z-40 px-4 pt-3 sm:px-6">
      <div className="surface-glass mx-auto flex h-14 max-w-7xl items-center justify-between rounded-full px-4 sm:px-5">
        <Link
          href="/"
          className="rounded-full transition-transform hover:scale-[1.02] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]"
        >
          <HaystackLogo />
        </Link>

        <div className="flex items-center gap-2 sm:gap-3">
          <div
            className="hidden items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/70 px-3 py-1 text-[11px] font-medium backdrop-blur-md md:flex"
            title={
              offline
                ? "FastAPI backend unreachable at 127.0.0.1:8000"
                : health
                ? `Connected: ${health.indexed_documents} indexed docs, model v${health.model_version}`
                : "Checking backend status..."
            }
          >
            {offline ? (
              <>
                <WifiOff className="h-3 w-3 text-[var(--error)]" />
                <span className="text-[var(--error)]">API Offline</span>
              </>
            ) : health ? (
              <>
                <span className="relative flex h-2 w-2">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[var(--status-ok)] opacity-60" />
                  <span className="relative inline-flex h-2 w-2 rounded-full bg-[var(--status-ok)]" />
                </span>
                <span className="text-[var(--text-muted)]">
                  Live •{" "}
                  <span className="font-mono text-[var(--text-primary)]">
                    {health.indexed_documents}
                  </span>{" "}
                  docs
                </span>
              </>
            ) : (
              <>
                <Wifi className="h-3 w-3 animate-pulse text-[var(--warning)]" />
                <span className="text-[var(--text-muted)]">Connecting</span>
              </>
            )}
          </div>

          <ThemeSwitcher />

          <motion.div whileHover={{ rotate: 28, scale: 1.06 }} whileTap={{ scale: 0.94 }}>
            <Link
              href="/settings"
              aria-label="Open settings"
              className="surface-glass inline-flex h-9 w-9 items-center justify-center rounded-full text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]"
            >
              <Settings className="h-4 w-4" />
            </Link>
          </motion.div>
        </div>
      </div>
    </header>
  );
}
