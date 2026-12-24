"use client";

import { cn } from "@/lib/utils";

export function HaystackLogo({
  className,
  showText = true,
}: {
  className?: string;
  showText?: boolean;
}) {
  return (
    <span className={cn("inline-flex items-center gap-2.5 select-none", className)}>
      <svg
        width="26"
        height="26"
        viewBox="0 0 64 64"
        fill="none"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect
          x="2"
          y="2"
          width="60"
          height="60"
          rx="16"
          fill="var(--bg-surface)"
          stroke="var(--border-subtle)"
          strokeWidth="2"
        />
        <path d="M32 14 50 23 32 32 14 23 32 14Z" fill="var(--accent-primary)" />
        <path
          d="M14 32 32 41 50 32"
          stroke="var(--text-primary)"
          strokeOpacity="0.88"
          strokeWidth="3.4"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path
          d="M14 40.5 32 49.5 50 40.5"
          stroke="var(--accent-primary)"
          strokeOpacity="0.72"
          strokeWidth="3.4"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
      {showText && (
        <span className="font-display text-sm font-semibold tracking-tight text-[var(--text-primary)]">
          Haystack
        </span>
      )}
    </span>
  );
}
