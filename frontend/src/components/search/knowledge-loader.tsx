"use client";

import { cn } from "@/lib/utils";
import { ImageGenerationLoader } from "@/components/aceternity/image-generation-loader";
import { usePreferences } from "@/providers/preferences-provider";

/**
 * Adapts the official Aceternity ImageGenerationLoader into a truthful
 * document retrieval & analysis status loader (zero artificial delays).
 */
export function KnowledgeLoader({
  label = "Searching knowledge base and retrieving documents...",
  className,
}: {
  label?: string;
  className?: string;
}) {
  const { themeMeta } = usePreferences();

  return (
    <div
      role="status"
      aria-live="polite"
      className={cn(
        "surface-card relative flex h-36 w-full flex-col items-center justify-center overflow-hidden rounded-2xl px-6 text-center",
        className
      )}
    >
      <ImageGenerationLoader
        colors={[themeMeta.accent, themeMeta.accentSecondary]}
        cellSize={5}
        gap={3}
        duration={2400}
        overlayOpacity={0.08}
        effect="scale-wave"
      />
      <div className="relative z-10 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-primary)]/80 px-4 py-1.5 backdrop-blur-md">
        <span className="font-mono text-xs font-medium text-[var(--text-primary)]">
          {label}
        </span>
      </div>
    </div>
  );
}
