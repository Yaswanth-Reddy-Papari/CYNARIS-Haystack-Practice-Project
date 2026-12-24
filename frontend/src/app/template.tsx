"use client";

import { motion } from "motion/react";
import { usePreferences } from "@/providers/preferences-provider";

/**
 * Global smooth route transition wrapper for all Next.js App Router pages.
 * Next.js re-mounts template.tsx on every route change, delivering crisp
 * fade + vertical lift entry transitions without losing provider state.
 */
export default function Template({ children }: { children: React.ReactNode }) {
  const { animationsEnabled, reducedMotion } = usePreferences();
  const shouldAnimate = animationsEnabled && !reducedMotion;

  return (
    <motion.div
      initial={shouldAnimate ? { opacity: 0, y: 12 } : false}
      animate={{ opacity: 1, y: 0 }}
      transition={
        shouldAnimate
          ? { duration: 0.34, ease: [0.22, 1, 0.36, 1] }
          : { duration: 0 }
      }
      className="will-change-transform"
    >
      {children}
    </motion.div>
  );
}
