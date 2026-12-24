"use client";

import React, { createContext, useContext, useEffect, useState } from "react";
import {
  DEFAULT_THEME_ID,
  isValidThemeId,
  THEMES,
  type ThemeId,
  type ThemeMeta,
} from "@/lib/themes";

export interface SearchHistoryItem {
  query: string;
  mode: string;
  resultCount: number;
  timestamp: string;
}

export interface QaTurn {
  id: string;
  question: string;
  answered: boolean;
  answer: string;
  supporting_text: string | null;
  source_document_id: string | null;
  source_title: string | null;
  source_category: string | null;
  retrieval_mode: string;
  bm25_score: number | null;
  ml_relevance_score: number | null;
  sentence_match_score: number;
  qa_method: string;
  timestamp: string;
}

interface PreferencesContextValue {
  theme: ThemeId;
  followSystem: boolean;
  themeMeta: ThemeMeta;
  animationsEnabled: boolean;
  advanced3DEnabled: boolean;
  reducedMotion: boolean;
  searchHistory: SearchHistoryItem[];
  qaHistory: QaTurn[];
  setTheme: (theme: ThemeId) => void;
  setFollowSystem: (follow: boolean) => void;
  setAnimationsEnabled: (enabled: boolean) => void;
  setAdvanced3DEnabled: (enabled: boolean) => void;
  setReducedMotion: (enabled: boolean) => void;
  addSearchHistory: (item: Omit<SearchHistoryItem, "timestamp">) => void;
  clearSearchHistory: () => void;
  addQaTurn: (turn: Omit<QaTurn, "id" | "timestamp">) => void;
  clearQaHistory: () => void;
  resetPreferences: () => void;
}

const STORAGE_KEY = "haystack-preferences-v2";
const LEGACY_KEYS = ["haystack-preferences-v1"];
const THEME_KEY = "haystack-theme";
const SEARCH_KEY = "haystack-search-history-v1";
const QA_KEY = "haystack-qa-history-v1";

const PreferencesContext = createContext<PreferencesContextValue | null>(null);

function resolveSystemTheme(): ThemeId {
  if (typeof window === "undefined") return DEFAULT_THEME_ID;
  // Map system dark -> Violet Studio, system light -> Arctic Glass (no 6th theme).
  return window.matchMedia("(prefers-color-scheme: light)").matches
    ? "arctic-glass"
    : "violet-studio";
}

function readInitialPrefs() {
  if (typeof window === "undefined") {
    return {
      theme: DEFAULT_THEME_ID,
      followSystem: false,
      animationsEnabled: true,
      advanced3DEnabled: true,
      reducedMotion: false,
      searchHistory: [] as SearchHistoryItem[],
      qaHistory: [] as QaTurn[],
    };
  }
  let theme: ThemeId = DEFAULT_THEME_ID;
  let followSystem = false;
  let animationsEnabled = true;
  let advanced3DEnabled = true;
  let reducedMotion = false;
  let searchHistory: SearchHistoryItem[] = [];
  let qaHistory: QaTurn[] = [];

  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      theme = isValidThemeId(parsed.theme) ? parsed.theme : DEFAULT_THEME_ID;
      if (typeof parsed.followSystem === "boolean") followSystem = parsed.followSystem;
      if (typeof parsed.animationsEnabled === "boolean") animationsEnabled = parsed.animationsEnabled;
      if (typeof parsed.advanced3DEnabled === "boolean") advanced3DEnabled = parsed.advanced3DEnabled;
      if (typeof parsed.reducedMotion === "boolean") reducedMotion = parsed.reducedMotion;
    } else {
      // Safely migrate any obsolete stored theme preferences to Violet Studio.
      for (const legacyKey of LEGACY_KEYS) {
        if (localStorage.getItem(legacyKey)) {
          localStorage.removeItem(legacyKey);
        }
      }
      const savedTheme = localStorage.getItem(THEME_KEY);
      if (savedTheme && !isValidThemeId(savedTheme)) {
        localStorage.setItem(THEME_KEY, DEFAULT_THEME_ID);
      }
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        reducedMotion = true;
        animationsEnabled = false;
      }
    }
    const sh = localStorage.getItem(SEARCH_KEY);
    if (sh) searchHistory = JSON.parse(sh);
    const qh = localStorage.getItem(QA_KEY);
    if (qh) qaHistory = JSON.parse(qh);
  } catch {
    // Ignore storage issues cleanly.
  }

  return {
    theme,
    followSystem,
    animationsEnabled,
    advanced3DEnabled,
    reducedMotion,
    searchHistory,
    qaHistory,
  };
}

export function PreferencesProvider({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<ThemeId>(DEFAULT_THEME_ID);
  const [followSystem, setFollowSystemState] = useState(false);
  const [animationsEnabled, setAnimationsEnabled] = useState(true);
  const [advanced3DEnabled, setAdvanced3DEnabled] = useState(true);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [searchHistory, setSearchHistory] = useState<SearchHistoryItem[]>([]);
  const [qaHistory, setQaHistory] = useState<QaTurn[]>([]);
  const [hydrated, setHydrated] = useState(false);

  useEffect(() => {
    const id = requestAnimationFrame(() => {
      const init = readInitialPrefs();
      setThemeState(init.theme);
      setFollowSystemState(init.followSystem);
      setAnimationsEnabled(init.animationsEnabled);
      setAdvanced3DEnabled(init.advanced3DEnabled);
      setReducedMotion(init.reducedMotion);
      setSearchHistory(init.searchHistory);
      setQaHistory(init.qaHistory);
      setHydrated(true);
    });
    return () => cancelAnimationFrame(id);
  }, []);

  useEffect(() => {
    if (!hydrated) return;
    const effectiveTheme = followSystem ? resolveSystemTheme() : theme;
    document.documentElement.setAttribute("data-theme", effectiveTheme);
    document.documentElement.setAttribute(
      "data-reduced-motion",
      String(reducedMotion || !animationsEnabled)
    );
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          theme,
          followSystem,
          animationsEnabled,
          advanced3DEnabled,
          reducedMotion,
        })
      );
      localStorage.setItem(THEME_KEY, effectiveTheme);
    } catch {
      // Ignore quota errors.
    }
  }, [theme, followSystem, animationsEnabled, advanced3DEnabled, reducedMotion, hydrated]);

  useEffect(() => {
    if (!followSystem || typeof window === "undefined") return;
    const mq = window.matchMedia("(prefers-color-scheme: light)");
    const onChange = () => {
      document.documentElement.setAttribute("data-theme", resolveSystemTheme());
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [followSystem]);

  const effectiveThemeId = followSystem && hydrated ? resolveSystemTheme() : theme;

  const setTheme = (next: ThemeId) => {
    setFollowSystemState(false);
    setThemeState(isValidThemeId(next) ? next : DEFAULT_THEME_ID);
  };

  const setFollowSystem = (follow: boolean) => setFollowSystemState(follow);

  const addSearchHistory = (item: Omit<SearchHistoryItem, "timestamp">) => {
    setSearchHistory((prev) => {
      const next = [
        { ...item, timestamp: new Date().toISOString() },
        ...prev.filter((p) => !(p.query === item.query && p.mode === item.mode)),
      ].slice(0, 12);
      try {
        localStorage.setItem(SEARCH_KEY, JSON.stringify(next));
      } catch {
        // Ignore
      }
      return next;
    });
  };

  const clearSearchHistory = () => {
    setSearchHistory([]);
    try {
      localStorage.removeItem(SEARCH_KEY);
    } catch {
      // Ignore
    }
  };

  const addQaTurn = (turn: Omit<QaTurn, "id" | "timestamp">) => {
    setQaHistory((prev) => {
      const next = [
        ...prev,
        {
          ...turn,
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          timestamp: new Date().toISOString(),
        },
      ].slice(-25);
      try {
        localStorage.setItem(QA_KEY, JSON.stringify(next));
      } catch {
        // Ignore
      }
      return next;
    });
  };

  const clearQaHistory = () => {
    setQaHistory([]);
    try {
      localStorage.removeItem(QA_KEY);
    } catch {
      // Ignore
    }
  };

  const resetPreferences = () => {
    setThemeState(DEFAULT_THEME_ID);
    setFollowSystemState(false);
    setAnimationsEnabled(true);
    setAdvanced3DEnabled(true);
    setReducedMotion(false);
    try {
      localStorage.removeItem(STORAGE_KEY);
      localStorage.removeItem(THEME_KEY);
    } catch {
      // Ignore
    }
  };

  return (
    <PreferencesContext.Provider
      value={{
        theme: effectiveThemeId,
        followSystem,
        themeMeta: THEMES[effectiveThemeId],
        animationsEnabled: animationsEnabled && !reducedMotion,
        advanced3DEnabled,
        reducedMotion,
        searchHistory,
        qaHistory,
        setTheme,
        setFollowSystem,
        setAnimationsEnabled,
        setAdvanced3DEnabled,
        setReducedMotion,
        addSearchHistory,
        clearSearchHistory,
        addQaTurn,
        clearQaHistory,
        resetPreferences,
      }}
    >
      {children}
    </PreferencesContext.Provider>
  );
}

export function usePreferences() {
  const ctx = useContext(PreferencesContext);
  if (!ctx) throw new Error("usePreferences must be used within PreferencesProvider");
  return ctx;
}
