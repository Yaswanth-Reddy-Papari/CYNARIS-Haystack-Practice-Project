export type ThemeId =
  | "violet-studio"
  | "obsidian-luxe"
  | "olive-matrix"
  | "crimson-noir"
  | "arctic-glass";

/**
 * Independent bright data visualization palette (decoupled from website theme
 * accents so Obsidian Luxe and Crimson Noir charts remain crisp and legible).
 */
export const CHART_PALETTE_DARK = {
  indigo: "#818CF8",
  sky: "#38BDF8",
  emerald: "#34D399",
  amber: "#FBBF24",
  pink: "#F472B6",
  lavender: "#A78BFA",
  cyan: "#22D3EE",
  coral: "#FB7185",
} as const;

export const CHART_PALETTE_LIGHT = {
  indigo: "#4F46E5",
  sky: "#0284C7",
  emerald: "#059669",
  amber: "#D97706",
  pink: "#DB2777",
  lavender: "#7C3AED",
  cyan: "#0891B2",
  coral: "#E11D48",
} as const;

export const GALAXY_CATEGORY_COLORS_DARK = [
  "#818CF8", "#38BDF8", "#34D399", "#FBBF24", "#F472B6", "#A78BFA",
  "#22D3EE", "#FB7185", "#60A5FA", "#4ADE80", "#FACC15", "#C084FC",
];

export const GALAXY_CATEGORY_COLORS_LIGHT = [
  "#4F46E5", "#0284C7", "#059669", "#D97706", "#DB2777", "#7C3AED",
  "#0891B2", "#E11D48", "#2563EB", "#16A34A", "#CA8A04", "#9333EA",
];

export interface ThemeMeta {
  id: ThemeId;
  name: string;
  tagline: string;
  isLight: boolean;
  /** Exact four supplied palette hex values. */
  swatches: [string, string, string, string];
  /** UI preview tokens for miniature theme cards. */
  preview: {
    bg: string;
    surface: string;
    accent: string;
    text: string;
  };
  /** Independent bright chart series colors (consistent across themes). */
  chartSeries: [string, string, string, string, string, string, string, string];
  chartGrid: string;
  chartText: string;
  tooltipBg: string;
  tooltipBorder: string;
  tooltipText: string;
  /** Semantic colors for Three.js scenes, RaindropShader & BackgroundCubesGrid. */
  accent: string;
  accentSecondary: string;
  accentFg: string;
  tintRgb: { r: number; g: number; b: number };
  cubeTop: string;
  cubeLeft: string;
  cubeRight: string;
  glow: string;
  nodePalette: string[];
}

export const DEFAULT_THEME_ID: ThemeId = "violet-studio";

const DARK_SERIES: [string, string, string, string, string, string, string, string] = [
  CHART_PALETTE_DARK.indigo,
  CHART_PALETTE_DARK.sky,
  CHART_PALETTE_DARK.emerald,
  CHART_PALETTE_DARK.amber,
  CHART_PALETTE_DARK.pink,
  CHART_PALETTE_DARK.lavender,
  CHART_PALETTE_DARK.cyan,
  CHART_PALETTE_DARK.coral,
];

const LIGHT_SERIES: [string, string, string, string, string, string, string, string] = [
  CHART_PALETTE_LIGHT.indigo,
  CHART_PALETTE_LIGHT.sky,
  CHART_PALETTE_LIGHT.emerald,
  CHART_PALETTE_LIGHT.amber,
  CHART_PALETTE_LIGHT.pink,
  CHART_PALETTE_LIGHT.lavender,
  CHART_PALETTE_LIGHT.cyan,
  CHART_PALETTE_LIGHT.coral,
];

export const THEMES: Record<ThemeId, ThemeMeta> = {
  "violet-studio": {
    id: "violet-studio",
    name: "Violet Studio",
    tagline: "Charcoal studio & violet accent",
    isLight: false,
    swatches: ["#181821", "#312C3E", "#8A63D2", "#FFFFFF"],
    preview: { bg: "#181821", surface: "#312C3E", accent: "#8A63D2", text: "#FFFFFF" },
    chartSeries: DARK_SERIES,
    chartGrid: "rgba(255, 255, 255, 0.10)",
    chartText: "#CBC5DA",
    tooltipBg: "rgba(33, 29, 46, 0.96)",
    tooltipBorder: "rgba(138, 99, 210, 0.45)",
    tooltipText: "#FFFFFF",
    accent: "#8A63D2",
    accentSecondary: "#C4B5FD",
    accentFg: "#FFFFFF",
    tintRgb: { r: 0.54, g: 0.39, b: 0.82 },
    cubeTop: "#2b253a",
    cubeLeft: "#211c2d",
    cubeRight: "#171421",
    glow: "#A78BFA",
    nodePalette: GALAXY_CATEGORY_COLORS_DARK,
  },
  "obsidian-luxe": {
    id: "obsidian-luxe",
    name: "Obsidian Luxe",
    tagline: "Black, espresso & warm ivory",
    isLight: false,
    swatches: ["#000000", "#1F150C", "#412D15", "#E1DCC9"],
    preview: { bg: "#000000", surface: "#1F150C", accent: "#E1DCC9", text: "#E1DCC9" },
    chartSeries: DARK_SERIES,
    chartGrid: "rgba(225, 220, 201, 0.11)",
    chartText: "#CFC7B6",
    tooltipBg: "rgba(28, 19, 11, 0.96)",
    tooltipBorder: "rgba(225, 220, 201, 0.3)",
    tooltipText: "#E1DCC9",
    accent: "#E1DCC9",
    accentSecondary: "#A3845A",
    accentFg: "#000000",
    tintRgb: { r: 0.25, g: 0.18, b: 0.08 },
    cubeTop: "#261a10",
    cubeLeft: "#1b120a",
    cubeRight: "#100b06",
    glow: "#E1DCC9",
    nodePalette: GALAXY_CATEGORY_COLORS_DARK,
  },
  "olive-matrix": {
    id: "olive-matrix",
    name: "Olive Matrix",
    tagline: "Near-black olive & crisp lime",
    isLight: false,
    swatches: ["#0A0C09", "#1B1F1A", "#2D3F0E", "#8CB31D"],
    preview: { bg: "#0A0C09", surface: "#1B1F1A", accent: "#8CB31D", text: "#EDF2E4" },
    chartSeries: DARK_SERIES,
    chartGrid: "rgba(237, 242, 228, 0.10)",
    chartText: "#C1CBB7",
    tooltipBg: "rgba(23, 27, 22, 0.96)",
    tooltipBorder: "rgba(140, 179, 29, 0.42)",
    tooltipText: "#EDF2E4",
    accent: "#8CB31D",
    accentSecondary: "#B8DB4B",
    accentFg: "#0A0C09",
    tintRgb: { r: 0.18, g: 0.25, b: 0.05 },
    cubeTop: "#20271d",
    cubeLeft: "#171c15",
    cubeRight: "#0f120d",
    glow: "#8CB31D",
    nodePalette: GALAXY_CATEGORY_COLORS_DARK,
  },
  "crimson-noir": {
    id: "crimson-noir",
    name: "Crimson Noir",
    tagline: "Cinematic black & restrained crimson",
    isLight: false,
    swatches: ["#000000", "#830000", "#BC0202", "#FF0000"],
    preview: { bg: "#000000", surface: "#1A0505", accent: "#FF0000", text: "#F5F5F5" },
    chartSeries: DARK_SERIES,
    chartGrid: "rgba(255, 255, 255, 0.10)",
    chartText: "#D4D4D4",
    tooltipBg: "rgba(18, 6, 6, 0.96)",
    tooltipBorder: "rgba(188, 2, 2, 0.55)",
    tooltipText: "#FFFFFF",
    accent: "#FF0000",
    accentSecondary: "#BC0202",
    accentFg: "#FFFFFF",
    tintRgb: { r: 0.51, g: 0.0, b: 0.0 },
    cubeTop: "#250606",
    cubeLeft: "#190303",
    cubeRight: "#0d0202",
    glow: "#FF2A2A",
    nodePalette: GALAXY_CATEGORY_COLORS_DARK,
  },
  "arctic-glass": {
    id: "arctic-glass",
    name: "Arctic Glass",
    tagline: "Airy cyan frost & crisp blue",
    isLight: true,
    swatches: ["#EFFFFD", "#B8FFF9", "#85F4FF", "#42C2FF"],
    preview: { bg: "#EFFFFD", surface: "#B8FFF9", accent: "#42C2FF", text: "#0B1F2A" },
    chartSeries: LIGHT_SERIES,
    chartGrid: "rgba(11, 31, 42, 0.12)",
    chartText: "#234354",
    tooltipBg: "rgba(255, 255, 255, 0.97)",
    tooltipBorder: "rgba(2, 132, 199, 0.38)",
    tooltipText: "#0B1F2A",
    accent: "#42C2FF",
    accentSecondary: "#0284C7",
    accentFg: "#06202E",
    tintRgb: { r: 0.26, g: 0.76, b: 1.0 },
    cubeTop: "#d9fbf7",
    cubeLeft: "#bff6f1",
    cubeRight: "#a6ece6",
    glow: "#42C2FF",
    nodePalette: GALAXY_CATEGORY_COLORS_LIGHT,
  },
};

export const THEME_LIST: ThemeMeta[] = [
  THEMES["violet-studio"],
  THEMES["obsidian-luxe"],
  THEMES["olive-matrix"],
  THEMES["crimson-noir"],
  THEMES["arctic-glass"],
];

export function isValidThemeId(value: unknown): value is ThemeId {
  return typeof value === "string" && value in THEMES;
}
