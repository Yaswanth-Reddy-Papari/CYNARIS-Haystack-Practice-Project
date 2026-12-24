# UI Design System — HAYSTACK Knowledge Intelligence Platform

## Brand Identity (Frozen Approved UI)
- **Product name:** HAYSTACK
- **Descriptor:** Knowledge Intelligence Platform
- **Hero headline:** *Knowledge, simplified.*
- **Supporting text:** *Search documents. Discover insights. Find answers.*
- **Logo:** Minimalist original SVG mark (`frontend/src/components/layout/haystack-logo.tsx` & `frontend/src/app/icon.svg`) using semantic CSS variables.

## Five Semantic Website Themes (`frontend/src/lib/themes.ts` + `frontend/src/app/globals.css`)

All four legacy themes (`neural`, `liquid`, `emerald`, `cosmic`) are permanently removed. Legacy stored IDs migrate automatically to **`violet-studio`**.

| Theme | ID | Exact Hex Palette | Polarity |
| :--- | :--- | :--- | :--- |
| **Violet Studio** *(default)* | `violet-studio` | `#181821` · `#312C3E` · `#8A63D2` · `#FFFFFF` | Dark |
| **Obsidian Luxe** | `obsidian-luxe` | `#000000` · `#1F150C` · `#412D15` · `#E1DCC9` | Dark |
| **Olive Matrix** | `olive-matrix` | `#0A0C09` · `#1B1F1A` · `#2D3F0E` · `#8CB31D` | Dark |
| **Crimson Noir** | `crimson-noir` | `#000000` · `#830000` · `#BC0202` · `#FF0000` | Dark |
| **Arctic Glass** | `arctic-glass` | `#EFFFFD` · `#B8FFF9` · `#85F4FF` · `#42C2FF` | Light |

- **System appearance mapping:** Dark → `violet-studio`; Light → `arctic-glass`.
- **Ambient illumination:** `.ambient-backdrop` adds subtle luminous radial highlights so dark palettes remain vibrant without washing out text.

## Independent Bright Data Visualization Palette
Charts and the 3D Knowledge Galaxy use a dedicated, theme-independent palette so Obsidian Luxe and Crimson Noir charts remain crisp and distinguishable:

- **Dark themes:** `#818CF8` (Indigo) · `#38BDF8` (Sky) · `#34D399` (Emerald) · `#FBBF24` (Amber) · `#F472B6` (Pink) · `#A78BFA` (Lavender) · `#22D3EE` (Cyan) · `#FB7185` (Coral)
- **Arctic Glass (light):** `#4F46E5` · `#0284C7` · `#059669` · `#D97706` · `#DB2777` · `#7C3AED` · `#0891B2` · `#E11D48`
- Axis labels, gridlines, legend text, and tooltips stay theme-aware.

## Typography
- **Body:** `Inter` (`--font-inter`)
- **Display / Headings:** `Space Grotesk` (`--font-space-grotesk`)
- **Metrics / Code:** `JetBrains Mono` (`--font-jetbrains-mono`)

## Restored Motion, Glass & 3D Architecture
- **Route transitions:** `frontend/src/app/template.tsx` (smooth fade + subtle vertical lift).
- **Shared tab indicators:** `layoutId="dock-active-dot"`, `layoutId="analytics-tab-pill"`, `layoutId="flow-active-glow"`.
- **Glossy glass surfaces:** `.surface-glass` and `.surface-card` with specular inner highlights, backdrop blur/saturation, and `0.28s–0.32s` theme transitions.
- **Aceternity UI:** `BackgroundCubesGrid`, `LiquidGlass`, `FloatingDock`, `HaystackParallaxShowcase`, `TextGenerateEffect`, `HoverBorderGradient`, `RaindropShader`, `ImageGenerationLoader` (`KnowledgeLoader`), plus optional `CinematicIntro`.
- **3D WebGL:** Orbital `KnowledgeCore3D` (translucent faceted crystal shell, inner glowing core, wireframe halo, dual orbital rings, 18 floating nodes, drag-to-orbit) and interactive 12-cluster `GalaxyScene` (with 2D fallback).
