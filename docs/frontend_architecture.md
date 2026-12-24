# Frontend Architecture — Next.js 16 + FastAPI Integration

## Overview
- **Framework:** Next.js `16.5.3` (App Router, Turbopack), React `19.3.1`, TypeScript (strict), Tailwind CSS `4.3.3`
- **3D & Visualizations:** Three.js + React Three Fiber + Drei (WebGL scenes lazy-loaded via `next/dynamic` with `ssr: false`), Recharts (2D accurate quantitative charts)
- **Motion:** `motion/react` with `prefers-reduced-motion` and Settings-controlled toggles
- **Markdown rendering:** `react-markdown` + `remark-gfm` (safe rendering, zero arbitrary HTML execution)

## Backend Communication
- **Same-origin proxy (`frontend/next.config.ts`):** Rewrites `/api-proxy/:path*` → `${BACKEND_URL || 'http://127.0.0.1:8000'}/:path*`.
- **Scoped CORS (`api.py`):** Allows only `http://localhost:3000` and `http://127.0.0.1:3000` for direct local requests.
- **Typed client (`frontend/src/lib/api.ts`):** Centralized timeouts, `AbortController` cancellation, structured `ApiError`, and zero mock fallback data.

## Routes (9 Pages)
| Route | Purpose | Backend Endpoints Used |
| :--- | :--- | :--- |
| `/` | Cinematic landing page (Background Cubes Grid, 3D Knowledge Core, Parallax Showcase, Raindrop Shader) | `/health`, `/dataset/stats` |
| `/search` | Liquid Glass search workspace (`bm25_only` default + ML reranking modes, history, highlight, copy) | `/search`, `/dataset/stats` |
| `/ask` | Ask Haystack extractive QA thread (grounding, citations, abstention, local history) | `/answer` |
| `/knowledge` | Document explorer (Recharts category chart, grid/list toggle, filter, pagination, preview modal) | `/dataset/stats`, `/documents`, `/documents/{id}` |
| `/galaxy` | Interactive 3D Knowledge Galaxy (category clusters, keyword-overlap edges, 2D fallback) | `/knowledge-graph` |
| `/analytics` | Real ML evaluation dashboard (regression, classification, CV, learning curve, CMs, ranking) | `/analytics` |
| `/architecture` | Interactive verified pipeline diagram with module references | Static verified architecture |
| `/documentation` | Allowlisted Markdown documentation center + Swagger/GitHub links | `/docs-list`, `/docs-content/{slug}` |
| `/settings` | 4 theme previews, system appearance, motion/3D toggles, history reset, API health | `/health` |
