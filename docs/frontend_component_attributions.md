# Frontend Component Attributions & Adaptations

## Official Aceternity UI Registry Components Integrated (`frontend/src/components/aceternity/`)
Downloaded from official `https://ui.aceternity.com/registry/<name>.json` endpoints (author: Manu Arora, Aceternity UI):

| Component | Source Registry | Haystack Adaptation / Usage |
| :--- | :--- | :--- |
| `background-cubes-grid.tsx` | `background-cubes-grid.json` | Interactive Three.js isometric cube field on `/` hero, themed to active palette colors. |
| `floating-dock.tsx` | `floating-dock.json` | Adapted to Next.js `<Link>`, active-route dot, accessible `aria-current`, and semantic CSS theme tokens. |
| `hover-border-gradient.tsx` | `hover-border-gradient.json` | Primary action CTA buttons (`Launch Workspace`, `Search Documents`). |
| `image-generation-loader.tsx` | `image-generation-loader.json` | Wrapped in `KnowledgeLoader` as a truthful pending-request retrieval & analysis indicator. |
| `liquid-glass.tsx` | `liquid-glass.json` | Snell's-law SVG refraction pill on landing hero with automatic frosted CSS fallback. |
| `raindrop-shader.tsx` | `raindrop-shader.json` | Selective atmospheric showcase on `/` using original local artwork `/assets/knowledge-network-bg.svg` (static image fallback when 3D disabled). |
| `text-generate-effect.tsx` | `text-generate-effect.json` | Landing headline and latest extractive answer reveal (real backend text only; never simulated LLM streaming). |
| `hero-parallax.tsx` | `hero-parallax.json` | Downloaded from official registry for reference; replaced with custom Haystack-specific `HaystackParallaxShowcase` (`src/components/layout/parallax-showcase.tsx`) using real Haystack capability cards instead of third-party demo images/copy. |

## Original Project Components Built for Haystack
- `src/components/three/knowledge-core.tsx` — Original Three.js geometric Haystack intelligence core (icosahedron, octahedron, stacked rings, orbiting document slabs).
- `src/components/three/galaxy-scene.tsx` — Interactive 3D Knowledge Galaxy rendering the actual 180 documents & 52 keyword-overlap edges with OrbitControls and 2D accessible fallback.
- `src/components/layout/cinematic-intro.tsx` — Brief, skippable, replayable poster-style geometric intro (zero GTA/copyrighted assets).
- `src/components/layout/haystack-logo.tsx` & `src/app/icon.svg` — Original minimalist stacked-document SVG logo and favicon.
- `public/assets/knowledge-network-bg.svg` — Original abstract knowledge-network SVG illustration.
