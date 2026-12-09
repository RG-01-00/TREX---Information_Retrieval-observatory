# Nimbus — Information Retrieval Observatory Frontend

Nimbus is an academic Information Retrieval search and analysis frontend modeled after a meteorological observatory, where every query acts as an atmospheric sounding and every retrieved document reads like an instrument altitude plot. It connects to your FastAPI backend across four analysis views—Search, Compare, Evaluation, and LSI Explorer—using strictly validated real backend responses, aerological D3.js charts, a Three.js procedural sky header, and restrained GSAP motion.

---

## User Review & Critical Decisions

> [!IMPORTANT]
> The plan below incorporates your confirmed decisions from Stage 1 and locks in the documented FastAPI adapter contract before any code is written. Because the attached script is a Colab Gradio notebook rather than a FastAPI service, all HTTP request/response shapes are isolated behind a single validated adapter so you can adjust any field mapping in one place once your FastAPI routes are live.

- **Confirmed Decision 1 — Isolated Adapter Contract**: Build the full frontend against a cleanly documented, runtime-validated API adapter targeting `/api` (proxied to `http://localhost:8000` in development) without fabricating search results or evaluation numbers.
- **Confirmed Decision 2 — Datasets & Compare Scope**: Expose a dataset selector for `cisi` and `beir/scifact/test` across views, and render four side-by-side columns in Compare (`VSM`, `LSI`, `Dense`, and `Hybrid + Rerank`) matching the core notebook comparison.
- **Confirmed Decision 3 — Honest Optional-Field Degradation**: When the backend omits optional fields (such as Precision–Recall curve coordinates, VSM matching-term weights, or LSI latent concept dimensions), display an explicit, quiet unavailability notice inside that panel rather than guessing or synthesizing values.

---

## 1. Overview & Core Concept

- **What It Does**: Nimbus lets researchers issue natural-language queries ("soundings") across five retrieval paradigms—VSM, LSI, Dense, Hybrid (RRF), and Hybrid + Rerank—inspect ranked document "readings" with score altitude plots and model-specific explanations, compare four retrieval models side by side to spot uniquely retrieved documents, audit corpus-wide evaluation metrics and curves, and probe how Latent Semantic Indexing dimensionality (`k`) shapes singular-value decay and MAP.
- **Target Audience**: Information Retrieval researchers, students, and instructors inspecting classical, spectral, dense, and neural reranked retrieval pipelines on the CISI and BEIR/SciFact test collections.
- **Key Value**: Replaces generic tabular dashboards with a calm, high-precision analytical instrument that makes ranking differences, score distributions, stage-by-stage gains, and spectral cutoffs immediately legible.

---

## 2. User Experience & Visual Design

### Key User Flows
1. **Atmospheric Entry & Orientation**: The page opens to a narrow, procedural sky band above a clean top header containing the **Nimbus** wordmark, the four primary view links (`Search`, `Compare`, `Evaluation`, `LSI Explorer`), the dataset switcher (`CISI` / `SciFact`), and a compact sun/moon dial. Theme initializes from `localStorage` or falls back to `prefers-color-scheme`.
2. **Search ("Sounding")**: On the asymmetric editorial grid, the user types into a large full-width underlined query line (no boxed input or pill), selects one of five text-based retrieval tabs (`VSM`, `LSI`, `Dense`, `Hybrid`, `Hybrid + Rerank`)—each accompanied by a single-line monospace explanation and a GSAP sliding underline—and submits. Results reveal with a staggered fade as a ranked reading list showing monospace rank, Fraunces title, safely escaped snippet with query-term highlights, normalized score, and a thin horizontal D3 altitude bar. Clicking **Why this result?** smoothly expands a GSAP explanation drawer revealing VSM matching terms or LSI latent concepts (or an explicit unavailable notice when omitted by the backend).
3. **Compare**: Submitting a query runs the four models (`VSM`, `LSI`, `Dense`, `Hybrid + Rerank`) in four vertical-rule-separated columns. Documents appearing exclusively in a single model's top 10 receive a crisp signal-orange marker and concise label so divergences stand out immediately without visual noise.
4. **Evaluation**: Fetches real benchmark outputs for the selected dataset, presenting a clean monospace table (`Model`, `MAP`, `MRR`, `nDCG@10`, `P@10`, `Index Build (s)`, `Avg Latency (ms)`) where the highest retrieval score (and lowest latency/build time where appropriate, with highest metric value per score column highlighted in signal orange) stands out clearly. Below thin 1px rules sit two D3 aerological charts: a **Precision–Recall curve** (with an explicit unavailable state if the backend omits curve points) and a **Stage-by-Stage MAP Gain** chart tracking `VSM → LSI → Hybrid → Rerank`.
5. **LSI Explorer**: Loads backend-provided singular values and precomputed `k → MAP` data for the selected dataset. Users adjust `k` via a calibrated selector/rail; a D3 **Scree Plot** marks the active `k` cutoff with an annotated vertical rule while a paired D3 **MAP vs. Latent Dimensions (`k`)** plot highlights how retrieval quality shifts with dimensionality.

### Visual Identity & Theme
- **Aesthetic Direction**: Archival meteorological observatory and aerological weather charts—quiet, intellectual, instrument-like, left-aligned, with generous whitespace and 1px hairline rules instead of rounded cards, shadows, pills, or stock icons. All icons (sun/moon dial, expand chevron, clear mark, unique-result diamond) are minimal inline SVG line art.
- **Color Palette & Dual-Theme Contrast (≥ 4.5:1)**:
  - Strictly overridden Tailwind theme containing only four base hues:
    - Warm archival paper: `#F4EFE6`
    - Deep ink-blue: `#0B1B2B`
    - Signal orange: `#E8590C`
    - Muted sky blue: `#6B8FA8`
  - **Day Mode**: `#F4EFE6` paper ground, `#0B1B2B` ink typography and 1px rules, `#6B8FA8` muted sky atmosphere/secondary chart lines, and `#E8590C` signal orange strictly for active indicators, best-in-column metrics, unique Compare markers, and selected `k` markers (using darkened/verified high-contrast text pairing where needed so small labels meet ≥ 4.5:1 WCAG AA).
  - **Night Mode**: `#0B1B2B` deep ink ground, `#F4EFE6` warm paper typography with subtle optical weight compensation, muted sky blue atmospheric highlights and secondary curves, and calibrated signal orange accents that maintain ≥ 4.5:1 legibility on `#0B1B2B`.
  - No purple, neon, glassmorphism, or decorative gradients anywhere—only the single procedural sky band behind the header.
- **Typography & Hierarchy**:
  - Loaded strictly via `@fontsource`: **Fraunces** (optical serif) for wordmark, view titles, and document titles; **JetBrains Mono** for scores, ranks, axis ticks, table metrics, model captions, and technical metadata. Zero Inter, Roboto, or system fallback fonts.
  - Strict tabular numerals (`tabular-nums`) on all scores, ranks, latencies, and chart coordinates.
- **Layout & Responsiveness**:
  - Asymmetric editorial grid on desktop (e.g., narrow left margin annotation/index rail + generous primary reading column separated by 1px rules).
  - Collapses cleanly into a single-column layout below `700px` with full keyboard navigation and crisp visible focus outlines.

### Interactive Feedback & Motion
- **Three.js Procedural Sky**: Custom GLSL fragment shader inside an isolated WebGL canvas rendering slow-drifting volumetric cloud bands in day mode and a twinkling star field with a rendered moon in night mode. Transitions smoothly across a slow atmospheric cycle (≥ 60 seconds per cycle) while supporting immediate smooth blending when toggled via the sun/moon dial. Includes software-WebGL frame pacing and automatic fallback to a clean static SVG skyline when WebGL is unavailable.
- **GSAP Choreography**: Handles staggered result row reveals, sliding active-model tab underline, smooth explanation drawer height/opacity expansion, and subtle view transitions. All GSAP animations automatically detect `prefers-reduced-motion` and collapse to instant/minimal transitions when enabled.
- **Resilient Data States**: Dedicated editorial loading indicators, honest empty states (including *"No readings for this query. Try a broader term."*), and actionable connection/validation error states when the FastAPI backend is unreachable or returns malformed payloads.

---

## 3. Key Product Decisions & Trade-Offs

- **Decision 1 — Isolated, Validated API Adapter Layer**
  - *Chosen Approach*: Centralize all network calls (`POST /api/search`, `POST /api/compare`, `GET /api/eval`, `GET /api/lsi`), dataset parameter serialization, score normalization helpers, and defensive runtime response validation inside a single API adapter module, with Vite proxying `/api` to `http://localhost:8000`.
  - *Why*: Protects every React component from brittle field assumptions, guarantees no malformed payload crashes a D3 chart, and makes aligning with your finalized FastAPI Pydantic models a single-file edit.
  - *Alternatives Considered*: Scattering `fetch` calls across views or mocking fake search/metric results—both rejected because they violate strict scientific honesty and make real backend integration error-prone.

- **Decision 2 — Pure D3.js Aerological Charts Over Wrapper Libraries**
  - *Chosen Approach*: Build every visualization (per-result altitude bar, Precision–Recall curve, stage-by-stage MAP progression, LSI scree plot, and `k`-vs-MAP plot) directly with D3 scales, axes, line generators, and SVG elements inside responsive `ResizeObserver`-backed containers.
  - *Why*: Achieves authentic 1px archival chart aesthetics—fine tick marks, annotated data points, monospace labels, zero default chart chrome—and adapts seamlessly to both day/night themes and viewports under `700px`.
  - *Alternatives Considered*: Recharts or Chart.js—rejected by both project requirements and visual fidelity goals.

- **Decision 3 — Procedural GLSL Sky with Static SVG Fallback**
  - *Chosen Approach*: Render the header sky via a lightweight Three.js orthographic quad with a custom GLSL shader driven by elapsed time and day/night blend factor, paired with a WebGL capability check and software-WebGL pacing.
  - *Why*: Produces genuinely atmospheric drifting clouds, stars, and moon on a ≥ 60s cycle at minimal GPU cost without external textures or 404 assets, while guaranteeing a crisp static SVG observatory skyline on headless/WebGL-disabled browsers.
  - *Alternatives Considered*: CSS gradient animations (banned and lacks procedural clouds/stars) or heavy 3D particle geometry (unnecessary overhead for a header band).

- **Decision 4 — Safe Plain-Text Query Highlighting (Zero `dangerouslySetInnerHTML`)**
  - *Chosen Approach*: Tokenize snippets in JavaScript against escaped query terms and render alternating React text nodes and `<mark>` elements.
  - *Why*: Completely eliminates XSS risk from untrusted corpus documents while keeping term highlights crisp and accessible in both day and night palettes.

---

## 4. Technical Architecture & Data Strategy

### Architecture & Component Diagram
```text
┌────────────────────────────────────────────────────────────────────────────┐
│                                 App Shell                                  │
│   State: activeView · dataset ('cisi' | 'beir/scifact/test') · theme       │
├────────────────────────────────────────────────────────────────────────────┤
│  Header                                                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │ Sky (Three.js GLSL clouds/stars/moon · ≥60s cycle · SVG fallback)    │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│  Wordmark ("Nimbus")  │  View Nav (4 views)  │  Dataset  │  Sun/Moon Dial  │
├────────────────────────────────────────────────────────────────────────────┤
│                              Active View Stage                             │
│  ┌───────────────────────┬───────────────────────┬──────────────────────┐  │
│  │ Search View           │ Compare View          │ Evaluation View      │  │
│  │ • SearchLine (query)  │ • Shared Query Line   │ • Monospace Metrics  │  │
│  │ • ModelTabs (5 tabs + │ • 4 Columns w/ 1px    │   Table (orange max) │  │
│  │   GSAP underline)     │   vertical rules      │ • D3 P–R Curve       │  │
│  │ • ResultRow (stagger  │   (VSM/LSI/Dense/     │   (or honest notice) │  │
│  │   reveal + D3 bar)    │    Hybrid+Rerank)     │ • D3 Stage MAP Gain  │  │
│  │ • WhyDrawer (GSAP     │ • Unique-in-top-10    │   (VSM→LSI→Hyb→Rrk)  │  │
│  │   VSM/LSI details)    │   orange markers      │                      │  │
│  ├───────────────────────┴───────────────────────┴──────────────────────┤  │
│  │ LSI Explorer View                                                    │  │
│  │ • Calibrated k Selector  • D3 Scree Plot  • D3 k-vs-MAP Chart        │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
├────────────────────────────────────────────────────────────────────────────┤
│                       Isolated API Adapter & Validator                     │
│   POST /api/search · POST /api/compare · GET /api/eval · GET /api/lsi      │
│          ▲ Vite Dev Proxy (/api → http://localhost:8000) ▲                 │
└──────────┴───────────────────────────────────────────────┴─────────────────┘
```

### Documented FastAPI Adapter Contract (Assumptions)
All four adapter methods validate response shapes before returning normalized data to views and accept flexible canonical key aliases where common FastAPI/pandas conventions differ (documented inline in the adapter):

- **`POST /api/search`**
  - *Request*: `{ query: string, model: "VSM" | "LSI" | "Dense" | "Hybrid" | "Hybrid + Reranker", dataset: string, top_k?: number }`
  - *Expected Response*: `{ query?: string, model?: string, dataset?: string, latency_ms?: number, results: Array<{ rank: number, doc_id: string, title?: string, snippet: string, score: number, normalized_score?: number, explanation?: { matching_terms?: Array<{ term: string, weight: number, tf?: number, idf?: number }>, latent_concepts?: Array<{ dimension: number, weight: number, top_terms?: string[] }>, notes?: string } }> }`
  - *Normalization*: If `title` is absent (as in the notebook's concatenated text), derives a clean display headline from the document ID + opening clause safely without fabricating text; if `normalized_score` is omitted, normalizes within the returned result batch (`[0, 1]`) strictly for bar width while displaying the exact raw backend score alongside it.
- **`POST /api/compare`**
  - *Request*: `{ query: string, dataset: string, top_k?: number, models?: string[] }`
  - *Expected Response*: `{ query?: string, dataset?: string, models: Record<string, Array<{ rank: number, doc_id: string, title?: string, snippet: string, score: number, normalized_score?: number }>> }`
  - *Behavior*: Computes top-10 membership across the 4 returned model columns to highlight documents appearing in only one model's top 10 with a signal-orange marker.
- **`GET /api/eval?dataset=<dataset>`**
  - *Expected Response*: `{ dataset?: string, metrics: Array<{ model: string, map: number, mrr: number, ndcg_at_10: number, p_at_10: number, index_build_s?: number, avg_latency_ms?: number }>, pr_curves?: Record<string, Array<{ recall: number, precision: number }>> }`
  - *Behavior*: Highlights the column-best metric value in signal orange, plots `VSM → LSI → Hybrid → Rerank` MAP progression in D3, and renders the D3 Precision–Recall curve—or an explicit unavailable notice when `pr_curves` is absent.
- **`GET /api/lsi?dataset=<dataset>`** *(and optional `&k=<value>` if the backend recomputes dynamically)*
  - *Expected Response*: `{ dataset?: string, max_k?: number, default_k?: number, singular_values: number[], performance: Array<{ k: number, map: number, mrr?: number, ndcg_at_10?: number, p_at_10?: number }> }`
  - *Behavior*: Plots the D3 scree curve and `k`-vs-MAP relationship from backend data; selecting `k` updates the vertical scree cutoff marker, highlights the corresponding precomputed MAP reading, and optionally queries `?dataset=...&k=...` if the selected `k` is not in the precomputed table.

### Interactive Component & State Mapping
- **Theme State (`App` → `Header` & `Sky`)**: Persisted in `localStorage` (`nimbus-theme`), initialized via `window.matchMedia('(prefers-color-scheme: dark)')`, applied via `<html class="dark">` with Tailwind v4 `@custom-variant dark` and CSS tokens so day/night swaps update the DOM, D3 SVG colors, and Three.js sky shader smoothly in unison.
- **View & Dataset Switching (`App`)**: Switching views triggers a restrained GSAP entrance transition (respecting `prefers-reduced-motion`) and preserves the user's current query string between `Search` and `Compare` for effortless cross-model inspection. Changing dataset refetches `Evaluation` and `LSI Explorer` data automatically and re-runs active searches if a query is present.
- **Search & Explanation Flow (`SearchLine` → `ModelTabs` → `ResultRow` → `WhyDrawer`)**: Submitting a query or switching among the 5 model tabs cancels any in-flight request via `AbortController`, transitions into a clean loading state, validates the response, animates the GSAP sliding underline, reveals result rows with a staggered fade, and lets users expand/collapse any row's `WhyDrawer` via mouse or keyboard (`Enter`/`Space`, `aria-expanded`, `aria-controls`).
- **Compare & Exploration Controls (`CompareView`, `EvalView`, `LsiView`)**: Every view manages its own `idle | loading | ready | empty | error` state machine with a one-click retry action on network/API errors, keyboard-accessible interactive controls, and `ResizeObserver`-driven D3 redraws so charts stay crisp across viewport widths.
