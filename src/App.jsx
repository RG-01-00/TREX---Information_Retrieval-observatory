import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import Header from './components/Header.jsx';
import SearchLine from './components/SearchLine.jsx';
import ModelTabs from './components/ModelTabs.jsx';
import ResultRow from './components/ResultRow.jsx';
import CompareView from './components/CompareView.jsx';
import EvalView from './components/EvalView.jsx';
import LsiView from './components/LsiView.jsx';
import RAGChat from './components/RAGChat.jsx';
import { DATASETS, searchDocuments } from './lib/api.js';

const THEME_STORAGE_KEY = 'nimbus-theme';

function getInitialTheme() {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // Ignore storage restriction errors
  }
  if (
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-color-scheme: dark)').matches
  ) {
    return 'dark';
  }
  return 'light';
}

export default function App() {
  const [theme, setTheme] = useState(getInitialTheme);
  const [activeView, setActiveView] = useState('search'); // search | compare | eval | lsi
  const [dataset, setDataset] = useState('cisi');

  // Shared query across Search and Compare for seamless workflow
  const [query, setQuery] = useState('');
  const [activeModel, setActiveModel] = useState('VSM');
  const [topK, setTopK] = useState(10);

  // Search view state
  const [searchStatus, setSearchStatus] = useState('idle'); // idle | loading | ready | empty | error
  const [searchResults, setSearchResults] = useState([]);
  const [submittedQuery, setSubmittedQuery] = useState('');
  const [searchLatencyMs, setSearchLatencyMs] = useState(null);
  const [searchError, setSearchError] = useState('');

  const searchAbortRef = useRef(null);
  const resultsListRef = useRef(null);
  const stageRef = useRef(null);

  // Sync theme preference to <html class="dark"> and localStorage
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage restriction errors
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  // GSAP subtle view transition respecting prefers-reduced-motion
  useLayoutEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    gsap.fromTo(
      el,
      { opacity: 0, y: 8 },
      { opacity: 1, y: 0, duration: 0.24, ease: 'power2.out', clearProps: 'transform' }
    );
  }, [activeView]);

  const executeSearch = useCallback(async (rawQuery, modelId, activeDataset, limit) => {
    const trimmed = String(rawQuery ?? '').trim();
    if (!trimmed) {
      setSearchStatus('idle');
      setSearchResults([]);
      setSubmittedQuery('');
      setSearchLatencyMs(null);
      setSearchError('');
      return;
    }

    searchAbortRef.current?.abort();
    const controller = new AbortController();
    searchAbortRef.current = controller;

    setSearchStatus('loading');
    setSearchError('');
    setSubmittedQuery(trimmed);

    try {
      const response = await searchDocuments({
        query: trimmed,
        model: modelId,
        dataset: activeDataset,
        topK: limit,
        signal: controller.signal,
      });

      setSearchResults(response.results);
      setSearchLatencyMs(response.latencyMs);
      setSearchStatus(response.results.length === 0 ? 'empty' : 'ready');
    } catch (err) {
      if (err?.name === 'AbortError') return;
      setSearchResults([]);
      setSearchLatencyMs(null);
      setSearchStatus('error');
      setSearchError(err instanceof Error ? err.message : 'Search request failed.');
    }
  }, []);

  // Re-run active search automatically when switching model, dataset, or topK
  useEffect(() => {
  if (activeView !== 'search' || !submittedQuery) return;

  executeSearch(submittedQuery, activeModel, dataset, topK);

  return () => {
    searchAbortRef.current?.abort();
  };
}, [activeView, activeModel, dataset, topK, submittedQuery, executeSearch]);

  // GSAP staggered fade reveal for search result rows
  useEffect(() => {
    if (searchStatus !== 'ready' || !resultsListRef.current) return;
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    const rows = resultsListRef.current.querySelectorAll('[data-result-row="true"]');
    if (!rows.length) return;

    gsap.fromTo(
      rows,
      { opacity: 0, y: 10 },
      {
        opacity: 1,
        y: 0,
        duration: 0.34,
        stagger: 0.045,
        ease: 'power2.out',
        clearProps: 'transform',
      }
    );
  }, [searchStatus, searchResults]);

  const activeDatasetMeta = DATASETS.find((d) => d.id === dataset) || DATASETS[0];

  return (
    <div className="min-h-screen flex flex-col bg-paper text-ink dark:bg-ink dark:text-paper">
      <Header
        activeView={activeView}
        onSelectView={setActiveView}
        dataset={dataset}
        onSelectDataset={setDataset}
        theme={theme}
        onToggleTheme={toggleTheme}
      />

      <main className="flex-1 mx-auto w-full max-w-[1200px] px-5 obs:px-8 py-10 obs:py-12">
        <div ref={stageRef}>
          {activeView === 'search' && (
            <section aria-label="Information retrieval search" className="w-full">
              {/* Sounding input + model tabs on asymmetric observatory grid */}
              <div className="observatory-grid pb-8 border-b border-[var(--rule)]">
                <aside className="space-y-2.5">
                  <h1 className="font-serif text-[26px] font-medium leading-[1.2] text-[var(--foreground)]">
                    IR Observatory
                  </h1>
                  <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                    {activeDatasetMeta.label} · {activeDatasetMeta.description}
                  </p>
                </aside>

                <div className="min-w-0">
                  <SearchLine
                    query={query}
                    onQueryChange={setQuery}
                    onSubmit={(q) => setSubmittedQuery(q.trim())}         
           isLoading={searchStatus === 'loading'}
                    topK={topK}
                    onTopKChange={setTopK}
                  />
                  <ModelTabs activeModel={activeModel} onSelectModel={setActiveModel} />
                </div>
              </div>

              {/* Readings list area */}
              <div className="observatory-grid pt-8">
                {/* Left margin metadata rail */}
                <aside className="space-y-4 text-xs font-mono text-[var(--foreground-muted)]">
                  <div>
                    <div className="text-[11px] opacity-80">Active retriever</div>
                    <div className="mt-1 text-[var(--foreground)] font-medium">{activeModel}</div>
                  </div>

                  {searchStatus === 'ready' && (
                    <div className="pt-3 border-t border-[var(--rule)] space-y-2">
                      <div>
                        <span className="opacity-80">Readings: </span>
                        <span className="text-[var(--foreground)]">{searchResults.length}</span>
                      </div>
                      {searchLatencyMs !== null && (
                        <div>
                          <span className="opacity-80">Elapsed: </span>
                          <span className="text-[var(--foreground)]">
                            {searchLatencyMs.toFixed(1)} ms
                          </span>
                        </div>
                      )}
                      <div>
                        <span className="opacity-80">Top score: </span>
                        <span className="text-[var(--foreground)]">
                          {searchResults[0]?.score.toFixed(4)}
                        </span>
                      </div>
                    </div>
                  )}
                </aside>

                {/* Primary ranked reading column */}
                <div className="min-w-0">
                  {searchStatus === 'idle' && (
                    <div className="py-10 max-w-[56ch]">
                      <p className="font-serif text-lg text-[var(--foreground)] leading-relaxed">
                        Issue a query above to take an altitude reading across the{' '}
                        {activeDatasetMeta.label} archive.
                      </p>
                      <p className="mt-2.5 text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                        Results are fetched directly from <code>POST /api/search</code> and plotted
                        with D3 normalized altitude bars. Switch models above to re-rank the active
                        sounding.
                      </p>
                    </div>
                  )}

                  {searchStatus === 'loading' && (
                    <div className="py-12 flex items-center gap-3 font-mono text-xs text-[var(--foreground-muted)]">
                      <svg
                        width="16"
                        height="16"
                        viewBox="0 0 16 16"
                        fill="none"
                        stroke="var(--signal)"
                        strokeWidth="1.25"
                        className="animate-spin"
                        aria-hidden="true"
                      >
                        <circle cx="8" cy="8" r="6" strokeOpacity="0.25" />
                        <path d="M 8 2 A 6 6 0 0 1 14 8" />
                      </svg>
                      <span>
                        Running {activeModel} sounding on {dataset}…
                      </span>
                    </div>
                  )}

                  {searchStatus === 'error' && (
                    <div
                      role="alert"
                      className="my-4 py-6 px-5 border border-[var(--rule-strong)] bg-[var(--surface-subtle)] max-w-[62ch]"
                    >
                      <p className="text-xs font-mono text-[var(--signal-text)] font-medium">
                        Sounding failed
                      </p>
                      <p className="mt-2 font-serif text-base text-[var(--foreground)]">
                        {searchError}
                      </p>
                      <button
                        type="button"
                        onClick={() =>
                          executeSearch(submittedQuery || query, activeModel, dataset, topK)
                        }
                        className="mt-4 inline-flex items-center gap-2 py-1.5 px-3 text-xs font-mono border border-[var(--rule-strong)] text-[var(--foreground)] hover:border-signal transition-colors"
                      >
                        Retry sounding
                      </button>
                    </div>
                  )}

                  {searchStatus === 'empty' && (
                    <div className="py-12">
                      <p className="font-serif text-lg text-[var(--foreground)]">
                        No readings for this query. Try a broader term.
                      </p>
                    </div>
                  )}

                  {searchStatus === 'ready' && (
                    <div ref={resultsListRef} aria-live="polite">
                      <div className="pb-3 border-b border-[var(--rule-strong)] flex items-baseline justify-between gap-4 text-[11px] font-mono text-[var(--foreground-muted)]">
                        <span>Ranked readings for “{submittedQuery}”</span>
                        <span>Normalized score [0.0 – 1.0]</span>
                      </div>

                      {searchResults.map((result) => (
                        <ResultRow
                          key={`${activeModel}-${result.docId}-${result.rank}`}
                          result={result}
                          query={submittedQuery}
                          model={activeModel}
                          theme={theme}
                        />
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </section>
          )}

          {activeView === 'compare' && (
            <CompareView dataset={dataset} query={query} onQueryChange={setQuery} />
          )}

          {activeView === 'eval' && <EvalView dataset={dataset} theme={theme} />}

          {activeView === 'lsi' && <LsiView dataset={dataset} theme={theme} />}

          {activeView === 'ask' && (
            <RAGChat dataset={dataset} query={query} onQueryChange={setQuery} />
          )}
        </div>
      </main>

      <footer className="mx-auto w-full max-w-[1200px] px-5 obs:px-8 py-6 border-t border-[var(--rule)] flex flex-wrap items-center justify-between gap-4 text-[11px] font-mono text-[var(--foreground-muted)]">
        <span>TREX · Information Retrieval Observatory</span>
        <span>Proxy target: /api → http://localhost:8000</span>
      </footer>
    </div>
  );
}
