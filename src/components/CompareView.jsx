import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import gsap from 'gsap';
import SearchLine from './SearchLine.jsx';
import { COMPARE_MODEL_IDS, compareModels, tokenizeSnippetForHighlight } from '../lib/api.js';

export default function CompareView({ dataset, query, onQueryChange }) {
  const [topK, setTopK] = useState(10);
  const [status, setStatus] = useState('idle'); // idle | loading | ready | empty | error
  const [columns, setColumns] = useState([]);
  const [submittedQuery, setSubmittedQuery] = useState('');
  const [errorMessage, setErrorMessage] = useState('');
  const [highlightedDocId, setHighlightedDocId] = useState(null);

  const abortRef = useRef(null);
  const gridRef = useRef(null);

  const runCompare = useCallback(
    async (rawQuery, activeDataset, activeTopK) => {
      const trimmed = String(rawQuery ?? '').trim();
      if (!trimmed) {
        setStatus('idle');
        setColumns([]);
        setSubmittedQuery('');
        setErrorMessage('');
        return;
      }

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setStatus('loading');
      setErrorMessage('');
      setSubmittedQuery(trimmed);
      setHighlightedDocId(null);

      try {
        const data = await compareModels({
          query: trimmed,
          dataset: activeDataset,
          topK: activeTopK,
          models: COMPARE_MODEL_IDS,
          signal: controller.signal,
        });

        const totalDocs = data.columns.reduce((sum, col) => sum + col.results.length, 0);
        setColumns(data.columns);
        setStatus(totalDocs === 0 ? 'empty' : 'ready');
      } catch (err) {
        if (err?.name === 'AbortError') return;
        setColumns([]);
        setStatus('error');
        setErrorMessage(err instanceof Error ? err.message : 'Failed to compare models.');
      }
    },
    []
  );

  // Re-run automatically when dataset or topK changes if a query is already active
  useEffect(() => {
    if (submittedQuery) {
      runCompare(submittedQuery, dataset, topK);
    }
    return () => {
      abortRef.current?.abort();
    };
  }, [dataset, topK, submittedQuery, runCompare]);

  // Subtle GSAP reveal when comparison columns load
  useEffect(() => {
    if (status !== 'ready' || !gridRef.current) return;
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    const items = gridRef.current.querySelectorAll('[data-compare-col="true"]');
    if (!items.length) return;
    gsap.fromTo(
      items,
      { opacity: 0, y: 10 },
      { opacity: 1, y: 0, duration: 0.32, stagger: 0.06, ease: 'power2.out', clearProps: 'transform' }
    );
  }, [status, columns]);

  // Compute top-10 frequency across all compared columns:
  // Any document appearing in ONLY ONE model's top 10 gets an orange unique marker.
  const { docTop10Presence, uniqueCount } = useMemo(() => {
    const counts = new Map();
    for (const col of columns) {
      const seenInCol = new Set();
      for (const item of col.results.slice(0, 10)) {
        if (!seenInCol.has(item.docId)) {
          seenInCol.add(item.docId);
          counts.set(item.docId, (counts.get(item.docId) || 0) + 1);
        }
      }
    }
    let unique = 0;
    for (const c of counts.values()) {
      if (c === 1) unique += 1;
    }
    return { docTop10Presence: counts, uniqueCount: unique };
  }, [columns]);

  return (
    <section aria-label="Side-by-side model comparison" className="w-full">
      <div className="observatory-grid pb-8 border-b border-[var(--rule)]">
        {/* Left archival rail */}
        <aside className="space-y-3">
          <h1 className="font-serif text-[26px] font-medium leading-[1.2] text-[var(--foreground)]">
            Parallel Soundings
          </h1>
          <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
            Compare top rankings across VSM, LSI, Dense, and Hybrid + Rerank simultaneously.
          </p>
          <div className="pt-2 border-t border-[var(--rule)] space-y-1.5 text-[11px] font-mono text-[var(--foreground-muted)]">
            <div className="flex items-center gap-2">
              <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                <polygon points="5,1 9,5 5,9 1,5" fill="var(--signal)" />
              </svg>
              <span>Unique to one model’s top 10</span>
            </div>
            <p className="opacity-85">Select any reading to trace its rank across columns.</p>
          </div>
        </aside>

        {/* Query line */}
        <div>
          <SearchLine
            query={query}
            onQueryChange={onQueryChange}
            onSubmit={(q) => runCompare(q, dataset, topK)}
            isLoading={status === 'loading'}
            topK={topK}
            onTopKChange={setTopK}
            label="Comparative sounding query"
            placeholder="Compare retrieval models on a single query…"
            submitLabel="Compare models"
          />
        </div>
      </div>

      {/* Status states */}
      {status === 'idle' && (
        <div className="py-16 max-w-[54ch]">
          <p className="font-serif text-lg text-[var(--foreground)]">
            Enter a query above to run four retrieval models side by side.
          </p>
          <p className="mt-2 text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
            Nimbus calls <code>POST /api/compare</code> for the active corpus (<code>{dataset}</code>)
            and flags readings that appear exclusively in a single model’s top 10.
          </p>
        </div>
      )}

      {status === 'loading' && (
        <div className="py-14 flex items-center gap-3 font-mono text-xs text-[var(--foreground-muted)]">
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
          <span>Querying VSM, LSI, Dense, and Hybrid + Rerank via /api/compare…</span>
        </div>
      )}

      {status === 'error' && (
        <div
          role="alert"
          className="my-10 py-6 px-5 border border-[var(--rule-strong)] bg-[var(--surface-subtle)] max-w-[64ch]"
        >
          <p className="text-xs font-mono text-[var(--signal-text)] font-medium">
            Comparison request failed
          </p>
          <p className="mt-2 font-serif text-base text-[var(--foreground)]">{errorMessage}</p>
          <button
            type="button"
            onClick={() => runCompare(submittedQuery || query, dataset, topK)}
            className="mt-4 inline-flex items-center gap-2 py-1.5 px-3 text-xs font-mono border border-[var(--rule-strong)] text-[var(--foreground)] hover:border-signal transition-colors"
          >
            Retry comparison
          </button>
        </div>
      )}

      {status === 'empty' && (
        <div className="py-16">
          <p className="font-serif text-lg text-[var(--foreground)]">
            No readings for this query. Try a broader term.
          </p>
        </div>
      )}

      {status === 'ready' && columns.length > 0 && (
        <div className="pt-6">
          <div className="flex flex-wrap items-baseline justify-between gap-4 pb-4 border-b border-[var(--rule)] text-xs font-mono text-[var(--foreground-muted)]">
            <div>
              <span>{columns.length} models compared</span>
              <span aria-hidden="true" className="mx-2 opacity-50">
                ·
              </span>
              <span>{uniqueCount} unique top-10 documents</span>
            </div>
            {highlightedDocId && (
              <button
                type="button"
                onClick={() => setHighlightedDocId(null)}
                className="text-[var(--signal-text)] hover:underline"
              >
                Tracing Doc #{highlightedDocId} — Clear trace
              </button>
            )}
          </div>

          {/* Columns separated by thin 1px vertical rules */}
          <div
            ref={gridRef}
            className="grid grid-cols-1 obs:grid-cols-2 lg:grid-cols-4 border-b border-[var(--rule)]"
          >
            {columns.map((col, colIdx) => (
              <div
                key={col.model}
                data-compare-col="true"
                className={`py-5 ${
                  colIdx > 0 ? 'border-t obs:border-t-0 obs:border-l border-[var(--rule)]' : ''
                } ${colIdx === 2 ? 'obs:border-t lg:border-t-0 obs:border-l-0 lg:border-l' : ''} ${
                  colIdx === 3 ? 'obs:border-t lg:border-t-0' : ''
                } obs:px-5 first:obs:pl-0 last:lg:pr-0`}
              >
                <div className="flex items-baseline justify-between gap-2 pb-3 mb-3 border-b border-[var(--rule-strong)]">
                  <h2 className="font-mono text-[13px] font-semibold text-[var(--foreground)]">
                    {col.model}
                  </h2>
                  <span className="font-mono text-[11px] text-[var(--foreground-muted)]">
                    {col.results.length} hits
                  </span>
                </div>

                {col.results.length === 0 ? (
                  <p className="py-6 text-xs font-mono text-[var(--foreground-muted)]">
                    No readings returned.
                  </p>
                ) : (
                  <ol className="divide-y divide-[var(--rule)]">
                    {col.results.map((item) => {
                      const inTop10 = item.rank <= 10;
                      const isUnique = inTop10 && docTop10Presence.get(item.docId) === 1;
                      const sharedCount = docTop10Presence.get(item.docId) || 0;
                      const isSelected = highlightedDocId === item.docId;
                      const snippetSegments = tokenizeSnippetForHighlight(
                        item.snippet.slice(0, 140),
                        submittedQuery
                      );

                      return (
                        <li
                          key={`${col.model}-${item.docId}-${item.rank}`}
                          className={`py-3.5 transition-colors ${
                            isSelected ? 'bg-[var(--highlight-bg)] px-2 -mx-2' : ''
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() =>
                              setHighlightedDocId((prev) =>
                                prev === item.docId ? null : item.docId
                              )
                            }
                            aria-pressed={isSelected}
                            className="w-full text-left group"
                          >
                            <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                              <div className="flex items-center gap-2 min-w-0">
                                <span className="text-[var(--foreground)] font-medium">
                                  {String(item.rank).padStart(2, '0')}
                                </span>
                                <span className="text-[var(--foreground-muted)] truncate">
                                  #{item.docId}
                                </span>
                                {isUnique && (
                                  <span
                                    className="inline-flex items-center gap-1 text-[var(--signal-text)] font-medium shrink-0"
                                    title="Appears only in this model's top 10"
                                  >
                                    <svg
                                      width="8"
                                      height="8"
                                      viewBox="0 0 10 10"
                                      aria-hidden="true"
                                    >
                                      <polygon points="5,1 9,5 5,9 1,5" fill="var(--signal)" />
                                    </svg>
                                    <span>Unique</span>
                                  </span>
                                )}
                              </div>
                              <span className="text-[var(--foreground-muted)] shrink-0">
                                {item.score.toFixed(3)}
                              </span>
                            </div>

                            <h3 className="mt-1.5 font-serif text-[15px] leading-[1.35] text-[var(--foreground)] group-hover:underline">
                              {item.title}
                            </h3>

                            {snippetSegments.length > 0 && (
                              <p className="mt-1 font-serif text-xs leading-[1.55] text-[var(--foreground-muted)] line-clamp-3">
                                {snippetSegments.map((seg, sIdx) =>
                                  seg.match ? (
                                    <mark
                                      key={sIdx}
                                      className="bg-[var(--highlight-bg)] text-[var(--foreground)]"
                                    >
                                      {seg.text}
                                    </mark>
                                  ) : (
                                    <span key={sIdx}>{seg.text}</span>
                                  )
                                )}
                              </p>
                            )}

                            {!isUnique && sharedCount > 1 && (
                              <p className="mt-1.5 text-[10px] font-mono text-[var(--foreground-muted)]">
                                Shared by {sharedCount}/{columns.length} models
                              </p>
                            )}
                          </button>
                        </li>
                      );
                    })}
                  </ol>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
