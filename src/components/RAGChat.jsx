import { useEffect, useRef, useState } from 'react';
import { DATASETS } from '../lib/api.js';

// Uses the Vite proxy (/api -> http://localhost:8000) by default.
const API = import.meta.env.VITE_API_URL || '';

const ABSTAIN_MESSAGES = {
  low_retrieval_confidence:
    "No sufficiently relevant passages were found in this archive for that question.",
  model_insufficient_evidence:
    "The retrieved passages don't contain enough information to answer reliably.",
};

const GROUNDING_COLOR = {
  good: 'text-[#2e9e5b]',
  mid: 'text-[#d99a00]',
  low: 'text-[#dc3545]',
};

export default function RAGChat({ dataset, query, onQueryChange }) {
  const [topK, setTopK] = useState(5);

  const [loading, setLoading] = useState(false);
  const [sources, setSources] = useState([]);
  const [answer, setAnswer] = useState('');
  const [grounding, setGrounding] = useState(null);
  const [related, setRelated] = useState([]);
  const [abstain, setAbstain] = useState(null);
  const [error, setError] = useState('');
  const [retrievalMs, setRetrievalMs] = useState(null);
  const [latencyMs, setLatencyMs] = useState(null);
  const [activeSource, setActiveSource] = useState(null);
  const [showChecks, setShowChecks] = useState(false);
  const [asked, setAsked] = useState('');

  const abortRef = useRef(null);
  const sourceRefs = useRef({});

  const datasetMeta = DATASETS.find((d) => d.id === dataset) || DATASETS[0];

  function reset() {
    setSources([]);
    setAnswer('');
    setGrounding(null);
    setRelated([]);
    setAbstain(null);
    setError('');
    setRetrievalMs(null);
    setLatencyMs(null);
    setActiveSource(null);
    setShowChecks(false);
  }

  // Cancel in-flight request on unmount, and clear stale output when dataset changes
  useEffect(() => () => abortRef.current?.abort(), []);
  useEffect(() => {
    abortRef.current?.abort();
    setLoading(false);
    setAsked('');
    reset();
  }, [dataset]);

  function handleEvent(raw) {
    let event = 'message';
    let data = '';
    for (const line of raw.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) data += line.slice(5).trim();
    }
    if (!data) return;

    const payload = JSON.parse(data);
    switch (event) {
      case 'sources':
        setSources(payload.results);
        setRetrievalMs(payload.retrieval_ms);
        break;
      case 'token':
        setAnswer((prev) => prev + payload);
        break;
      case 'grounding':
        setGrounding(payload);
        break;
      case 'related':
        setRelated(payload);
        break;
      case 'abstain':
        setAbstain(payload.reason);
        break;
      case 'error':
        setError(payload.message);
        break;
      case 'done':
        setLatencyMs(payload.latency_ms);
        break;
      default:
        break;
    }
  }

  async function ask(q = query) {
    const text = String(q ?? '').trim();
    if (!text) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    onQueryChange(text);
    setAsked(text);
    reset();
    setLoading(true);

    try {
      const res = await fetch(`${API}/api/answer/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: text, dataset, top_k: topK }),
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(`Server error (${res.status})`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop();
        events.forEach(handleEvent);
      }
    } catch (e) {
      if (e?.name !== 'AbortError') setError(e?.message || 'Request failed.');
    } finally {
      setLoading(false);
    }
  }

  function jumpToSource(n) {
    setActiveSource(n);
    sourceRefs.current[n]?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  // Turn "[1]" markers in the streamed text into clickable citation marks
  function renderAnswer(text) {
    return text.split(/(\[\d+\])/g).map((part, i) => {
      const m = part.match(/^\[(\d+)\]$/);
      if (!m) return <span key={i}>{part}</span>;
      const n = Number(m[1]);
      return (
        <button
          key={i}
          type="button"
          onClick={() => jumpToSource(n)}
          title={`Jump to reading ${n}`}
          className="mx-0.5 px-1 align-super font-mono text-[10px] leading-none border border-[var(--rule-strong)] text-[var(--signal-text)] hover:border-signal transition-colors"
        >
          {n}
        </button>
      );
    });
  }

  const groundingPct = grounding ? Math.round(grounding.grounding * 100) : null;
  const groundingLevel =
    groundingPct === null ? null : groundingPct >= 80 ? 'good' : groundingPct >= 50 ? 'mid' : 'low';

  const hasOutput = loading || answer || abstain;

  return (
    <section aria-label="Retrieval-augmented answers" className="w-full">
      {/* Question input */}
      <div className="observatory-grid pb-8 border-b border-[var(--rule)]">
        <aside className="space-y-2.5">
          <h1 className="font-serif text-[26px] font-medium leading-[1.2] text-[var(--foreground)]">
            Ask TREX
          </h1>
          <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
            {datasetMeta.label} · grounded answers with citations
          </p>
        </aside>

        <form
          className="min-w-0 flex flex-wrap items-end gap-4"
          onSubmit={(e) => {
            e.preventDefault();
            ask();
          }}
        >
          <input
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            placeholder="Ask a question about the archive…"
            aria-label="Question"
            className="flex-1 min-w-[240px] bg-transparent py-2 font-serif text-xl text-[var(--foreground)] border-b border-[var(--rule-strong)] focus:border-signal outline-none placeholder:text-[var(--foreground-muted)]"
          />
          <label className="flex items-center gap-2 text-xs font-mono text-[var(--foreground-muted)]">
            Sources
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="bg-transparent py-1 px-1 border border-[var(--rule-strong)] text-[var(--foreground)]"
            >
              {[3, 5, 8].map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </label>
          <button
            type="submit"
            disabled={loading || !String(query).trim()}
            className="py-1.5 px-4 text-xs font-mono border border-[var(--rule-strong)] text-[var(--foreground)] hover:border-signal transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {loading ? 'Synthesizing…' : 'Ask'}
          </button>
        </form>
      </div>

      {/* Output */}
      <div className="observatory-grid pt-8">
        <aside className="space-y-4 text-xs font-mono text-[var(--foreground-muted)]">
          <div>
            <div className="text-[11px] opacity-80">Mode</div>
            <div className="mt-1 text-[var(--foreground)] font-medium">Hybrid + Reranker → LLM</div>
          </div>

          {(retrievalMs !== null || latencyMs !== null || groundingPct !== null) && (
            <div className="pt-3 border-t border-[var(--rule)] space-y-2">
              {retrievalMs !== null && (
                <div>
                  <span className="opacity-80">Retrieval: </span>
                  <span className="text-[var(--foreground)]">{retrievalMs.toFixed(0)} ms</span>
                </div>
              )}
              {latencyMs !== null && (
                <div>
                  <span className="opacity-80">Total: </span>
                  <span className="text-[var(--foreground)]">{(latencyMs / 1000).toFixed(1)} s</span>
                </div>
              )}
              {groundingPct !== null && (
                <div>
                  <span className="opacity-80">Grounding: </span>
                  <button
                    type="button"
                    onClick={() => setShowChecks((s) => !s)}
                    title="Click to see per-sentence support checks"
                    className={`font-medium underline decoration-dotted underline-offset-2 ${GROUNDING_COLOR[groundingLevel]}`}
                  >
                    {groundingPct}%
                  </button>
                </div>
              )}
            </div>
          )}
        </aside>

        <div className="min-w-0">
          {!hasOutput && !error && (
            <div className="py-10 max-w-[56ch]">
              <p className="font-serif text-lg text-[var(--foreground)] leading-relaxed">
                Pose a question and Nimbus will retrieve the most relevant readings from the{' '}
                {datasetMeta.label} archive, then write a short answer citing them.
              </p>
              <p className="mt-2.5 text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                Streamed from <code>POST /api/answer/stream</code>. Every citation is checked
                against its source, and Nimbus declines to answer when the evidence is weak.
              </p>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="my-4 py-6 px-5 border border-[var(--rule-strong)] bg-[var(--surface-subtle)] max-w-[62ch]"
            >
              <p className="text-xs font-mono text-[var(--signal-text)] font-medium">
                Synthesis failed
              </p>
              <p className="mt-2 font-serif text-base text-[var(--foreground)]">{error}</p>
            </div>
          )}

          {hasOutput && (
            <div aria-live="polite" className="max-w-[72ch]">
              <div className="pb-3 border-b border-[var(--rule-strong)] text-[11px] font-mono text-[var(--foreground-muted)]">
                Answer for “{asked}”
              </div>

              <div className="mt-5 border-l-2 border-signal pl-4">
                {abstain ? (
                  <p className="font-serif text-lg italic text-[var(--foreground-muted)] leading-relaxed">
                    {ABSTAIN_MESSAGES[abstain] || 'No reliable answer found.'}
                  </p>
                ) : (
                  <p className="font-serif text-lg text-[var(--foreground)] leading-relaxed">
                    {renderAnswer(answer)}
                    {loading && (
                      <span className="inline-block w-[7px] h-[1em] ml-0.5 align-text-bottom bg-signal animate-pulse" />
                    )}
                  </p>
                )}
              </div>

              {grounding && grounding.uncited_sentences > 0 && (
                <p className="mt-3 text-xs font-mono text-[var(--foreground-muted)]">
                  {grounding.uncited_sentences} sentence(s) carried no citation.
                </p>
              )}

              {showChecks && grounding && (
                <ul className="mt-4 space-y-1.5">
                  {grounding.checks.map((c, i) => (
                    <li
                      key={i}
                      className={`pl-3 py-1 border-l-2 text-sm font-serif text-[var(--foreground)] ${
                        c.supported ? 'border-[#2e9e5b]' : 'border-[#dc3545]'
                      }`}
                    >
                      <span className="font-mono text-xs">[{c.source}]</span> {c.sentence}
                      <span className="ml-2 font-mono text-[11px] text-[var(--foreground-muted)]">
                        support {Math.round(c.support * 100)}%
                      </span>
                    </li>
                  ))}
                </ul>
              )}

              {related.length > 0 && (
                <div className="mt-6">
                  <div className="text-[11px] font-mono text-[var(--foreground-muted)]">
                    Related soundings
                  </div>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {related.map((r) => (
                      <button
                        key={r}
                        type="button"
                        onClick={() => ask(r)}
                        className="py-1 px-3 text-xs font-mono border border-[var(--rule-strong)] text-[var(--foreground)] hover:border-signal transition-colors"
                      >
                        {r}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {sources.length > 0 && (
            <div className="mt-10">
              <div className="pb-3 border-b border-[var(--rule-strong)] flex items-baseline justify-between gap-4 text-[11px] font-mono text-[var(--foreground-muted)]">
                <span>Cited readings</span>
                <span>Reranker confidence</span>
              </div>

              {sources.map((s) => (
                <article
                  key={s.doc_id}
                  ref={(el) => (sourceRefs.current[s.rank] = el)}
                  className={`py-4 px-2 -mx-2 border-b border-[var(--rule)] transition-colors ${
                    activeSource === s.rank ? 'bg-[var(--surface-subtle)]' : ''
                  }`}
                >
                  <div className="flex items-baseline gap-3 text-xs font-mono text-[var(--foreground-muted)]">
                    <span className="text-[var(--signal-text)] font-medium">[{s.rank}]</span>
                    <span className="text-[var(--foreground)]">Doc {s.doc_id}</span>
                    <span className="ml-auto">{Math.round(s.relevance * 100)}%</span>
                  </div>
                  {/* snippet_html is HTML-escaped by the backend; only <mark> tags are added */}
                  <p
                    className="mt-2 font-serif text-base leading-relaxed text-[var(--foreground)] [&_mark]:bg-transparent [&_mark]:text-[var(--signal-text)] [&_mark]:font-medium"
                    dangerouslySetInnerHTML={{ __html: s.snippet_html }}
                  />
                </article>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}