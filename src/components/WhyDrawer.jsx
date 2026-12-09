import { useEffect, useRef } from 'react';
import gsap from 'gsap';

export default function WhyDrawer({ isOpen, drawerId, model, result }) {
  const containerRef = useRef(null);
  const contentRef = useRef(null);

  useEffect(() => {
    const el = containerRef.current;
    const inner = contentRef.current;
    if (!el || !inner) return;

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (isOpen) {
      const targetHeight = inner.scrollHeight;
      if (prefersReduced) {
        gsap.set(el, { height: 'auto', opacity: 1 });
      } else {
        gsap.killTweensOf(el);
        gsap.fromTo(
          el,
          { height: 0, opacity: 0 },
          {
            height: targetHeight,
            opacity: 1,
            duration: 0.28,
            ease: 'power2.out',
            onComplete: () => gsap.set(el, { height: 'auto' }),
          }
        );
      }
    } else if (prefersReduced) {
      gsap.set(el, { height: 0, opacity: 0 });
    } else {
      gsap.killTweensOf(el);
      gsap.to(el, {
        height: 0,
        opacity: 0,
        duration: 0.2,
        ease: 'power2.in',
      });
    }
  }, [isOpen]);

  const explanation = result?.explanation || {};
  const matchingTerms = explanation.matchingTerms;
  const latentConcepts = explanation.latentConcepts;
  const notes = explanation.notes;

  const isVsm = model === 'VSM';
  const isLsi = model === 'LSI';

  const maxTermWeight =
    Array.isArray(matchingTerms) && matchingTerms.length > 0
      ? Math.max(...matchingTerms.map((t) => Math.abs(t.weight ?? 0)), 1e-6)
      : 1;

  const maxConceptWeight =
    Array.isArray(latentConcepts) && latentConcepts.length > 0
      ? Math.max(...latentConcepts.map((c) => Math.abs(c.weight ?? 0)), 1e-6)
      : 1;

  return (
    <div
      id={drawerId}
      ref={containerRef}
      aria-hidden={!isOpen}
      className="overflow-hidden"
      style={{ height: 0, opacity: 0 }}
    >
      <div
        ref={contentRef}
        className="mt-4 pt-4 border-t border-[var(--rule)] bg-[var(--surface-subtle)] px-4 py-4"
      >
        <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-[var(--rule)]">
          <span className="text-xs font-mono text-[var(--foreground)] font-medium">
            Diagnostic trace · {model}
          </span>
          <span className="text-xs font-mono text-[var(--foreground-muted)]">
            Doc {result.docId} · Raw score {result.score.toFixed(4)}
            {result.scoreNormalizedClientSide ? ' (bar batch-normalized)' : ''}
          </span>
        </div>

        {/* VSM: Matching Terms */}
        {isVsm && (
          <div className="mt-3">
            <h4 className="text-xs font-mono text-[var(--foreground-muted)] mb-2.5">
              Matching TF-IDF terms
            </h4>
            {Array.isArray(matchingTerms) && matchingTerms.length > 0 ? (
              <div className="space-y-2">
                {matchingTerms.map((item, idx) => {
                  const pct =
                    item.weight !== null
                      ? Math.min(100, (Math.abs(item.weight) / maxTermWeight) * 100)
                      : 0;
                  return (
                    <div
                      key={`${item.term}-${idx}`}
                      className="grid grid-cols-[120px_1fr_72px] items-center gap-3 text-xs font-mono"
                    >
                      <span className="truncate text-[var(--foreground)]">{item.term}</span>
                      <div className="h-[2px] w-full bg-[var(--rule)] relative">
                        <div
                          className="h-[2px] bg-signal"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="text-right text-[var(--foreground-muted)]">
                        {item.weight !== null ? item.weight.toFixed(4) : '—'}
                      </span>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                Term-level weights unavailable: the backend response for{' '}
                <code>POST /api/search</code> did not include{' '}
                <code>explanation.matching_terms</code>.
              </p>
            )}
          </div>
        )}

        {/* LSI: Latent Concepts */}
        {isLsi && (
          <div className="mt-3">
            <h4 className="text-xs font-mono text-[var(--foreground-muted)] mb-2.5">
              Contributing latent SVD concepts
            </h4>
            {Array.isArray(latentConcepts) && latentConcepts.length > 0 ? (
              <div className="space-y-2.5">
                {latentConcepts.map((concept, idx) => {
                  const pct =
                    concept.weight !== null
                      ? Math.min(100, (Math.abs(concept.weight) / maxConceptWeight) * 100)
                      : 0;
                  return (
                    <div key={`dim-${concept.dimension}-${idx}`} className="space-y-1">
                      <div className="grid grid-cols-[110px_1fr_72px] items-center gap-3 text-xs font-mono">
                        <span className="text-[var(--foreground)]">
                          Dim σ<sub>{concept.dimension}</sub>
                        </span>
                        <div className="h-[2px] w-full bg-[var(--rule)]">
                          <div
                            className="h-[2px] bg-sky"
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span className="text-right text-[var(--foreground-muted)]">
                          {concept.weight !== null ? concept.weight.toFixed(4) : '—'}
                        </span>
                      </div>
                      {concept.topTerms.length > 0 && (
                        <p className="text-[11px] font-mono text-[var(--foreground-muted)] pl-[122px]">
                          {concept.topTerms.join(' · ')}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                Latent concept decomposition unavailable: the backend response for{' '}
                <code>POST /api/search</code> did not include{' '}
                <code>explanation.latent_concepts</code>.
              </p>
            )}
          </div>
        )}

        {/* Dense, Hybrid, Hybrid + Reranker */}
        {!isVsm && !isLsi && (
          <div className="mt-3 space-y-2">
            {Array.isArray(matchingTerms) && matchingTerms.length > 0 && (
              <div>
                <h4 className="text-xs font-mono text-[var(--foreground-muted)] mb-1.5">
                  Lexical overlap terms
                </h4>
                <p className="text-xs font-mono text-[var(--foreground)]">
                  {matchingTerms.map((t) => t.term).join(' · ')}
                </p>
              </div>
            )}
            {notes ? (
              <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                {notes}
              </p>
            ) : (
              (!Array.isArray(matchingTerms) || matchingTerms.length === 0) && (
                <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                  Detailed attribution unavailable: the backend response for{' '}
                  <code>POST /api/search</code> did not supply an <code>explanation</code> payload
                  for {model}.
                </p>
              )
            )}
          </div>
        )}
      </div>
    </div>
  );
}
