import { useEffect, useId, useRef, useState } from 'react';
import * as d3 from 'd3';
import WhyDrawer from './WhyDrawer.jsx';
import { tokenizeSnippetForHighlight } from '../lib/api.js';

function AltitudeBar({ normalizedScore, theme }) {
  const containerRef = useRef(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return undefined;

    const draw = () => {
      const width = Math.max(120, Math.round(container.clientWidth || 220));
      const height = 18;
      const padLeft = 2;
      const padRight = 6;
      const innerWidth = Math.max(40, width - padLeft - padRight);
      const baselineY = 10;

      const rootStyles = getComputedStyle(document.documentElement);
      const ruleColor = rootStyles.getPropertyValue('--rule-strong').trim() || '#0B1B2B';
      const skyColor = rootStyles.getPropertyValue('--sky').trim() || '#6B8FA8';
      const signalColor = rootStyles.getPropertyValue('--signal').trim() || '#E8590C';

      const clamped = Math.max(0, Math.min(1, Number(normalizedScore) || 0));
      const x = d3.scaleLinear().domain([0, 1]).range([padLeft, padLeft + innerWidth]);

      const svg = d3
        .select(container)
        .selectAll('svg')
        .data([null])
        .join('svg')
        .attr('width', width)
        .attr('height', height)
        .attr('viewBox', `0 0 ${width} ${height}`)
        .attr('class', 'aerological-chart block overflow-visible')
        .attr('role', 'img')
        .attr('aria-label', `Normalized score altitude ${(clamped * 100).toFixed(1)} percent`);

      svg.selectAll('*').remove();

      // Hairline instrument scale track
      svg
        .append('line')
        .attr('x1', x(0))
        .attr('x2', x(1))
        .attr('y1', baselineY)
        .attr('y2', baselineY)
        .attr('stroke', ruleColor)
        .attr('stroke-opacity', 0.45)
        .attr('stroke-width', 1);

      // Calibrated quarter tick marks (0.0, 0.25, 0.5, 0.75, 1.0)
      const ticks = [0, 0.25, 0.5, 0.75, 1];
      svg
        .selectAll('line.altitude-tick')
        .data(ticks)
        .join('line')
        .attr('class', 'altitude-tick')
        .attr('x1', (d) => x(d))
        .attr('x2', (d) => x(d))
        .attr('y1', (d) => (d === 0 || d === 0.5 || d === 1 ? baselineY - 3.5 : baselineY - 2))
        .attr('y2', (d) => (d === 0 || d === 0.5 || d === 1 ? baselineY + 3.5 : baselineY + 2))
        .attr('stroke', ruleColor)
        .attr('stroke-opacity', 0.55)
        .attr('stroke-width', 1);

      // Horizontal altitude reading line
      svg
        .append('line')
        .attr('x1', x(0))
        .attr('x2', x(clamped))
        .attr('y1', baselineY)
        .attr('y2', baselineY)
        .attr('stroke', clamped >= 0.75 ? signalColor : skyColor)
        .attr('stroke-width', 2);

      // Endpoint calibration marker
      svg
        .append('circle')
        .attr('cx', x(clamped))
        .attr('cy', baselineY)
        .attr('r', 2.75)
        .attr('fill', clamped >= 0.75 ? signalColor : skyColor);
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [normalizedScore, theme]);

  return <div ref={containerRef} className="w-full" />;
}

const PREVIEW_LIMIT = 500;

export default function ResultRow({ result, query, model, theme }) {
  const [expanded, setExpanded] = useState(false);
  const [showFull, setShowFull] = useState(false);
  const drawerId = useId();
  const fullText = result.snippet || '';
  const isTruncated = fullText.length > PREVIEW_LIMIT;
  const displayText =
    !showFull && isTruncated
      ? `${fullText.slice(0, PREVIEW_LIMIT).trimEnd()}…`
      : fullText;
  const segments = tokenizeSnippetForHighlight(displayText, query);
  
  return (
    <article
      data-result-row="true"
      className="py-6 border-b border-[var(--rule)]"
    >
      <div className="grid grid-cols-1 obs:grid-cols-[56px_minmax(0,1fr)_196px] gap-y-3 obs:gap-x-6 items-start">
        {/* Monospace rank & document index */}
        <div className="flex obs:flex-col items-baseline gap-3 obs:gap-1 font-mono">
          <span className="text-base font-medium text-[var(--foreground)]">
            {String(result.rank).padStart(2, '0')}
          </span>
          <span className="text-[11px] text-[var(--foreground-muted)] truncate max-w-[120px] obs:max-w-[56px]">
            #{result.docId}
          </span>
        </div>
      {/* Serif title & safely highlighted snippet */}
              <div className="min-w-0">
                {result.dataset && (
                  <span className="inline-block mb-1 text-[10px] font-mono uppercase tracking-wider px-1.5 py-0.5 border border-[var(--rule-strong)] text-[var(--foreground-muted)]">
                    {result.dataset.replace('beir/', '').replace('/test', '')}
                  </span>
                )}
                <h3 className="font-serif text-[19px] font-medium leading-[1.35] text-[var(--foreground)]">
                  {result.title}
                </h3>
                

          {segments.length > 0 && (
            <p className="mt-2 font-serif text-[15px] leading-[1.65] text-[var(--foreground-muted)] max-w-[68ch]">
              {segments.map((seg, idx) =>
                seg.match ? (
                  <mark
                    key={idx}
                    className="bg-[var(--highlight-bg)] text-[var(--foreground)] font-medium px-0.5"
                  >
                    {seg.text}
                  </mark>
                ) : (
                  <span key={idx}>{seg.text}</span>
                )
              )}
            </p>
          )}

        <div className="mt-3.5 flex items-center gap-4">
            {isTruncated && (
              <button
                type="button"
                onClick={() => setShowFull((prev) => !prev)}
                className="text-xs font-mono text-[var(--signal-text)] hover:underline transition-colors"
              >
                {showFull ? 'View less' : 'View more'}
              </button>
            )}
            <button
              type="button"
              onClick={() => setExpanded((prev) => !prev)}
              aria-expanded={expanded}
              aria-controls={drawerId}
              className="inline-flex items-center gap-1.5 text-xs font-mono text-[var(--foreground-muted)] hover:text-[var(--foreground)] transition-colors"
            >
              <span>Why this result?</span>
              <svg
                width="12"
                height="12"
                viewBox="0 0 12 12"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.25"
                aria-hidden="true"
                className={`transition-transform duration-200 ${expanded ? 'rotate-180' : ''}`}
              >
                <polyline points="2.5,4.25 6,7.75 9.5,4.25" />
              </svg>
            </button>
          </div>
        </div>

        {/* Normalized score & D3 altitude bar */}
        <div className="w-full obs:pt-1">
          <div className="flex items-baseline justify-between gap-2 font-mono mb-1.5">
            <span className="text-[11px] text-[var(--foreground-muted)]">Altitude</span>
            <span className="text-xs font-medium text-[var(--foreground)]">
              {result.normalizedScore.toFixed(3)}
            </span>
          </div>
          <AltitudeBar normalizedScore={result.normalizedScore} theme={theme} />
          <div className="mt-1 flex items-center justify-between text-[10px] font-mono text-[var(--foreground-muted)]">
            <span>0.0</span>
            <span>raw {result.score.toFixed(4)}</span>
            <span>1.0</span>
          </div>
        </div>
      </div>

      <WhyDrawer isOpen={expanded} drawerId={drawerId} model={model} result={result} />
    </article>
  );
}
