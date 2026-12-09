import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as d3 from 'd3';
import { fetchEvaluation } from '../lib/api.js';

const STAGE_ORDER = [
  { key: 'VSM', label: 'VSM' },
  { key: 'LSI', label: 'LSI' },
  { key: 'Hybrid', label: 'Hybrid' },
  { key: 'Hybrid + Reranker', label: 'Rerank' },
];

function PrecisionRecallChart({ prCurves, theme }) {
  const containerRef = useRef(null);
  const [hoverInfo, setHoverInfo] = useState(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !prCurves || prCurves.length === 0) return undefined;

    const draw = () => {
      const width = Math.max(300, Math.round(container.clientWidth || 560));
      const height = 280;
      const margin = { top: 22, right: 112, bottom: 44, left: 52 };
      const innerW = Math.max(120, width - margin.left - margin.right);
      const innerH = height - margin.top - margin.bottom;

      const styles = getComputedStyle(document.documentElement);
      const fg = styles.getPropertyValue('--foreground').trim() || '#0B1B2B';
      const muted = styles.getPropertyValue('--foreground-muted').trim() || '#0B1B2B';
      const rule = styles.getPropertyValue('--rule').trim() || '#0B1B2B';
      const sky = styles.getPropertyValue('--sky').trim() || '#6B8FA8';
      const signal = styles.getPropertyValue('--signal').trim() || '#E8590C';

      const seriesStyle = (model) => {
        if (model === 'Hybrid + Reranker') return { color: signal, dash: null, width: 1.75 };
        if (model === 'Hybrid') return { color: fg, dash: null, width: 1.4 };
        if (model === 'Dense') return { color: sky, dash: null, width: 1.4 };
        if (model === 'LSI') return { color: sky, dash: '4,3', width: 1.25 };
        return { color: muted, dash: '2,3', width: 1.2 };
      };

      const svg = d3
        .select(container)
        .selectAll('svg')
        .data([null])
        .join('svg')
        .attr('width', width)
        .attr('height', height)
        .attr('viewBox', `0 0 ${width} ${height}`)
        .attr('class', 'aerological-chart block w-full')
        .attr('role', 'img')
        .attr('aria-label', 'Precision-Recall curve across retrieval models');

      svg.selectAll('*').remove();

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const x = d3.scaleLinear().domain([0, 1]).range([0, innerW]);
      const y = d3.scaleLinear().domain([0, 1]).range([innerH, 0]);

      // Hairline aerological grid
      const gridTicks = [0.2, 0.4, 0.6, 0.8, 1.0];
      g.selectAll('line.grid-y')
        .data(gridTicks)
        .join('line')
        .attr('x1', 0)
        .attr('x2', innerW)
        .attr('y1', (d) => y(d))
        .attr('y2', (d) => y(d))
        .attr('stroke', rule)
        .attr('stroke-width', 1);

      g.selectAll('line.grid-x')
        .data(gridTicks)
        .join('line')
        .attr('x1', (d) => x(d))
        .attr('x2', (d) => x(d))
        .attr('y1', 0)
        .attr('y2', innerH)
        .attr('stroke', rule)
        .attr('stroke-width', 1);

      // Axes with crisp 4px ticks
      const xAxis = d3.axisBottom(x).ticks(5).tickSize(4).tickPadding(8).tickFormat(d3.format('.1f'));
      const yAxis = d3.axisLeft(y).ticks(5).tickSize(4).tickPadding(8).tickFormat(d3.format('.1f'));

      const gx = g.append('g').attr('transform', `translate(0,${innerH})`).call(xAxis);
      gx.select('.domain').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gx.selectAll('line').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gx.selectAll('text').attr('fill', muted).attr('font-size', 10);

      const gy = g.append('g').call(yAxis);
      gy.select('.domain').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gy.selectAll('line').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gy.selectAll('text').attr('fill', muted).attr('font-size', 10);

      // Axis labels
      g.append('text')
        .attr('x', innerW / 2)
        .attr('y', innerH + 34)
        .attr('text-anchor', 'middle')
        .attr('fill', muted)
        .attr('font-size', 10)
        .text('Recall');

      g.append('text')
        .attr('transform', 'rotate(-90)')
        .attr('x', -innerH / 2)
        .attr('y', -38)
        .attr('text-anchor', 'middle')
        .attr('fill', muted)
        .attr('font-size', 10)
        .text('Precision');

      const lineGen = d3
        .line()
        .x((d) => x(d.recall))
        .y((d) => y(d.precision));

      // Draw each curve + endpoint annotation
      const labelPositions = [];
      prCurves.forEach((series) => {
        const st = seriesStyle(series.model);
        g.append('path')
          .datum(series.points)
          .attr('fill', 'none')
          .attr('stroke', st.color)
          .attr('stroke-width', st.width)
          .attr('stroke-dasharray', st.dash || null)
          .attr('d', lineGen);

        g.selectAll(null)
          .data(series.points)
          .join('circle')
          .attr('cx', (d) => x(d.recall))
          .attr('cy', (d) => y(d.precision))
          .attr('r', 2)
          .attr('fill', st.color);

        const last = series.points[series.points.length - 1];
        if (last) {
          labelPositions.push({
            model: series.model,
            x: x(last.recall) + 7,
            y: y(last.precision),
            color: st.color,
          });
        }
      });

      // Simple vertical de-collision for right-margin annotations
      labelPositions.sort((a, b) => a.y - b.y);
      for (let i = 1; i < labelPositions.length; i += 1) {
        if (labelPositions[i].y - labelPositions[i - 1].y < 13) {
          labelPositions[i].y = labelPositions[i - 1].y + 13;
        }
      }
      labelPositions.forEach((lbl) => {
        g.append('text')
          .attr('x', lbl.x)
          .attr('y', Math.min(innerH - 2, Math.max(8, lbl.y + 3)))
          .attr('fill', lbl.color)
          .attr('font-size', 10)
          .text(lbl.model);
      });

      // Interactive hairline crosshair probe
      const probeLine = g
        .append('line')
        .attr('y1', 0)
        .attr('y2', innerH)
        .attr('stroke', signal)
        .attr('stroke-width', 1)
        .attr('stroke-dasharray', '2,2')
        .style('opacity', 0);

      g.append('rect')
        .attr('width', innerW)
        .attr('height', innerH)
        .attr('fill', 'transparent')
        .style('cursor', 'crosshair')
        .on('mousemove', (event) => {
          const [mx] = d3.pointer(event);
          const targetRecall = Math.max(0, Math.min(1, x.invert(mx)));
          probeLine.attr('x1', mx).attr('x2', mx).style('opacity', 0.8);

          const readings = prCurves.map((series) => {
            let closest = series.points[0];
            let bestDist = Infinity;
            for (const pt of series.points) {
              const dist = Math.abs(pt.recall - targetRecall);
              if (dist < bestDist) {
                bestDist = dist;
                closest = pt;
              }
            }
            return { model: series.model, precision: closest.precision };
          });

          setHoverInfo({ recall: targetRecall, readings });
        })
        .on('mouseleave', () => {
          probeLine.style('opacity', 0);
          setHoverInfo(null);
        });
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [prCurves, theme]);

  return (
    <div>
      <div ref={containerRef} className="w-full" />
      <div className="mt-2 min-h-[20px] text-[11px] font-mono text-[var(--foreground-muted)]">
        {hoverInfo ? (
          <span>
            Recall {hoverInfo.recall.toFixed(2)} ·{' '}
            {hoverInfo.readings.map((r) => `${r.model}: ${r.precision.toFixed(3)}`).join(' · ')}
          </span>
        ) : (
          <span>Move cursor across the plot to sample precision at recall intervals.</span>
        )}
      </div>
    </div>
  );
}

function StageMapGainChart({ metrics, theme }) {
  const containerRef = useRef(null);

  const stages = useMemo(() => {
    const byModel = new Map(metrics.map((m) => [m.model, m]));
    return STAGE_ORDER.map((stage) => {
      const row = byModel.get(stage.key);
      return row ? { ...stage, map: row.map } : null;
    }).filter(Boolean);
  }, [metrics]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || stages.length === 0) return undefined;

    const draw = () => {
      const width = Math.max(280, Math.round(container.clientWidth || 540));
      const height = 250;
      const margin = { top: 34, right: 32, bottom: 44, left: 52 };
      const innerW = Math.max(120, width - margin.left - margin.right);
      const innerH = height - margin.top - margin.bottom;

      const styles = getComputedStyle(document.documentElement);
      const fg = styles.getPropertyValue('--foreground').trim() || '#0B1B2B';
      const muted = styles.getPropertyValue('--foreground-muted').trim() || '#0B1B2B';
      const rule = styles.getPropertyValue('--rule').trim() || '#0B1B2B';
      const sky = styles.getPropertyValue('--sky').trim() || '#6B8FA8';
      const signal = styles.getPropertyValue('--signal').trim() || '#E8590C';
      const signalText = styles.getPropertyValue('--signal-text').trim() || signal;

      const svg = d3
        .select(container)
        .selectAll('svg')
        .data([null])
        .join('svg')
        .attr('width', width)
        .attr('height', height)
        .attr('viewBox', `0 0 ${width} ${height}`)
        .attr('class', 'aerological-chart block w-full')
        .attr('role', 'img')
        .attr('aria-label', 'Stage-by-stage MAP improvement from VSM to LSI to Hybrid to Rerank');

      svg.selectAll('*').remove();

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const maxVal = d3.max(stages, (d) => d.map) || 0.5;
      const yUpper = Math.min(1, Math.ceil((maxVal * 1.25) * 10) / 10 || 0.5);

      const x = d3
        .scalePoint()
        .domain(stages.map((s) => s.label))
        .range([24, innerW - 24]);

      const y = d3.scaleLinear().domain([0, yUpper]).range([innerH, 0]);

      // Horizontal reference ticks
      const yTicks = y.ticks(4);
      g.selectAll('line.map-grid')
        .data(yTicks)
        .join('line')
        .attr('x1', 0)
        .attr('x2', innerW)
        .attr('y1', (d) => y(d))
        .attr('y2', (d) => y(d))
        .attr('stroke', rule)
        .attr('stroke-width', 1);

      const xAxis = d3.axisBottom(x).tickSize(4).tickPadding(10);
      const yAxis = d3.axisLeft(y).ticks(4).tickSize(4).tickPadding(8).tickFormat(d3.format('.2f'));

      const gx = g.append('g').attr('transform', `translate(0,${innerH})`).call(xAxis);
      gx.select('.domain').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gx.selectAll('line').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gx.selectAll('text').attr('fill', fg).attr('font-size', 11);

      const gy = g.append('g').call(yAxis);
      gy.select('.domain').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gy.selectAll('line').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gy.selectAll('text').attr('fill', muted).attr('font-size', 10);

      g.append('text')
        .attr('transform', 'rotate(-90)')
        .attr('x', -innerH / 2)
        .attr('y', -38)
        .attr('text-anchor', 'middle')
        .attr('fill', muted)
        .attr('font-size', 10)
        .text('MAP');

      // Vertical drop hairlines from each stage to baseline
      g.selectAll('line.stage-drop')
        .data(stages)
        .join('line')
        .attr('x1', (d) => x(d.label))
        .attr('x2', (d) => x(d.label))
        .attr('y1', (d) => y(d.map))
        .attr('y2', innerH)
        .attr('stroke', sky)
        .attr('stroke-opacity', 0.45)
        .attr('stroke-dasharray', '2,2')
        .attr('stroke-width', 1);

      // Connecting stage progression trajectory
      const lineGen = d3
        .line()
        .x((d) => x(d.label))
        .y((d) => y(d.map));

      g.append('path')
        .datum(stages)
        .attr('fill', 'none')
        .attr('stroke', fg)
        .attr('stroke-width', 1.5)
        .attr('d', lineGen);

      // Delta annotations between consecutive stages
      for (let i = 1; i < stages.length; i += 1) {
        const prev = stages[i - 1];
        const curr = stages[i];
        const delta = curr.map - prev.map;
        const midX = (x(prev.label) + x(curr.label)) / 2;
        const midY = (y(prev.map) + y(curr.map)) / 2 - 10;
        const sign = delta >= 0 ? '+' : '';

        g.append('text')
          .attr('x', midX)
          .attr('y', Math.max(10, midY))
          .attr('text-anchor', 'middle')
          .attr('fill', delta > 0 ? signalText : muted)
          .attr('font-size', 9.5)
          .text(`${sign}${delta.toFixed(4)}`);
      }

      // Peak stage highlight
      const bestMap = d3.max(stages, (d) => d.map);

      // Stage points + direct MAP labels
      stages.forEach((stage) => {
        const isPeak = stage.map === bestMap;
        const cx = x(stage.label);
        const cy = y(stage.map);

        g.append('circle')
          .attr('cx', cx)
          .attr('cy', cy)
          .attr('r', isPeak ? 4.5 : 3.5)
          .attr('fill', isPeak ? signal : fg);

        g.append('text')
          .attr('x', cx)
          .attr('y', cy - 12)
          .attr('text-anchor', 'middle')
          .attr('fill', isPeak ? signalText : fg)
          .attr('font-size', 10.5)
          .attr('font-weight', isPeak ? '600' : '400')
          .text(stage.map.toFixed(4));
      });
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [stages, theme]);

  if (stages.length === 0) {
    return (
      <p className="py-8 text-xs font-mono text-[var(--foreground-muted)]">
        Stage progression unavailable: expected VSM, LSI, Hybrid, or Hybrid + Reranker entries in{' '}
        <code>GET /api/eval</code>.
      </p>
    );
  }

  return <div ref={containerRef} className="w-full" />;
}

export default function EvalView({ dataset, theme }) {
  const [status, setStatus] = useState('loading'); // loading | ready | error
  const [evalData, setEvalData] = useState(null);
  const [errorMessage, setErrorMessage] = useState('');
  const abortRef = useRef(null);

  const loadEval = useCallback(async (activeDataset) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setStatus('loading');
    setErrorMessage('');

    try {
      const data = await fetchEvaluation({
        dataset: activeDataset,
        signal: controller.signal,
      });
      setEvalData(data);
      setStatus('ready');
    } catch (err) {
      if (err?.name === 'AbortError') return;
      setEvalData(null);
      setStatus('error');
      setErrorMessage(err instanceof Error ? err.message : 'Unable to load evaluation metrics.');
    }
  }, []);

  useEffect(() => {
    loadEval(dataset);
    return () => {
      abortRef.current?.abort();
    };
  }, [dataset, loadEval]);

  const columnBest = useMemo(() => {
    if (!evalData?.metrics?.length) return {};
    const rows = evalData.metrics;
    const maxOf = (fn) => {
      const vals = rows.map(fn).filter((v) => typeof v === 'number' && Number.isFinite(v));
      return vals.length ? Math.max(...vals) : null;
    };
    const minOf = (fn) => {
      const vals = rows.map(fn).filter((v) => typeof v === 'number' && Number.isFinite(v));
      return vals.length ? Math.min(...vals) : null;
    };
    return {
      map: maxOf((r) => r.map),
      mrr: maxOf((r) => r.mrr),
      ndcg10: maxOf((r) => r.ndcg10),
      p10: maxOf((r) => r.p10),
      indexBuildS: minOf((r) => r.indexBuildS),
      avgLatencyMs: minOf((r) => r.avgLatencyMs),
    };
  }, [evalData]);

  const hasBuildTimes = Boolean(
    evalData?.metrics?.some((r) => typeof r.indexBuildS === 'number')
  );
  const hasLatencies = Boolean(
    evalData?.metrics?.some((r) => typeof r.avgLatencyMs === 'number')
  );

  return (
    <section aria-label="Retrieval evaluation benchmarks" className="w-full space-y-10">
      <div className="observatory-grid pb-8 border-b border-[var(--rule)]">
        <aside className="space-y-2.5">
          <h1 className="font-serif text-[26px] font-medium leading-[1.2] text-[var(--foreground)]">
            Corpus Evaluation
          </h1>
          <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
            Empirical retrieval accuracy and latency benchmarks for{' '}
            <span className="text-[var(--foreground)]">{dataset}</span>.
          </p>
        </aside>

        <div className="flex flex-wrap items-end justify-between gap-4">
          <p className="font-serif text-[15px] text-[var(--foreground-muted)] max-w-[60ch] leading-relaxed">
            All metrics are retrieved directly from <code>GET /api/eval</code>. Highest effectiveness
            scores (and lowest timings, where reported) in each column are marked in signal orange.
          </p>
          <button
            type="button"
            onClick={() => loadEval(dataset)}
            disabled={status === 'loading'}
            className="inline-flex items-center gap-2 py-1.5 px-3 text-xs font-mono border border-[var(--rule-strong)] text-[var(--foreground)] hover:border-signal disabled:opacity-45 transition-colors shrink-0"
          >
            Refresh evaluation
          </button>
        </div>
      </div>

      {status === 'loading' && (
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
          <span>Loading benchmark readings from GET /api/eval?dataset={dataset}…</span>
        </div>
      )}

      {status === 'error' && (
        <div
          role="alert"
          className="py-6 px-5 border border-[var(--rule-strong)] bg-[var(--surface-subtle)] max-w-[64ch]"
        >
          <p className="text-xs font-mono text-[var(--signal-text)] font-medium">
            Evaluation endpoint unavailable
          </p>
          <p className="mt-2 font-serif text-base text-[var(--foreground)]">{errorMessage}</p>
          <button
            type="button"
            onClick={() => loadEval(dataset)}
            className="mt-4 inline-flex items-center gap-2 py-1.5 px-3 text-xs font-mono border border-[var(--rule-strong)] text-[var(--foreground)] hover:border-signal transition-colors"
          >
            Retry request
          </button>
        </div>
      )}

      {status === 'ready' && evalData && (
        <>
          {/* Monospace evaluation table */}
          <div className="observatory-grid pb-10 border-b border-[var(--rule)]">
            <aside className="space-y-1.5">
              <h2 className="font-serif text-lg font-medium text-[var(--foreground)]">
                Metric Ledger
              </h2>
              <p className="text-xs font-mono text-[var(--foreground-muted)]">
                Column optima highlighted with <span className="text-[var(--signal-text)]">*</span>.
              </p>
            </aside>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse font-mono text-xs text-left">
                <thead>
                  <tr className="border-b border-[var(--rule-strong)] text-[var(--foreground-muted)]">
                    <th scope="col" className="py-2.5 pr-4 font-medium">
                      Model
                    </th>
                    <th scope="col" className="py-2.5 px-3 text-right font-medium">
                      MAP
                    </th>
                    <th scope="col" className="py-2.5 px-3 text-right font-medium">
                      MRR
                    </th>
                    <th scope="col" className="py-2.5 px-3 text-right font-medium">
                      nDCG@10
                    </th>
                    <th scope="col" className="py-2.5 px-3 text-right font-medium">
                      P@10
                    </th>
                    {hasBuildTimes && (
                      <th scope="col" className="py-2.5 px-3 text-right font-medium">
                        Build (s)
                      </th>
                    )}
                    {hasLatencies && (
                      <th scope="col" className="py-2.5 pl-3 text-right font-medium">
                        Latency (ms)
                      </th>
                    )}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--rule)]">
                  {evalData.metrics.map((row) => {
                    const renderMetricCell = (value, bestValue, decimals = 4, extraClass = 'px-3') => {
                      if (typeof value !== 'number') {
                        return (
                          <td className={`py-3 ${extraClass} text-right text-[var(--foreground-muted)]`}>
                            —
                          </td>
                        );
                      }
                      const isBest = bestValue !== null && value === bestValue;
                      return (
                        <td
                          className={`py-3 ${extraClass} text-right ${
                            isBest
                              ? 'text-[var(--signal-text)] font-semibold'
                              : 'text-[var(--foreground)]'
                          }`}
                        >
                          {value.toFixed(decimals)}
                          {isBest && (
                            <span className="ml-1 text-[10px]" aria-label="Best in column">
                              *
                            </span>
                          )}
                        </td>
                      );
                    };

                    return (
                      <tr key={row.model}>
                        <th
                          scope="row"
                          className="py-3 pr-4 font-medium text-[var(--foreground)] whitespace-nowrap"
                        >
                          {row.model}
                        </th>
                        {renderMetricCell(row.map, columnBest.map, 4)}
                        {renderMetricCell(row.mrr, columnBest.mrr, 4)}
                        {renderMetricCell(row.ndcg10, columnBest.ndcg10, 4)}
                        {renderMetricCell(row.p10, columnBest.p10, 4)}
                        {hasBuildTimes && renderMetricCell(row.indexBuildS, columnBest.indexBuildS, 2)}
                        {hasLatencies &&
                          renderMetricCell(row.avgLatencyMs, columnBest.avgLatencyMs, 2, 'pl-3')}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Stage-by-stage MAP improvement: VSM -> LSI -> Hybrid -> Rerank */}
          <div className="observatory-grid pb-10 border-b border-[var(--rule)]">
            <aside className="space-y-2">
              <h2 className="font-serif text-lg font-medium text-[var(--foreground)]">
                Stage MAP Progression
              </h2>
              <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                Trajectory across retrieval architecture stages: VSM → LSI → Hybrid → Rerank.
              </p>
            </aside>
            <div className="min-w-0">
              <StageMapGainChart metrics={evalData.metrics} theme={theme} />
            </div>
          </div>

          {/* Precision-Recall Curve */}
          <div className="observatory-grid pb-4">
            <aside className="space-y-2">
              <h2 className="font-serif text-lg font-medium text-[var(--foreground)]">
                Precision–Recall Curve
              </h2>
              <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                Interpolated precision plotted against recall intervals across models.
              </p>
            </aside>

            <div className="min-w-0">
              {evalData.prCurves && evalData.prCurves.length > 0 ? (
                <PrecisionRecallChart prCurves={evalData.prCurves} theme={theme} />
              ) : (
                <div className="py-8 px-5 border border-[var(--rule)] bg-[var(--surface-subtle)]">
                  <p className="text-xs font-mono text-[var(--foreground)] font-medium">
                    Precision–Recall curve data unavailable
                  </p>
                  <p className="mt-2 text-xs font-mono text-[var(--foreground-muted)] leading-relaxed max-w-[62ch]">
                    The backend response from <code>GET /api/eval?dataset={dataset}</code> did not
                    include a <code>pr_curves</code> map. Once your FastAPI endpoint returns{' '}
                    <code>{'pr_curves: { [model]: [{ recall, precision }] }'}</code>, this D3 plot
                    will render automatically.
                  </p>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
