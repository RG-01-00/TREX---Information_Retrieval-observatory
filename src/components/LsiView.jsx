import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as d3 from 'd3';
import { fetchLsiData } from '../lib/api.js';

function ScreePlot({ singularValues, selectedK, theme }) {
  const containerRef = useRef(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !singularValues || singularValues.length === 0) return undefined;

    const draw = () => {
      const width = Math.max(280, Math.round(container.clientWidth || 560));
      const height = 260;
      const margin = { top: 24, right: 32, bottom: 44, left: 54 };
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
        .attr('aria-label', 'LSI singular value scree plot');

      svg.selectAll('*').remove();

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const maxComp = singularValues[singularValues.length - 1].component;
      const maxVal = d3.max(singularValues, (d) => d.value) || 1;

      const x = d3.scaleLinear().domain([1, Math.max(2, maxComp)]).range([0, innerW]);
      const y = d3.scaleLinear().domain([0, maxVal * 1.08]).range([innerH, 0]);

      // Hairline reference grid
      g.selectAll('line.scree-grid-y')
        .data(y.ticks(4))
        .join('line')
        .attr('x1', 0)
        .attr('x2', innerW)
        .attr('y1', (d) => y(d))
        .attr('y2', (d) => y(d))
        .attr('stroke', rule)
        .attr('stroke-width', 1);

      const xAxis = d3.axisBottom(x).ticks(6).tickSize(4).tickPadding(8).tickFormat(d3.format('d'));
      const yAxis = d3.axisLeft(y).ticks(4).tickSize(4).tickPadding(8);

      const gx = g.append('g').attr('transform', `translate(0,${innerH})`).call(xAxis);
      gx.select('.domain').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gx.selectAll('line').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gx.selectAll('text').attr('fill', muted).attr('font-size', 10);

      const gy = g.append('g').call(yAxis);
      gy.select('.domain').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gy.selectAll('line').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gy.selectAll('text').attr('fill', muted).attr('font-size', 10);

      g.append('text')
        .attr('x', innerW / 2)
        .attr('y', innerH + 34)
        .attr('text-anchor', 'middle')
        .attr('fill', muted)
        .attr('font-size', 10)
        .text('Component index (i)');

      g.append('text')
        .attr('transform', 'rotate(-90)')
        .attr('x', -innerH / 2)
        .attr('y', -40)
        .attr('text-anchor', 'middle')
        .attr('fill', muted)
        .attr('font-size', 10)
        .text('Singular value (σ)');

      // Subtle shaded spectral tail to the left of cutoff k
      const clampedK = Math.max(1, Math.min(selectedK, maxComp));
      const retainedPoints = singularValues.filter((d) => d.component <= clampedK);
      if (retainedPoints.length > 1) {
        const areaGen = d3
          .area()
          .x((d) => x(d.component))
          .y0(innerH)
          .y1((d) => y(d.value));
        g.append('path')
          .datum(retainedPoints)
          .attr('fill', sky)
          .attr('fill-opacity', 0.14)
          .attr('d', areaGen);
      }

      // Main scree curve
      const lineGen = d3
        .line()
        .x((d) => x(d.component))
        .y((d) => y(d.value));

      g.append('path')
        .datum(singularValues)
        .attr('fill', 'none')
        .attr('stroke', fg)
        .attr('stroke-width', 1.4)
        .attr('d', lineGen);

      // Selected k cutoff rule & annotated point
      let nearest = singularValues[0];
      let minDist = Infinity;
      for (const pt of singularValues) {
        const dist = Math.abs(pt.component - clampedK);
        if (dist < minDist) {
          minDist = dist;
          nearest = pt;
        }
      }

      const cutX = x(clampedK);
      g.append('line')
        .attr('x1', cutX)
        .attr('x2', cutX)
        .attr('y1', 0)
        .attr('y2', innerH)
        .attr('stroke', signal)
        .attr('stroke-width', 1.25)
        .attr('stroke-dasharray', '4,3');

      if (nearest) {
        g.append('circle')
          .attr('cx', x(nearest.component))
          .attr('cy', y(nearest.value))
          .attr('r', 3.5)
          .attr('fill', signal);

        const anchorRight = cutX > innerW * 0.72;
        g.append('text')
          .attr('x', anchorRight ? cutX - 8 : cutX + 8)
          .attr('y', 12)
          .attr('text-anchor', anchorRight ? 'end' : 'start')
          .attr('fill', signalText)
          .attr('font-size', 10)
          .attr('font-weight', '600')
          .text(`k = ${selectedK} · σ = ${nearest.value.toFixed(2)}`);
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [singularValues, selectedK, theme]);

  return <div ref={containerRef} className="w-full" />;
}

function LsiPerformanceChart({ performance, selectedK, onSelectK, theme }) {
  const containerRef = useRef(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !performance || performance.length === 0) return undefined;

    const draw = () => {
      const width = Math.max(280, Math.round(container.clientWidth || 560));
      const height = 240;
      const margin = { top: 28, right: 32, bottom: 44, left: 54 };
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
        .attr('aria-label', 'Relationship between LSI latent dimensions k and MAP');

      svg.selectAll('*').remove();

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const kMin = d3.min(performance, (d) => d.k) ?? 0;
      const kMax = d3.max(performance, (d) => d.k) ?? 300;
      const mapMax = d3.max(performance, (d) => d.map) ?? 0.5;
      const yUpper = Math.min(1, Math.max(mapMax * 1.2, 0.1));

      const x = d3.scaleLinear().domain([Math.min(0, kMin), Math.max(kMax, kMin + 10)]).range([0, innerW]);
      const y = d3.scaleLinear().domain([0, yUpper]).range([innerH, 0]);

      g.selectAll('line.perf-grid-y')
        .data(y.ticks(4))
        .join('line')
        .attr('x1', 0)
        .attr('x2', innerW)
        .attr('y1', (d) => y(d))
        .attr('y2', (d) => y(d))
        .attr('stroke', rule)
        .attr('stroke-width', 1);

      const xAxis = d3.axisBottom(x).ticks(6).tickSize(4).tickPadding(8).tickFormat(d3.format('d'));
      const yAxis = d3.axisLeft(y).ticks(4).tickSize(4).tickPadding(8).tickFormat(d3.format('.3f'));

      const gx = g.append('g').attr('transform', `translate(0,${innerH})`).call(xAxis);
      gx.select('.domain').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gx.selectAll('line').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gx.selectAll('text').attr('fill', muted).attr('font-size', 10);

      const gy = g.append('g').call(yAxis);
      gy.select('.domain').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gy.selectAll('line').attr('stroke', fg).attr('stroke-opacity', 0.55);
      gy.selectAll('text').attr('fill', muted).attr('font-size', 10);

      g.append('text')
        .attr('x', innerW / 2)
        .attr('y', innerH + 34)
        .attr('text-anchor', 'middle')
        .attr('fill', muted)
        .attr('font-size', 10)
        .text('Latent dimensions (k)');

      g.append('text')
        .attr('transform', 'rotate(-90)')
        .attr('x', -innerH / 2)
        .attr('y', -40)
        .attr('text-anchor', 'middle')
        .attr('fill', muted)
        .attr('font-size', 10)
        .text('MAP');

      const lineGen = d3
        .line()
        .x((d) => x(d.k))
        .y((d) => y(d.map));

      g.append('path')
        .datum(performance)
        .attr('fill', 'none')
        .attr('stroke', sky)
        .attr('stroke-width', 1.5)
        .attr('d', lineGen);

      const bestPoint = performance.reduce(
        (acc, pt) => (pt.map > acc.map ? pt : acc),
        performance[0]
      );

      // Clickable data nodes
      performance.forEach((pt) => {
        const isSelected = pt.k === selectedK;
        const isPeak = pt.k === bestPoint.k;
        const cx = x(pt.k);
        const cy = y(pt.map);

        if (isSelected) {
          g.append('line')
            .attr('x1', cx)
            .attr('x2', cx)
            .attr('y1', cy)
            .attr('y2', innerH)
            .attr('stroke', signal)
            .attr('stroke-width', 1)
            .attr('stroke-dasharray', '2,2');
        }

        g.append('circle')
          .attr('cx', cx)
          .attr('cy', cy)
          .attr('r', isSelected ? 5 : 3.5)
          .attr('fill', isSelected ? signal : fg)
          .attr('stroke', isPeak && !isSelected ? signal : 'none')
          .attr('stroke-width', isPeak && !isSelected ? 1.5 : 0)
          .style('cursor', 'pointer')
          .on('click', () => onSelectK(pt.k));

        if (isSelected || isPeak) {
          g.append('text')
            .attr('x', cx)
            .attr('y', cy - 11)
            .attr('text-anchor', 'middle')
            .attr('fill', isSelected ? signalText : muted)
            .attr('font-size', 10)
            .attr('font-weight', isSelected ? '600' : '400')
            .text(
              isSelected
                ? `k=${pt.k} (${pt.map.toFixed(4)})`
                : `peak k=${pt.k}`
            );
        }
      });
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [performance, selectedK, onSelectK, theme]);

  return <div ref={containerRef} className="w-full" />;
}

export default function LsiView({ dataset, theme }) {
  const [status, setStatus] = useState('loading'); // loading | ready | error
  const [lsiData, setLsiData] = useState(null);
  const [selectedK, setSelectedK] = useState(100);
  const [errorMessage, setErrorMessage] = useState('');
  const abortRef = useRef(null);

  const loadLsi = useCallback(async (activeDataset) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setStatus('loading');
    setErrorMessage('');

    try {
      const data = await fetchLsiData({
        dataset: activeDataset,
        signal: controller.signal,
      });
      setLsiData(data);
      setSelectedK(data.defaultK);
      setStatus('ready');
    } catch (err) {
      if (err?.name === 'AbortError') return;
      setLsiData(null);
      setStatus('error');
      setErrorMessage(err instanceof Error ? err.message : 'Unable to load LSI spectrum data.');
    }
  }, []);

  useEffect(() => {
    loadLsi(dataset);
    return () => {
      abortRef.current?.abort();
    };
  }, [dataset, loadLsi]);

  const kOptions = useMemo(() => {
    if (!lsiData?.performance?.length) return [];
    return lsiData.performance.map((p) => p.k);
  }, [lsiData]);

  const activePerformance = useMemo(() => {
    if (!lsiData?.performance?.length) return null;
    const exact = lsiData.performance.find((p) => p.k === selectedK);
    if (exact) return { entry: exact, exact: true };
    // Nearest precomputed reading
    let nearest = lsiData.performance[0];
    let minDist = Math.abs(nearest.k - selectedK);
    for (const pt of lsiData.performance) {
      const dist = Math.abs(pt.k - selectedK);
      if (dist < minDist) {
        minDist = dist;
        nearest = pt;
      }
    }
    return { entry: nearest, exact: false };
  }, [lsiData, selectedK]);

  // Spectral energy captured up to selectedK within the returned singular values
  const capturedEnergyPct = useMemo(() => {
    if (!lsiData?.singularValues?.length) return null;
    const totalSq = lsiData.singularValues.reduce((acc, pt) => acc + pt.value * pt.value, 0);
    if (totalSq <= 0) return null;
    const retainedSq = lsiData.singularValues
      .filter((pt) => pt.component <= selectedK)
      .reduce((acc, pt) => acc + pt.value * pt.value, 0);
    return (retainedSq / totalSq) * 100;
  }, [lsiData, selectedK]);

  const sliderIndex = useMemo(() => {
    if (kOptions.length === 0) return 0;
    const idx = kOptions.indexOf(selectedK);
    if (idx >= 0) return idx;
    let bestIdx = 0;
    let bestDist = Infinity;
    kOptions.forEach((kVal, i) => {
      const dist = Math.abs(kVal - selectedK);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    });
    return bestIdx;
  }, [kOptions, selectedK]);

  return (
    <section aria-label="Latent Semantic Indexing Explorer" className="w-full space-y-10">
      <div className="observatory-grid pb-8 border-b border-[var(--rule)]">
        <aside className="space-y-2.5">
          <h1 className="font-serif text-[26px] font-medium leading-[1.2] text-[var(--foreground)]">
            LSI Spectrum Explorer
          </h1>
          <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
            Inspect truncated SVD singular value decay and retrieval MAP across latent ranks{' '}
            <code>k</code> for <span className="text-[var(--foreground)]">{dataset}</span>.
          </p>
        </aside>

        <div className="flex flex-wrap items-end justify-between gap-4">
          <p className="font-serif text-[15px] text-[var(--foreground-muted)] max-w-[60ch] leading-relaxed">
            Adjust the rank truncation cutoff <code>k</code> to examine how retained spectral
            energy trades off against Mean Average Precision from precomputed backend readings.
          </p>
          <button
            type="button"
            onClick={() => loadLsi(dataset)}
            disabled={status === 'loading'}
            className="inline-flex items-center gap-2 py-1.5 px-3 text-xs font-mono border border-[var(--rule-strong)] text-[var(--foreground)] hover:border-signal disabled:opacity-45 transition-colors shrink-0"
          >
            Reload spectrum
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
          <span>Fetching SVD spectrum from GET /api/lsi?dataset={dataset}…</span>
        </div>
      )}

      {status === 'error' && (
        <div
          role="alert"
          className="py-6 px-5 border border-[var(--rule-strong)] bg-[var(--surface-subtle)] max-w-[64ch]"
        >
          <p className="text-xs font-mono text-[var(--signal-text)] font-medium">
            LSI endpoint unavailable
          </p>
          <p className="mt-2 font-serif text-base text-[var(--foreground)]">{errorMessage}</p>
          <button
            type="button"
            onClick={() => loadLsi(dataset)}
            className="mt-4 inline-flex items-center gap-2 py-1.5 px-3 text-xs font-mono border border-[var(--rule-strong)] text-[var(--foreground)] hover:border-signal transition-colors"
          >
            Retry request
          </button>
        </div>
      )}

      {status === 'ready' && lsiData && (
        <>
          {/* Dimension k Calibration Control */}
          <div className="observatory-grid pb-8 border-b border-[var(--rule)]">
            <aside className="space-y-1">
              <h2 className="font-serif text-lg font-medium text-[var(--foreground)]">
                Rank Cutoff (k)
              </h2>
              <p className="text-xs font-mono text-[var(--foreground-muted)]">
                Max available: {lsiData.maxK}
              </p>
            </aside>

            <div className="space-y-5">
              {/* Calibrated numeric readout strip */}
              <div className="grid grid-cols-2 obs:grid-cols-4 gap-6 pb-5 border-b border-[var(--rule)] font-mono">
                <div>
                  <div className="text-[11px] text-[var(--foreground-muted)]">Selected k</div>
                  <div className="mt-1 text-2xl font-medium text-[var(--signal-text)]">
                    {selectedK}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[var(--foreground-muted)]">
                    MAP {activePerformance && !activePerformance.exact ? `(at k=${activePerformance.entry.k})` : ''}
                  </div>
                  <div className="mt-1 text-2xl font-medium text-[var(--foreground)]">
                    {activePerformance ? activePerformance.entry.map.toFixed(4) : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[var(--foreground-muted)]">
                    Retained variance
                  </div>
                  <div className="mt-1 text-2xl font-medium text-[var(--foreground)]">
                    {capturedEnergyPct !== null ? `${capturedEnergyPct.toFixed(1)}%` : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[var(--foreground-muted)]">
                    {activePerformance?.entry?.ndcg10 !== null &&
                    activePerformance?.entry?.ndcg10 !== undefined
                      ? 'nDCG@10'
                      : 'Components loaded'}
                  </div>
                  <div className="mt-1 text-2xl font-medium text-[var(--foreground)]">
                    {activePerformance?.entry?.ndcg10 !== null &&
                    activePerformance?.entry?.ndcg10 !== undefined
                      ? activePerformance.entry.ndcg10.toFixed(4)
                      : lsiData.singularValues.length}
                  </div>
                </div>
              </div>

              {/* Interactive k slider & discrete precomputed k stops */}
              {kOptions.length > 1 ? (
                <div className="space-y-3">
                  <label className="block">
                    <span className="sr-only">Select latent dimension k</span>
                    <input
                      type="range"
                      min={0}
                      max={kOptions.length - 1}
                      step={1}
                      value={sliderIndex}
                      onChange={(e) => setSelectedK(kOptions[Number(e.target.value)])}
                      className="instrument-slider"
                    />
                  </label>
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
                    {kOptions.map((kVal) => {
                      const active = kVal === selectedK;
                      return (
                        <button
                          key={kVal}
                          type="button"
                          onClick={() => setSelectedK(kVal)}
                          aria-pressed={active}
                          className={`font-mono text-xs py-1 border-b-2 transition-colors ${
                            active
                              ? 'border-signal text-[var(--signal-text)] font-semibold'
                              : 'border-transparent text-[var(--foreground-muted)] hover:text-[var(--foreground)]'
                          }`}
                        >
                          k={kVal}
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <label className="block space-y-2">
                  <span className="text-xs font-mono text-[var(--foreground-muted)]">
                    Adjust scree cutoff marker (1 – {lsiData.singularValues.length})
                  </span>
                  <input
                    type="range"
                    min={1}
                    max={Math.max(1, lsiData.singularValues.length)}
                    step={1}
                    value={Math.min(selectedK, lsiData.singularValues.length)}
                    onChange={(e) => setSelectedK(Number(e.target.value))}
                    className="instrument-slider"
                  />
                </label>
              )}
            </div>
          </div>

          {/* Scree Plot */}
          <div className="observatory-grid pb-10 border-b border-[var(--rule)]">
            <aside className="space-y-2">
              <h2 className="font-serif text-lg font-medium text-[var(--foreground)]">
                Singular Value Scree
              </h2>
              <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                Magnitude of leading singular values σ<sub>i</sub> with active rank-k truncation
                marker.
              </p>
            </aside>

            <div className="min-w-0">
              <ScreePlot
                singularValues={lsiData.singularValues}
                selectedK={selectedK}
                theme={theme}
              />
            </div>
          </div>

          {/* k vs MAP Performance Plot */}
          <div className="observatory-grid pb-4">
            <aside className="space-y-2">
              <h2 className="font-serif text-lg font-medium text-[var(--foreground)]">
                Dimensions vs. MAP
              </h2>
              <p className="text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
                Precomputed retrieval MAP as latent dimensionality k increases. Click any node to
                inspect its cutoff.
              </p>
            </aside>

            <div className="min-w-0">
              {lsiData.performance.length > 0 ? (
                <LsiPerformanceChart
                  performance={lsiData.performance}
                  selectedK={selectedK}
                  onSelectK={setSelectedK}
                  theme={theme}
                />
              ) : (
                <div className="py-8 px-5 border border-[var(--rule)] bg-[var(--surface-subtle)]">
                  <p className="text-xs font-mono text-[var(--foreground)] font-medium">
                    Precomputed k-vs-MAP sweep unavailable
                  </p>
                  <p className="mt-2 text-xs font-mono text-[var(--foreground-muted)] leading-relaxed max-w-[62ch]">
                    The backend response from <code>GET /api/lsi?dataset={dataset}</code> returned{' '}
                    <code>singular_values</code> without a precomputed <code>performance</code>{' '}
                    array (<code>{'[{ k, map }]'}</code>).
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
