import Sky from './Sky.jsx';
import { DATASETS } from '../lib/api.js';

const VIEWS = [
  { id: 'search', label: 'Search' },
  { id: 'ask', label: 'Ask TREX' },  
  { id: 'compare', label: 'Compare' },
  { id: 'eval', label: 'Evaluation' },
  { id: 'lsi', label: 'LSI Explorer' },
];

function SunMoonDial({ theme, onToggle }) {
  const isNight = theme === 'dark';

  return (
    <button
      type="button"
      onClick={onToggle}
      aria-label={isNight ? 'Switch to day mode' : 'Switch to night mode'}
      aria-pressed={isNight}
      title={isNight ? 'Day mode' : 'Night mode'}
      className="group inline-flex items-center gap-2 py-1.5 px-2 text-xs font-mono text-[var(--foreground-muted)] hover:text-[var(--foreground)] transition-colors whitespace-nowrap shrink-0"
    >
      <svg
        width="22"
        height="22"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.25"
        aria-hidden="true"
        className="shrink-0"
      >
        {/* Outer calibrated instrument bezel */}
        <circle cx="12" cy="12" r="10" strokeOpacity="0.38" />
        <line x1="12" y1="1.5" x2="12" y2="3.5" strokeOpacity="0.55" />
        <line x1="12" y1="20.5" x2="12" y2="22.5" strokeOpacity="0.55" />
        <line x1="1.5" y1="12" x2="3.5" y2="12" strokeOpacity="0.55" />
        <line x1="20.5" y1="12" x2="22.5" y2="12" strokeOpacity="0.55" />

        {isNight ? (
          /* Crescent moon indicator */
          <path
            d="M 14.8 8.3 A 4.4 4.4 0 1 0 15.7 15.1 A 3.4 3.4 0 1 1 14.8 8.3 Z"
            stroke="var(--signal)"
            fill="none"
          />
        ) : (
          /* Solar meridian indicator */
          <g stroke="var(--signal)">
            <circle cx="12" cy="12" r="3.2" />
            <line x1="12" y1="6.4" x2="12" y2="7.5" />
            <line x1="12" y1="16.5" x2="12" y2="17.6" />
            <line x1="6.4" y1="12" x2="7.5" y2="12" />
            <line x1="16.5" y1="12" x2="17.6" y2="12" />
          </g>
        )}
      </svg>
      <span>{isNight ? 'Night' : 'Day'}</span>
    </button>
  );
}

export default function Header({
  activeView,
  onSelectView,
  dataset,
  onSelectDataset,
  theme,
  onToggleTheme,
}) {
  return (
    <header className="w-full">
      <Sky theme={theme} />

      <div className="mx-auto max-w-[1200px] px-5 obs:px-8 border-b border-[var(--rule)]">
        <div className="flex flex-wrap obs:flex-nowrap items-center justify-between gap-x-8 gap-y-3 py-4">
          {/* Zone 1: Single-line Wordmark */}
          <button
            type="button"
            onClick={() => onSelectView('search')}
            className="font-serif text-[22px] font-medium tracking-[-0.02em] text-[var(--foreground)] whitespace-nowrap shrink-0 text-left"
          >
            TREX
          </button>

          {/* Zone 2: Primary View Navigation */}
          <nav
            aria-label="Observatory views"
            className="flex items-center gap-6 overflow-x-auto"
          >
            {VIEWS.map((view) => {
              const active = activeView === view.id;
              return (
                <button
                  key={view.id}
                  type="button"
                  onClick={() => onSelectView(view.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`relative py-2 text-[13px] font-mono whitespace-nowrap shrink-0 transition-colors ${
                    active
                      ? 'text-[var(--foreground)] font-medium'
                      : 'text-[var(--foreground-muted)] hover:text-[var(--foreground)]'
                  }`}
                >
                  {view.label}
                  {active && (
                    <span
                      aria-hidden="true"
                      className="absolute inset-x-0 bottom-0 h-[2px] bg-signal"
                    />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Corpus Selector & Sun/Moon Dial */}
         {/* Zone 3: Corpus Selector (research views only) & Sun/Moon Dial */}
          <div className="flex items-center gap-4 shrink-0">
            {activeView !== 'search' && (
              <>
                <label className="inline-flex items-center gap-2 text-xs font-mono text-[var(--foreground-muted)]">
                  <span className="sr-only">Dataset</span>
                  <select
                    aria-label="Select evaluation corpus"
                    value={dataset}
                    onChange={(e) => onSelectDataset(e.target.value)}
                    className="bg-transparent border-b border-[var(--rule-strong)] py-1 pr-2 text-xs font-mono text-[var(--foreground)] focus:border-signal focus:outline-none"
                  >
                    {DATASETS.map((ds) => (
                      <option
                        key={ds.id}
                        value={ds.id}
                        className="bg-paper text-ink dark:bg-ink dark:text-paper"
                      >
                        {ds.label}
                      </option>
                    ))}
                  </select>
                </label>

                <span aria-hidden="true" className="h-4 w-px bg-[var(--rule)]" />
              </>
            )}

            <SunMoonDial theme={theme} onToggle={onToggleTheme} />
          </div>
           
        </div>
      </div>
    </header>
  );
}
