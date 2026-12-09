import { useRef } from 'react';

export default function SearchLine({
  query,
  onQueryChange,
  onSubmit,
  isLoading,
  topK,
  onTopKChange,
  label = 'Sounding query',
  placeholder = 'Enter a sounding query across the corpus…',
  submitLabel = 'Run sounding',
}) {
  const inputRef = useRef(null);

  const handleSubmit = (event) => {
    event.preventDefault();
    onSubmit(query);
  };

  const handleClear = () => {
    onQueryChange('');
    inputRef.current?.focus();
  };

  return (
    <form onSubmit={handleSubmit} className="w-full" role="search">
      <div className="flex items-baseline justify-between gap-4 mb-2">
        <label
          htmlFor="nimbus-sounding-input"
          className="text-xs font-mono text-[var(--foreground-muted)]"
        >
          {label}
        </label>

        {typeof topK === 'number' && typeof onTopKChange === 'function' && (
          <label className="inline-flex items-center gap-2 text-xs font-mono text-[var(--foreground-muted)]">
            <span>Readings</span>
            <select
              aria-label="Number of results"
              value={topK}
              onChange={(e) => onTopKChange(Number(e.target.value))}
              className="bg-transparent border-b border-[var(--rule-strong)] py-0.5 text-xs font-mono text-[var(--foreground)] focus:border-signal focus:outline-none"
            >
              {[5, 10, 15, 20].map((k) => (
                <option
                  key={k}
                  value={k}
                  className="bg-paper text-ink dark:bg-ink dark:text-paper"
                >
                  Top {k}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {/* Large underlined sounding line — strictly never a pill or boxed input */}
      <div className="relative flex items-center gap-3 border-b border-[var(--rule-strong)] focus-within:border-signal transition-colors pb-3">
        <input
          ref={inputRef}
          id="nimbus-sounding-input"
          type="text"
          value={query}
          onChange={(e) => onQueryChange(e.target.value)}
          placeholder={placeholder}
          autoComplete="off"
          spellCheck="false"
          className="w-full bg-transparent font-serif text-[22px] obs:text-[28px] leading-[1.3] text-[var(--foreground)] placeholder:text-[var(--foreground-muted)] placeholder:opacity-60 focus:outline-none"
        />

        {query.trim().length > 0 && (
          <button
            type="button"
            onClick={handleClear}
            aria-label="Clear query"
            className="p-2 text-[var(--foreground-muted)] hover:text-[var(--foreground)] transition-colors shrink-0"
          >
            <svg
              width="14"
              height="14"
              viewBox="0 0 14 14"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.25"
              aria-hidden="true"
            >
              <line x1="2" y1="2" x2="12" y2="12" />
              <line x1="12" y1="2" x2="2" y2="12" />
            </svg>
          </button>
        )}

        <button
          type="submit"
          disabled={isLoading || query.trim().length === 0}
          className="inline-flex items-center gap-2 py-2 px-3 text-xs font-mono text-[var(--foreground)] border-b-2 border-transparent hover:border-signal disabled:opacity-45 transition-colors whitespace-nowrap shrink-0"
        >
          <span>{isLoading ? 'Measuring…' : submitLabel}</span>
          <svg
            width="15"
            height="15"
            viewBox="0 0 16 16"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.25"
            aria-hidden="true"
          >
            <line x1="2" y1="8" x2="13.5" y2="8" />
            <polyline points="9,3.5 13.5,8 9,12.5" />
          </svg>
        </button>
      </div>
    </form>
  );
}
