import { useCallback, useEffect, useLayoutEffect, useRef } from 'react';
import gsap from 'gsap';
import { RETRIEVAL_MODELS } from '../lib/api.js';

export default function ModelTabs({ activeModel, onSelectModel }) {
  const listRef = useRef(null);
  const tabRefs = useRef(new Map());
  const underlineRef = useRef(null);
  const initializedRef = useRef(false);

  const activeSpec =
    RETRIEVAL_MODELS.find((m) => m.id === activeModel) || RETRIEVAL_MODELS[0];

  const syncUnderline = useCallback(
    (animate) => {
      const listEl = listRef.current;
      const tabEl = tabRefs.current.get(activeModel);
      const barEl = underlineRef.current;
      if (!listEl || !tabEl || !barEl) return;

      const listRect = listEl.getBoundingClientRect();
      const tabRect = tabEl.getBoundingClientRect();
      const x = tabRect.left - listRect.left + listEl.scrollLeft;
      const width = tabRect.width;

      const prefersReduced =
        typeof window !== 'undefined' &&
        window.matchMedia &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches;

      if (!animate || prefersReduced) {
        gsap.set(barEl, { x, width, opacity: 1 });
      } else {
        gsap.to(barEl, {
          x,
          width,
          opacity: 1,
          duration: 0.28,
          ease: 'power3.out',
          overwrite: 'auto',
        });
      }
    },
    [activeModel]
  );

  useLayoutEffect(() => {
    syncUnderline(initializedRef.current);
    initializedRef.current = true;
  }, [syncUnderline]);

  useEffect(() => {
    const listEl = listRef.current;
    if (!listEl) return undefined;

    const ro = new ResizeObserver(() => {
      syncUnderline(false);
    });
    ro.observe(listEl);
    return () => ro.disconnect();
  }, [syncUnderline]);

  const handleKeyDown = (event, index) => {
    if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft' && event.key !== 'Home' && event.key !== 'End') {
      return;
    }
    event.preventDefault();
    let nextIndex = index;
    if (event.key === 'ArrowRight') nextIndex = (index + 1) % RETRIEVAL_MODELS.length;
    if (event.key === 'ArrowLeft') nextIndex = (index - 1 + RETRIEVAL_MODELS.length) % RETRIEVAL_MODELS.length;
    if (event.key === 'Home') nextIndex = 0;
    if (event.key === 'End') nextIndex = RETRIEVAL_MODELS.length - 1;

    const nextModel = RETRIEVAL_MODELS[nextIndex];
    onSelectModel(nextModel.id);
    tabRefs.current.get(nextModel.id)?.focus();
  };

  return (
    <div className="w-full pt-5">
      <div
        ref={listRef}
        role="tablist"
        aria-label="Retrieval models"
        className="relative flex items-center gap-6 obs:gap-8 overflow-x-auto border-b border-[var(--rule)]"
      >
        {RETRIEVAL_MODELS.map((model, idx) => {
          const isActive = model.id === activeModel;
          return (
            <button
              key={model.id}
              ref={(node) => {
                if (node) tabRefs.current.set(model.id, node);
                else tabRefs.current.delete(model.id);
              }}
              type="button"
              role="tab"
              id={`model-tab-${model.id}`}
              aria-selected={isActive}
              tabIndex={isActive ? 0 : -1}
              onClick={() => onSelectModel(model.id)}
              onKeyDown={(e) => handleKeyDown(e, idx)}
              className={`py-2.5 text-[13px] font-mono whitespace-nowrap shrink-0 transition-colors ${
                isActive
                  ? 'text-[var(--foreground)] font-medium'
                  : 'text-[var(--foreground-muted)] hover:text-[var(--foreground)]'
              }`}
            >
              {model.label}
            </button>
          );
        })}

        {/* GSAP sliding underline */}
        <span
          ref={underlineRef}
          aria-hidden="true"
          className="pointer-events-none absolute bottom-0 left-0 h-[2px] bg-signal opacity-0"
        />
      </div>

      {/* One-line monospace caption explaining the active retrieval method */}
      <p className="mt-2.5 text-xs font-mono text-[var(--foreground-muted)] leading-relaxed">
        <span className="text-[var(--signal-text)] font-medium">{activeSpec.label}</span>
        <span aria-hidden="true" className="mx-2 opacity-50">
          —
        </span>
        <span>{activeSpec.caption}</span>
      </p>
    </div>
  );
}
