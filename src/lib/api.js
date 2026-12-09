/**
 * Nimbus FastAPI Adapter Layer
 * -----------------------------------------------------------------------------
 * All HTTP communication, request serialization, and response validation live
 * strictly in this module. No view component calls fetch() directly, and no
 * fabricated search results or evaluation metrics are ever generated here.
 *
 * Base URL: /api (proxied by Vite dev server to http://localhost:8000)
 *
 * Documented Contract Assumptions (matching the CISI & BEIR/SciFact IR engine):
 *
 * 1. POST /api/search
 *    Request:
 *      { query: string, model: string, dataset: string, top_k?: number }
 *    Expected Response:
 *      {
 *        query?: string,
 *        model?: string,
 *        dataset?: string,
 *        latency_ms?: number,
 *        results: Array<{
 *          rank?: number,
 *          doc_id: string,
 *          title?: string,
 *          snippet?: string,          // aliases: text, body, content
 *          score: number,
 *          normalized_score?: number, // optional [0..1]; derived from batch if omitted
 *          explanation?: {
 *            matching_terms?: Array<{ term: string, weight?: number, tf?: number, idf?: number }>,
 *            latent_concepts?: Array<{ dimension: number, weight?: number, score?: number, top_terms?: string[] }>,
 *            notes?: string
 *          }
 *        }>
 *      }
 *
 * 2. POST /api/compare
 *    Request:
 *      { query: string, dataset: string, top_k?: number, models?: string[] }
 *    Expected Response:
 *      {
 *        query?: string,
 *        dataset?: string,
 *        models: Record<string, SearchResult[]> // alias: results, comparisons
 *      }
 *
 * 3. GET /api/eval?dataset=<dataset>
 *    Expected Response:
 *      {
 *        dataset?: string,
 *        metrics: Array<{
 *          model: string,
 *          map: number,
 *          mrr: number,
 *          ndcg_at_10: number,
 *          p_at_10: number,
 *          index_build_s?: number,
 *          avg_latency_ms?: number
 *        }>,
 *        pr_curves?: Record<string, Array<{ recall: number, precision: number }>>
 *      }
 *
 * 4. GET /api/lsi?dataset=<dataset>[&k=<int>]
 *    Expected Response:
 *      {
 *        dataset?: string,
 *        max_k?: number,
 *        default_k?: number,
 *        selected_k?: number,
 *        singular_values: number[],
 *        performance: Array<{
 *          k: number,
 *          map: number,
 *          mrr?: number,
 *          ndcg_at_10?: number,
 *          p_at_10?: number
 *        }>
 *      }
 */

const API_BASE = '/api';

export const DATASETS = [
  { id: 'cisi', label: 'CISI', description: 'Library science abstracts' },
  { id: 'beir/scifact/test', label: 'SciFact', description: 'Scientific claims and paper abstracts' },
  { id: 'beir/nfcorpus/test', label: 'NFCorpus', description: 'Nutrition and medical articles' },
  { id: 'beir/nq', label: 'Natural Questions', description: 'Wikipedia QA (20k sample)' },
];

export const RETRIEVAL_MODELS = [
  {
    id: 'VSM',
    backendKey: 'VSM',
    label: 'VSM',
    caption: 'TF-IDF term vector space with exact cosine similarity.',
  },
  {
    id: 'LSI',
    backendKey: 'LSI',
    label: 'LSI',
    caption: 'Truncated SVD projecting terms and documents into latent rank-k space.',
  },
  {
    id: 'Dense',
    backendKey: 'Dense',
    label: 'Dense',
    caption: 'Bi-encoder semantic embeddings (all-MiniLM-L6-v2) with L2 cosine.',
  },
  {
    id: 'Hybrid',
    backendKey: 'Hybrid',
    label: 'Hybrid',
    caption: 'Reciprocal Rank Fusion (k = 60) blending lexical VSM and Dense ranks.',
  },
  {
    id: 'Hybrid + Reranker',
    backendKey: 'Hybrid + Reranker',
    label: 'Hybrid + Reranker',
    caption: 'Cross-encoder (ms-marco-MiniLM-L-6-v2) rescoring top hybrid candidates.',
  },
];

export const COMPARE_MODEL_IDS = ['VSM', 'LSI', 'Dense', 'Hybrid + Reranker'];

export class ApiError extends Error {
  constructor(message, { status = 0, code = 'API_ERROR', detail = '' } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

/**
 * Canonicalize model display names returned by varied FastAPI implementations
 * (e.g., "Hybrid + Reranker", "hybrid_rerank", "rerank" -> "Hybrid + Reranker").
 */
export function canonicalModelName(raw) {
  if (typeof raw !== 'string') return 'Unknown';
  const normalized = raw.trim().toLowerCase().replace(/[_-]+/g, ' ');
  if (normalized === 'vsm' || normalized === 'tfidf' || normalized === 'tf idf') return 'VSM';
  if (normalized === 'lsi' || normalized === 'svd') return 'LSI';
  if (normalized === 'dense' || normalized === 'bi encoder') return 'Dense';
  if (normalized === 'hybrid' || normalized === 'rrf') return 'Hybrid';
  if (
    normalized === 'hybrid + rerank' ||
    normalized === 'hybrid + reranker' ||
    normalized === 'hybrid rerank' ||
    normalized === 'hybrid reranker' ||
    normalized === 'rerank' ||
    normalized === 'reranker'
  ) {
    return 'Hybrid + Reranker';
  }
  return raw.trim();
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function toFiniteNumber(value) {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

function deriveTitleAndSnippet(docId, rawTitle, rawText) {
  const cleanTitle = typeof rawTitle === 'string' ? rawTitle.trim() : '';
  const cleanText = typeof rawText === 'string' ? rawText.replace(/\s+/g, ' ').trim() : '';

  if (cleanTitle) {
    return {
      title: cleanTitle,
      snippet: cleanText,
    };
  }

  if (!cleanText) {
    return {
      title: `Document ${docId}`,
      snippet: '',
    };
  }

  // Safely extract an editorial heading from the opening clause when the backend
  // returns a concatenated title+body string (as in CISI.ALL).
  const sentenceEnd = cleanText.search(/[.!?]\s/);
  if (sentenceEnd > 12 && sentenceEnd <= 110) {
    return {
      title: cleanText.slice(0, sentenceEnd + 1),
      snippet: cleanText.slice(sentenceEnd + 2).trim() || cleanText,
    };
  }

  if (cleanText.length <= 96) {
    return { title: cleanText, snippet: cleanText };
  }

  const cut = cleanText.lastIndexOf(' ', 88);
  const head = cleanText.slice(0, cut > 24 ? cut : 88).trim();
  return {
    title: `${head}…`,
    snippet: cleanText,
  };
}

function normalizeExplanation(rawExplanation, item) {
  const source = isPlainObject(rawExplanation) ? rawExplanation : {};
  const rawTerms =
    source.matching_terms ??
    source.matched_terms ??
    source.terms ??
    item.matching_terms ??
    null;

  let matchingTerms = null;
  if (Array.isArray(rawTerms)) {
    matchingTerms = rawTerms
      .map((entry) => {
        if (typeof entry === 'string') {
          return { term: entry, weight: null, tf: null, idf: null };
        }
        if (isPlainObject(entry) && typeof (entry.term ?? entry.token) === 'string') {
          return {
            term: String(entry.term ?? entry.token),
            weight: toFiniteNumber(entry.weight ?? entry.contribution ?? entry.score ?? entry.tfidf),
            tf: toFiniteNumber(entry.tf),
            idf: toFiniteNumber(entry.idf),
          };
        }
        return null;
      })
      .filter(Boolean);
  }

  const rawConcepts =
    source.latent_concepts ??
    source.concepts ??
    source.dimensions ??
    source.svd_components ??
    item.latent_concepts ??
    null;

  let latentConcepts = null;
  if (Array.isArray(rawConcepts)) {
    latentConcepts = rawConcepts
      .map((entry, idx) => {
        if (!isPlainObject(entry)) return null;
        const dim = toFiniteNumber(entry.dimension ?? entry.component ?? entry.topic ?? entry.index);
        const weight = toFiniteNumber(entry.weight ?? entry.score ?? entry.contribution ?? entry.loading);
        const topTerms = Array.isArray(entry.top_terms ?? entry.terms)
          ? (entry.top_terms ?? entry.terms).filter((t) => typeof t === 'string')
          : [];
        return {
          dimension: dim !== null ? dim : idx + 1,
          weight,
          topTerms,
        };
      })
      .filter(Boolean);
  }

  const notes = typeof source.notes === 'string' ? source.notes.trim() : '';

  return {
    matchingTerms,
    latentConcepts,
    notes,
  };
}

function normalizeResultList(rawList) {
  if (!Array.isArray(rawList)) {
    throw new ApiError('Unexpected response format: results list is missing or not an array.', {
      code: 'VALIDATION_ERROR',
    });
  }

  const preliminary = rawList.map((item, idx) => {
    if (!isPlainObject(item)) {
      throw new ApiError(`Invalid result entry at index ${idx}.`, {
        code: 'VALIDATION_ERROR',
      });
    }

    const rawId = item.doc_id ?? item.docId ?? item['Doc ID'] ?? item.id;
    if (rawId === undefined || rawId === null || String(rawId).trim() === '') {
      throw new ApiError(`Result at index ${idx} is missing a document identifier.`, {
        code: 'VALIDATION_ERROR',
      });
    }
    const docId = String(rawId);

    const score = toFiniteNumber(item.score ?? item.Score);
    if (score === null) {
      throw new ApiError(`Result ${docId} is missing a numeric score.`, {
        code: 'VALIDATION_ERROR',
      });
    }

    const rankVal = toFiniteNumber(item.rank ?? item.Rank);
    const normalizedScore = toFiniteNumber(item.normalized_score ?? item.normalizedScore);
    const rawSnippet =
      item.snippet ??
      item.text ??
      item.body ??
      item.content ??
      item['Text (first 200 chars)'] ??
      '';
    const { title, snippet } = deriveTitleAndSnippet(docId, item.title ?? item.Title, rawSnippet);

    return {
      rank: rankVal !== null ? Math.max(1, Math.round(rankVal)) : idx + 1,
      uid: item.uid ? String(item.uid) : docId,
      dataset: typeof item.dataset === 'string' ? item.dataset : null,
      docId,
      title,
      snippet,
      score,
      normalizedScore,
      explanation: normalizeExplanation(item.explanation, item),
    };
  });

  // Compute deterministic normalized scores in [0, 1] only when the backend
  // does not supply normalized_score explicitly (e.g. raw cross-encoder logits).
  const needsNormalization = preliminary.some((r) => r.normalizedScore === null);
  if (needsNormalization && preliminary.length > 0) {
    const scores = preliminary.map((r) => r.score);
    const maxScore = Math.max(...scores);
    const minScore = Math.min(...scores);
    const hasNegatives = minScore < 0;

    return preliminary.map((r) => {
      if (r.normalizedScore !== null) {
        return {
          ...r,
          normalizedScore: Math.max(0, Math.min(1, r.normalizedScore)),
          scoreNormalizedClientSide: false,
        };
      }
      let derived;
      if (maxScore === minScore) {
        derived = maxScore > 0 ? 1 : 0;
      } else if (hasNegatives) {
        derived = (r.score - minScore) / (maxScore - minScore);
      } else if (maxScore <= 1 && minScore >= 0) {
        derived = r.score;
      } else {
        derived = r.score / maxScore;
      }
      return {
        ...r,
        normalizedScore: Math.max(0, Math.min(1, derived)),
        scoreNormalizedClientSide: true,
      };
    });
  }

  return preliminary.map((r) => ({
    ...r,
    normalizedScore: Math.max(0, Math.min(1, r.normalizedScore ?? 0)),
    scoreNormalizedClientSide: false,
  }));
}

async function requestJson(path, { method = 'GET', body, signal } = {}) {
  const url = `${API_BASE}${path}`;
  let response;

  try {
    response = await fetch(url, {
      method,
      headers: {
        Accept: 'application/json',
        ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    if (err?.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      'Unable to reach the FastAPI backend at /api (proxied to http://localhost:8000).',
      {
        code: 'NETWORK_ERROR',
        detail: err instanceof Error ? err.message : String(err),
      }
    );
  }

  const contentType = response.headers.get('content-type') || '';
  let payload = null;

  if (contentType.includes('application/json')) {
    try {
      payload = await response.json();
    } catch {
      throw new ApiError(`Backend returned invalid JSON for ${path}.`, {
        status: response.status,
        code: 'PARSE_ERROR',
      });
    }
  } else {
    const text = await response.text().catch(() => '');
    if (!response.ok) {
      throw new ApiError(
        `Backend error (${response.status}) on ${path}. Verify the FastAPI server is running on port 8000.`,
        {
          status: response.status,
          code: 'HTTP_ERROR',
          detail: text.slice(0, 200),
        }
      );
    }
    throw new ApiError(`Expected JSON response from ${path}, received "${contentType || 'unknown'}".`, {
      status: response.status,
      code: 'VALIDATION_ERROR',
      detail: text.slice(0, 200),
    });
  }

  if (!response.ok) {
    const detail =
      (isPlainObject(payload) && (payload.detail || payload.message || payload.error)) ||
      `HTTP ${response.status}`;
    throw new ApiError(
      typeof detail === 'string' ? detail : `Backend returned HTTP ${response.status}.`,
      {
        status: response.status,
        code: 'HTTP_ERROR',
        detail: typeof detail === 'string' ? detail : JSON.stringify(detail),
      }
    );
  }

  return payload;
}

/**
 * POST /api/search
 */
export async function searchDocuments({ query, model, dataset = 'cisi', topK = 10, signal }) {
  const trimmed = String(query ?? '').trim();
  if (!trimmed) {
    return {
      query: '',
      model,
      dataset,
      latencyMs: null,
      results: [],
    };
  }

  const modelMeta = RETRIEVAL_MODELS.find((m) => m.id === model || m.backendKey === model);
  const payload = await requestJson('/search', {
    method: 'POST',
    body: {
      query: trimmed,
      model: modelMeta ? modelMeta.id : model,
      dataset,
      top_k: topK,
    },
    signal,
  });

  if (!isPlainObject(payload) && !Array.isArray(payload)) {
    throw new ApiError('Unexpected /api/search response shape.', {
      code: 'VALIDATION_ERROR',
    });
  }

  const rawResults = Array.isArray(payload) ? payload : payload.results ?? payload.hits ?? payload.documents;
  const results = normalizeResultList(rawResults);

  return {
    query: typeof payload.query === 'string' ? payload.query : trimmed,
    model: canonicalModelName(payload.model || model),
    dataset: typeof payload.dataset === 'string' ? payload.dataset : dataset,
    latencyMs: toFiniteNumber(payload.latency_ms ?? payload.latencyMs),
    results,
  };
}

/**
 * POST /api/compare
 */
export async function compareModels({
  query,
  dataset = 'cisi',
  topK = 10,
  models = COMPARE_MODEL_IDS,
  signal,
}) {
  const trimmed = String(query ?? '').trim();
  if (!trimmed) {
    return { query: '', dataset, columns: [] };
  }

  const payload = await requestJson('/compare', {
    method: 'POST',
    body: {
      query: trimmed,
      dataset,
      top_k: topK,
      models,
    },
    signal,
  });

  if (!isPlainObject(payload)) {
    throw new ApiError('Unexpected /api/compare response shape: expected a JSON object.', {
      code: 'VALIDATION_ERROR',
    });
  }

  const rawMap = payload.models ?? payload.results ?? payload.comparisons ?? payload;
  const columns = [];

  if (Array.isArray(rawMap)) {
    for (const entry of rawMap) {
      if (!isPlainObject(entry) || !entry.model) continue;
      columns.push({
        model: canonicalModelName(entry.model),
        results: normalizeResultList(entry.results ?? []),
      });
    }
  } else if (isPlainObject(rawMap)) {
    const normalizedEntries = new Map();
    for (const [key, value] of Object.entries(rawMap)) {
      if (!Array.isArray(value)) continue;
      normalizedEntries.set(canonicalModelName(key), normalizeResultList(value));
    }

    // Order strictly by COMPARE_MODEL_IDS first, then any extra models returned
    for (const expectedModel of models) {
      if (normalizedEntries.has(expectedModel)) {
        columns.push({
          model: expectedModel,
          results: normalizedEntries.get(expectedModel),
        });
        normalizedEntries.delete(expectedModel);
      }
    }
    for (const [model, results] of normalizedEntries.entries()) {
      columns.push({ model, results });
    }
  }

  if (columns.length === 0) {
    throw new ApiError('No model columns found in /api/compare response.', {
      code: 'VALIDATION_ERROR',
    });
  }

  return {
    query: typeof payload.query === 'string' ? payload.query : trimmed,
    dataset: typeof payload.dataset === 'string' ? payload.dataset : dataset,
    columns: columns.slice(0, 4),
  };
}

/**
 * GET /api/eval?dataset=<dataset>
 */
export async function fetchEvaluation({ dataset = 'cisi', signal } = {}) {
  const params = new URLSearchParams({ dataset });
  const payload = await requestJson(`/eval?${params.toString()}`, {
    method: 'GET',
    signal,
  });

  if (!isPlainObject(payload) && !Array.isArray(payload)) {
    throw new ApiError('Unexpected /api/eval response shape.', {
      code: 'VALIDATION_ERROR',
    });
  }

  const rawMetrics = Array.isArray(payload)
    ? payload
    : payload.metrics ?? payload.models ?? payload.table ?? payload.results;

  if (!Array.isArray(rawMetrics) || rawMetrics.length === 0) {
    throw new ApiError('Evaluation response did not contain a valid metrics array.', {
      code: 'VALIDATION_ERROR',
    });
  }

  const metrics = rawMetrics.map((row, idx) => {
    if (!isPlainObject(row)) {
      throw new ApiError(`Invalid metric row at index ${idx}.`, { code: 'VALIDATION_ERROR' });
    }
    const model = canonicalModelName(row.model ?? row.Model ?? row.name);
    const map = toFiniteNumber(row.map ?? row.MAP);
    const mrr = toFiniteNumber(row.mrr ?? row.MRR);
    const ndcg10 = toFiniteNumber(row.ndcg_at_10 ?? row.ndcg10 ?? row['nDCG@10'] ?? row.ndcg);
    const p10 = toFiniteNumber(row.p_at_10 ?? row.p10 ?? row['P@10'] ?? row.precision_at_10);
    const indexBuildS = toFiniteNumber(
      row.index_build_s ?? row.build_time_s ?? row['Index Build (s)']
    );
    const avgLatencyMs = toFiniteNumber(
      row.avg_latency_ms ?? row.latency_ms ?? row['Avg Latency (ms)']
    );

    if (map === null || mrr === null || ndcg10 === null || p10 === null) {
      throw new ApiError(`Metric row for "${model}" is missing required MAP/MRR/nDCG@10/P@10 fields.`, {
        code: 'VALIDATION_ERROR',
      });
    }

    return {
      model,
      map,
      mrr,
      ndcg10,
      p10,
      indexBuildS,
      avgLatencyMs,
    };
  });

  // Optional Precision-Recall curves per model
  let prCurves = null;
  const rawPr = !Array.isArray(payload)
    ? payload.pr_curves ?? payload.prCurves ?? payload.precision_recall ?? null
    : null;

  if (isPlainObject(rawPr)) {
    const parsedCurves = [];
    for (const [modelKey, points] of Object.entries(rawPr)) {
      if (!Array.isArray(points)) continue;
      const validPoints = points
        .map((pt) => {
          if (isPlainObject(pt)) {
            const recall = toFiniteNumber(pt.recall ?? pt.r);
            const precision = toFiniteNumber(pt.precision ?? pt.p);
            if (recall !== null && precision !== null) {
              return { recall, precision };
            }
          }
          if (Array.isArray(pt) && pt.length >= 2) {
            const recall = toFiniteNumber(pt[0]);
            const precision = toFiniteNumber(pt[1]);
            if (recall !== null && precision !== null) {
              return { recall, precision };
            }
          }
          return null;
        })
        .filter(Boolean)
        .sort((a, b) => a.recall - b.recall);

      if (validPoints.length >= 2) {
        parsedCurves.push({
          model: canonicalModelName(modelKey),
          points: validPoints,
        });
      }
    }
    if (parsedCurves.length > 0) {
      prCurves = parsedCurves;
    }
  }

  return {
    dataset: !Array.isArray(payload) && typeof payload.dataset === 'string' ? payload.dataset : dataset,
    metrics,
    prCurves,
  };
}

/**
 * GET /api/lsi?dataset=<dataset>[&k=<int>]
 */
export async function fetchLsiData({ dataset = 'cisi', k, signal } = {}) {
  const params = new URLSearchParams({ dataset });
  if (k !== undefined && k !== null) {
    params.set('k', String(k));
  }

  const payload = await requestJson(`/lsi?${params.toString()}`, {
    method: 'GET',
    signal,
  });

  if (!isPlainObject(payload)) {
    throw new ApiError('Unexpected /api/lsi response shape: expected a JSON object.', {
      code: 'VALIDATION_ERROR',
    });
  }

  const rawSingular =
    payload.singular_values ?? payload.singularValues ?? payload.scree_singular_values ?? payload.scree;

  if (!Array.isArray(rawSingular) || rawSingular.length === 0) {
    throw new ApiError('LSI response is missing a non-empty singular_values array.', {
      code: 'VALIDATION_ERROR',
    });
  }

  const singularValues = rawSingular
    .map((val, idx) => {
      if (isPlainObject(val)) {
        const sigma = toFiniteNumber(val.value ?? val.sigma ?? val.singular_value);
        const component = toFiniteNumber(val.component ?? val.index ?? val.k) ?? idx + 1;
        return sigma !== null ? { component, value: sigma } : null;
      }
      const sigma = toFiniteNumber(val);
      return sigma !== null ? { component: idx + 1, value: sigma } : null;
    })
    .filter(Boolean);

  if (singularValues.length === 0) {
    throw new ApiError('LSI singular_values contained no valid numeric values.', {
      code: 'VALIDATION_ERROR',
    });
  }

  const rawPerf =
    payload.performance ??
    payload.map_by_k ??
    payload.lsi_map ??
    payload.sweep ??
    payload.metrics ??
    [];

  let performance = [];
  if (Array.isArray(rawPerf)) {
    performance = rawPerf
      .map((entry) => {
        if (!isPlainObject(entry)) return null;
        const kVal = toFiniteNumber(entry.k ?? entry.dimensions ?? entry.rank);
        const mapVal = toFiniteNumber(entry.map ?? entry.MAP);
        if (kVal === null || mapVal === null) return null;
        return {
          k: Math.round(kVal),
          map: mapVal,
          mrr: toFiniteNumber(entry.mrr ?? entry.MRR),
          ndcg10: toFiniteNumber(entry.ndcg_at_10 ?? entry.ndcg10 ?? entry['nDCG@10']),
          p10: toFiniteNumber(entry.p_at_10 ?? entry.p10 ?? entry['P@10']),
        };
      })
      .filter(Boolean)
      .sort((a, b) => a.k - b.k);
  } else if (isPlainObject(rawPerf)) {
    performance = Object.entries(rawPerf)
      .map(([kStr, mapRaw]) => {
        const kVal = toFiniteNumber(kStr);
        const mapVal = toFiniteNumber(mapRaw);
        if (kVal === null || mapVal === null) return null;
        return { k: Math.round(kVal), map: mapVal, mrr: null, ndcg10: null, p10: null };
      })
      .filter(Boolean)
      .sort((a, b) => a.k - b.k);
  }

  return {
    dataset: typeof payload.dataset === 'string' ? payload.dataset : dataset,
    maxK:
      toFiniteNumber(payload.max_k ?? payload.maxK) ??
      Math.max(
        singularValues[singularValues.length - 1].component,
        performance.length > 0 ? performance[performance.length - 1].k : 0
      ),
    defaultK:
      toFiniteNumber(payload.selected_k ?? payload.default_k ?? payload.defaultK) ??
      (performance.length > 0 ? performance[Math.floor(performance.length / 2)].k : 100),
    singularValues,
    performance,
  };
}

/**
 * Safe plain-text tokenization for highlighting query terms inside snippets
 * without ever injecting HTML into the DOM.
 */
export function tokenizeSnippetForHighlight(text, query) {
  const safeText = typeof text === 'string' ? text : '';
  if (!safeText) return [];

  const rawTerms = String(query ?? '')
    .toLowerCase()
    .match(/[a-z0-9]{2,}/g);

  if (!rawTerms || rawTerms.length === 0) {
    return [{ text: safeText, match: false }];
  }

  const uniqueTerms = Array.from(new Set(rawTerms)).sort((a, b) => b.length - a.length);
  const escaped = uniqueTerms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const pattern = new RegExp(`(${escaped.join('|')})`, 'gi');

  const segments = [];
  let lastIndex = 0;
  let match;

  while ((match = pattern.exec(safeText)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ text: safeText.slice(lastIndex, match.index), match: false });
    }
    segments.push({ text: match[0], match: true });
    lastIndex = pattern.lastIndex;
    if (match[0].length === 0) {
      pattern.lastIndex += 1;
    }
  }

  if (lastIndex < safeText.length) {
    segments.push({ text: safeText.slice(lastIndex), match: false });
  }

  return segments;
}
