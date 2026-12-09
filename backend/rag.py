
import html
import json
import logging
import math
import os
import re
import time
from typing import Iterator, List, Set, Tuple

import httpx
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.confidence import (
    RERANK_POOL,
    answer_confidence,
    as_probs,
    grounding_summary,
    load_confidence_model,
    sigmoid,
)
from backend.engine import (
    get_dataset_bundle,
    retrieve_across_datasets,
    retrieve_with_model,
)
from backend.preprocessing import STEMMER, preprocess
from backend.retrievers import get_cross_encoder, rerank

log = logging.getLogger("nimbus.rag")

LLM_PROVIDER = "ollama"
LLM_BASE_URL = "http://localhost:11434/v1"
LLM_MODEL = "qwen3:0.6b"
LLM_API_KEY = ""
LLM_REASONING_EFFORT = ""


GROUNDING_MODE = os.getenv("GROUNDING_MODE", "nli")
NLI_MODEL_NAME = os.getenv("NLI_MODEL", "cross-encoder/nli-MiniLM2-L6-H768")
NLI_SUPPORT_THRESHOLD = float(os.getenv("NLI_SUPPORT_THRESHOLD", "0.5"))
RELEVANCE_SUPPORT_THRESHOLD = float(os.getenv("RAG_SUPPORT_THRESHOLD", "0.30"))

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
WORD = re.compile(r"[A-Za-z0-9]+")
CITE = re.compile(r"\[(\d+)\]")
MAX_CONTEXT_CHARS = 1200

router = APIRouter(prefix="/api")

def _headers():
    return {"Content-Type": "application/json"}

def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------
# Google-style snippets: best N-sentence window + <mark> highlighting
# --------------------------------------------------------------------------
def best_snippet(text: str, stems: Set[str], window: int = 2, max_chars: int = 320) -> str:
    sents = SENT_SPLIT.split(text.strip())
    if not sents:
        return ""
    if len(sents) <= window:
        return text[:max_chars]

    def score(chunk: str) -> float:
        toks = set(preprocess(chunk))
        return len(toks & stems) / math.sqrt(len(toks) or 1)

    best = max(range(len(sents) - window + 1), key=lambda i: score(" ".join(sents[i:i + window])))
    snippet = " ".join(sents[best:best + window])
    return snippet if len(snippet) <= max_chars else snippet[:max_chars].rsplit(" ", 1)[0] + "…"


def highlight(text: str, stems: Set[str]) -> str:
    """HTML-escape text and wrap query-term matches (stem-aware) in <mark>."""
    out, last = [], 0
    for m in WORD.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        w = html.escape(m.group(0))
        out.append(f"<mark>{w}</mark>" if STEMMER.stem(m.group(0).lower()) in stems else w)
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def rich_results(bundle, ranked: List[Tuple[str, float]], query: str) -> List[dict]:
    stems = set(preprocess(query))
    rows = []
    for i, (did, score) in enumerate(ranked, start=1):
        text = bundle.docs.get(did, "")
        rows.append({
            "rank": i,
            "doc_id": did,
            "score": float(score),
            "snippet_html": highlight(best_snippet(text, stems), stems),
            "text": text[:500],
        })
    return rows


# --------------------------------------------------------------------------
# Retrieval for RAG: Hybrid -> cross-encoder rerank (raw logits kept)
# --------------------------------------------------------------------------
def retrieve_for_rag(bundle, query: str, k: int = 5, pool: int = RERANK_POOL):
    """Returns (top-k [(doc_id, logit)], all pool logits for query-level confidence)."""
    candidates = bundle.hybrid.search(query, top_k=pool)
    reranked = rerank(query, candidates, bundle.docs, top_n=pool)
    return reranked[:k], [s for _, s in reranked]


# --------------------------------------------------------------------------
# LLM client (OpenAI-compatible: Gemini, Ollama, Groq, OpenRouter, OpenAI)
# --------------------------------------------------------------------------
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "gemini-2.5-flash-lite")
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _payload(messages, max_tokens, temperature, stream, model=None):
    return {
        "model": model or LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
def _models_to_try() -> List[str]:
    return [LLM_MODEL]

def stream_chat(messages, max_tokens=600, temperature=0.2, retries=3) -> Iterator[str]:
    last_err = None
    for model in _models_to_try():
        for attempt in range(retries):
            yielded = False
            try:
                with httpx.stream(
                    "POST",
                    f"{LLM_BASE_URL}/chat/completions",
                    json=_payload(messages, max_tokens, temperature, True, model=model),
                    headers=_headers(),
                    timeout=httpx.Timeout(60.0, connect=5.0),
                ) as r:
                    if r.status_code in RETRYABLE_STATUS:
                        last_err = httpx.HTTPStatusError(
                            f"{r.status_code} on {model}: {r.read().decode(errors='ignore')[:200]}",
                            request=r.request,
                            response=r,
                        )
                        log.warning("LLM %s returned %s (attempt %d/%d)", model, r.status_code, attempt + 1, retries)
                        time.sleep(min(2 ** attempt, 8))
                        continue

                    r.raise_for_status()
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                        if delta:
                            yielded = True
                            yield delta
                    return
            except httpx.HTTPError as e:
                if yielded:
                    raise  # don't retry mid-stream
                last_err = e
                time.sleep(min(2 ** attempt, 8))

    raise last_err or RuntimeError("All LLM attempts failed")


def chat(messages, max_tokens=200, temperature=0.4, retries=2) -> str:
    last_err = None
    for model in _models_to_try():
        for attempt in range(retries):
            try:
                r = httpx.post(
                    f"{LLM_BASE_URL}/chat/completions",
                    json=_payload(messages, max_tokens, temperature, False, model=model),
                    headers=_headers(),
                    timeout=httpx.Timeout(30.0, connect=5.0),
                )
                if r.status_code in RETRYABLE_STATUS:
                    last_err = httpx.HTTPStatusError(
                        f"{r.status_code} on {model}", request=r.request, response=r
                    )
                    time.sleep(min(2 ** attempt, 4))
                    continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            except httpx.HTTPError as e:
                last_err = e
                time.sleep(min(2 ** attempt, 4))
    raise last_err or RuntimeError("All LLM attempts failed")

# --------------------------------------------------------------------------
# Prompting
# --------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are the answer box of a search engine. Answer the question using ONLY the "
    "numbered sources. Cite every sentence with its source number like [1] or [2][3]. "
    "Be concise: at most 4 sentences. Do not use outside knowledge. If the sources do "
    "not contain the answer, reply exactly: INSUFFICIENT_EVIDENCE"
)


def build_messages(query: str, source_texts: List[str]):
    context = "\n\n".join(
        f"[{i}] {t[:MAX_CONTEXT_CHARS]}" for i, t in enumerate(source_texts, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {query}"},
    ]


def related_searches(query: str, answer: str) -> List[str]:
    try:
        text = chat([
            {"role": "system", "content": "Suggest 3 short related search queries. One per line, no numbering, no extra text."},
            {"role": "user", "content": f"Query: {query}\nAnswer: {answer}"},
        ])
    except Exception:
        return []
    lines = [re.sub(r"^[\-\*\d\.\)\s]+", "", l).strip() for l in text.splitlines()]
    return [l for l in lines if l][:3]


# --------------------------------------------------------------------------
# Grounding: does the cited source ENTAIL the sentence?
#   NLI is the right tool (relevance != support). Premise = the source passages
#   most similar to the sentence; hypothesis = the sentence.
# --------------------------------------------------------------------------
_NLI = None


def get_nli():
    global _NLI
    if _NLI is None:
        from sentence_transformers import CrossEncoder
        from backend.retrievers import get_device

        _NLI = CrossEncoder(NLI_MODEL_NAME, device=get_device())
    return _NLI


def _entailment_index(model) -> int:
    labels = getattr(getattr(model, "model", None), "config", None)
    id2label = getattr(labels, "id2label", None) or {}
    for i, name in id2label.items():
        if "entail" in str(name).lower():
            return int(i)
    return 1  # sentence-transformers NLI models: [contradiction, entailment, neutral]


def score_support(pairs: List[Tuple[str, str]]):
    """pairs = (premise, hypothesis). Returns (scores in [0,1], mode, threshold)."""
    if GROUNDING_MODE == "nli":
        try:
            nli = get_nli()
            raw = nli.predict(pairs, batch_size=16, show_progress_bar=False)
            probs = as_probs(np.asarray(raw))
            return probs[:, _entailment_index(nli)].tolist(), "nli", NLI_SUPPORT_THRESHOLD
        except Exception as e:  # model missing / offline: degrade, don't fail the answer
            log.warning("NLI grounding unavailable (%s); using relevance proxy", e)

    raw = get_cross_encoder().predict(
        [(hyp, prem) for prem, hyp in pairs], batch_size=16, show_progress_bar=False
    )
    return [float(sigmoid(float(s))) for s in raw], "relevance", RELEVANCE_SUPPORT_THRESHOLD


def verify_citations(answer: str, source_texts: List[str]) -> dict:
    pairs, meta, uncited = [], [], 0
    for idx, sent in enumerate(SENT_SPLIT.split(answer.strip())):
        clean = CITE.sub("", sent).strip()
        if not clean:
            continue
        cited = sorted({int(n) for n in CITE.findall(sent) if 1 <= int(n) <= len(source_texts)})
        if not cited:
            uncited += 1
            continue
        stems = set(preprocess(clean))
        for n in cited:
            src = source_texts[n - 1]
            premise = best_snippet(src, stems, window=3, max_chars=700) or src[:700]
            pairs.append((premise, clean))
            meta.append((idx, clean, n))

    if not pairs:
        return grounding_summary([], [], uncited, NLI_SUPPORT_THRESHOLD, GROUNDING_MODE)

    scores, mode, threshold = score_support(pairs)
    return grounding_summary(meta, scores, uncited, threshold, mode)


# --------------------------------------------------------------------------
# The streaming pipeline
# --------------------------------------------------------------------------
def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def answer_stream(bundle, query: str, k: int = 5) -> Iterator[str]:
    t0 = time.perf_counter()
    cm = load_confidence_model(bundle.name)

    ranked, pool_logits = retrieve_for_rag(bundle, query, k=k)
    source_texts = [bundle.docs[did] for did, _ in ranked]
    doc_probs = [cm.doc_prob(logit) for _, logit in ranked]
    retrieval_conf = cm.query_prob(pool_logits)

    # 1) sources first, so the result list appears instantly like a SERP
    yield sse("sources", {
        "results": [
            {**row, "relevance": round(p, 3)}
            for row, p in zip(rich_results(bundle, ranked, query), doc_probs)
        ],
        "retrieval_ms": _ms(t0),
        "calibrated": cm.calibrated,
        "retrieval_confidence": round(retrieval_conf, 3),
    })

    # 2) abstain early if retrieval confidence is below the data-driven threshold
    if not ranked or retrieval_conf < cm.abstain_threshold:
        yield sse("abstain", {
            "reason": "low_retrieval_confidence",
            "confidence": round(retrieval_conf, 3),
            "threshold": round(cm.abstain_threshold, 3),
        })
        yield sse("done", {"latency_ms": _ms(t0)})
        return


    # 3) stream the answer
    parts: List[str] = []
    try:
        for tok in stream_chat(build_messages(query, source_texts)):
            parts.append(tok)
            yield sse("token", tok)
    except httpx.HTTPError as e:
        yield sse("error", {"message": f"LLM unavailable: {e}"})
        yield sse("done", {"latency_ms": _ms(t0)})
        return

    answer = "".join(parts).strip()
    if answer.startswith("INSUFFICIENT_EVIDENCE"):
        yield sse("abstain", {"reason": "model_insufficient_evidence"})
    else:
        # 4) grounding check, final confidence label, related searches
        grounding = verify_citations(answer, source_texts)
        yield sse("grounding", grounding)
        yield sse("confidence", answer_confidence(
            retrieval_conf, grounding["grounding"], grounding["uncited_sentences"],
            cm.abstain_threshold,
        ) | {"calibrated": cm.calibrated})
        yield sse("related", related_searches(query, answer))

    yield sse("done", {"latency_ms": _ms(t0)})


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
class RichSearchRequest(BaseModel):
    query: str
    model: str = "Hybrid"
    dataset: str = "cisi"
    top_k: int = Field(default=10, ge=1, le=100)

class AnswerRequest(BaseModel):
    query: str
    dataset: str = "cisi"
    top_k: int = Field(default=5, ge=1, le=8)


@router.post("/search/rich")
def search_rich(req: RichSearchRequest):
    try:
        if req.dataset == "all":
            stems = set(preprocess(req.query))
            ranked = retrieve_across_datasets(req.model, req.query, req.top_k)
            rows = [
                {
                    "rank": i,
                    "uid": f"{ds}:{did}",
                    "dataset": ds,
                    "doc_id": did,
                    "score": float(score),
                    "snippet_html": highlight(best_snippet(text, stems), stems),
                    "text": text[:500],
                }
                for i, (ds, did, score, text) in enumerate(ranked, start=1)
            ]
            return {
                "query": req.query,
                "model": req.model,
                "dataset": "all",
                "results": rows,
            }

        bundle = get_dataset_bundle(req.dataset)
        results = retrieve_with_model(bundle, req.model, req.query, req.top_k)
        return {
            "query": req.query,
            "model": req.model,
            "dataset": req.dataset,
            "results": rich_results(bundle, results, req.query),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    
@router.post("/answer/stream")
def answer(req: AnswerRequest):
    try:
        bundle = get_dataset_bundle(req.dataset)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return StreamingResponse(
        answer_stream(bundle, req.query, req.top_k),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/calibration")
def calibration(dataset: str = "cisi"):
    cm = load_confidence_model(dataset)
    return {
        "dataset": dataset,
        "calibrated": cm.calibrated,
        "abstain_threshold": cm.abstain_threshold,
        "metrics": cm.metrics,
    }