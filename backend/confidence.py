"""
backend/confidence.py -- calibrated confidence scoring for Nimbus / RAG

Problem with the old score: sigmoid(cross-encoder logit) looks like a probability
but was never checked against ground truth, and the abstention cutoff (0.05) was
a guess.

What this does instead
  * Fits two small logistic calibrators per dataset, using the relevance
    judgments (qrels) as ground truth:
        doc    P(passage is relevant | its reranker logit)
        query  P(top-1 passage is relevant | shape of the top-k reranker logits)
  * Reports honest quality numbers (ECE, Brier, AUROC) computed OUT-OF-FOLD,
    raw vs calibrated, so you can see whether calibration actually helped.
  * Picks the abstention threshold from the query-level risk/coverage curve
    ("answer only when precision >= target") instead of guessing.

Limits (worth stating in a report)
  * Calibrators are per dataset; they do not transfer to a different corpus.
  * qrels are incomplete (especially Natural Questions): an unjudged passage
    counts as non-relevant, so calibrated probabilities are conservative.
  * The final high/medium/low label combines retrieval and grounding with fixed
    cutoffs. Those cutoffs are heuristics, not learned.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

CAL_DIR = Path(os.getenv("CALIBRATION_DIR", "backend/data/calibration"))
DEFAULT_MIN_RELEVANCE = float(os.getenv("RAG_MIN_RELEVANCE", "0.05"))
# Size of the hybrid candidate pool that is reranked. Calibration is fitted on
# this pool size, so re-run the benchmark if you change it.
RERANK_POOL = int(os.getenv("RAG_POOL", "30"))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def query_features(logits: Sequence[float]) -> np.ndarray:
    """[top1 logit, gap top1-top2, mean of top-5, std of top-10]"""
    l = np.sort(np.asarray(logits, dtype=float))[::-1]
    if l.size == 0:
        return np.zeros(4)
    l2 = l[1] if l.size > 1 else l[0]
    spread = float(l[:10].std()) if l.size > 1 else 0.0
    return np.array([l[0], l[0] - l2, float(l[:5].mean()), spread])


# --------------------------------------------------------------------------
# Calibrator (standardise -> logistic), stored as plain JSON numbers
# --------------------------------------------------------------------------
@dataclass
class LinearCalibrator:
    mean: List[float]
    scale: List[float]
    coef: List[float]
    intercept: float

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        z = (X - np.asarray(self.mean)) / np.asarray(self.scale)
        return sigmoid(z @ np.asarray(self.coef) + self.intercept)


def fit_linear(X, y) -> LinearCalibrator:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(X), y)
    return LinearCalibrator(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=lr.coef_[0].tolist(),
        intercept=float(lr.intercept_[0]),
    )


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def expected_calibration_error(p, y, bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (p >= lo) & (p <= hi) if i == 0 else (p > lo) & (p <= hi)
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def calibration_metrics(p, y) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, float)
    out = {
        "n": int(len(y)),
        "base_rate": round(float(y.mean()), 4),
        "ece": round(expected_calibration_error(p, y), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "auroc": None,
    }
    if len(set(y.tolist())) == 2:
        from sklearn.metrics import roc_auc_score

        out["auroc"] = round(float(roc_auc_score(y, p)), 4)
    return out


def _oof_predict(X, y, groups=None, n_splits: int = 5, seed: int = 0):
    """Out-of-fold predictions; None when there is too little data."""
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    X, y = np.asarray(X, float), np.asarray(y, int)
    minority = int(min(y.sum(), len(y) - y.sum()))
    if minority < 2:
        return None

    if groups is not None:
        n_groups = len(set(groups.tolist()))
        if n_groups < 2:
            return None
        splits = GroupKFold(n_splits=min(n_splits, n_groups)).split(X, y, groups)
    else:
        splits = StratifiedKFold(
            n_splits=min(n_splits, minority), shuffle=True, random_state=seed
        ).split(X, y)

    oof = np.zeros(len(y))
    for tr, te in splits:
        if len(set(y[tr].tolist())) < 2:
            oof[te] = float(y[tr].mean())
            continue
        oof[te] = fit_linear(X[tr], y[tr]).predict(X[te])
    return oof


def choose_threshold(p, y, target_precision: float = 0.8, min_coverage: float = 0.1):
    """
    Largest-coverage threshold whose answered queries reach `target_precision`.
    Returns (threshold, met_target, coverage, precision).
    """
    p, y = np.asarray(p, float), np.asarray(y, float)
    n = len(p)
    if n == 0:
        return DEFAULT_MIN_RELEVANCE, False, 0.0, 0.0

    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    ranks = np.arange(1, n + 1)
    cum_precision = np.cumsum(ys) / ranks
    ok = np.where((cum_precision >= target_precision) & (ranks / n >= min_coverage))[0]
    if ok.size == 0:
        return 0.5, False, 0.0, 0.0

    i = int(ok[-1])
    thr = float(ps[i])
    answered = p >= thr
    return thr, True, float(answered.mean()), float(y[answered].mean())


# --------------------------------------------------------------------------
# The per-dataset confidence model
# --------------------------------------------------------------------------
@dataclass
class ConfidenceModel:
    dataset: str
    doc: Optional[LinearCalibrator] = None
    query: Optional[LinearCalibrator] = None
    abstain_threshold: float = DEFAULT_MIN_RELEVANCE
    metrics: dict = field(default_factory=dict)

    @property
    def calibrated(self) -> bool:
        return self.doc is not None and self.query is not None

    def doc_prob(self, logit: float) -> float:
        if self.doc is None:
            return float(sigmoid(logit))
        return float(self.doc.predict([[logit]])[0])

    def query_prob(self, logits: Sequence[float]) -> float:
        if len(logits) == 0:
            return 0.0
        if self.query is None:
            return float(sigmoid(max(logits)))
        return float(self.query.predict([query_features(logits)])[0])

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "doc": asdict(self.doc) if self.doc else None,
            "query": asdict(self.query) if self.query else None,
            "abstain_threshold": self.abstain_threshold,
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ConfidenceModel":
        return cls(
            dataset=d["dataset"],
            doc=LinearCalibrator(**d["doc"]) if d.get("doc") else None,
            query=LinearCalibrator(**d["query"]) if d.get("query") else None,
            abstain_threshold=float(d.get("abstain_threshold", DEFAULT_MIN_RELEVANCE)),
            metrics=d.get("metrics", {}),
        )


def _path(dataset: str, directory: Optional[Path] = None) -> Path:
    return (directory or CAL_DIR) / f"{dataset.replace('/', '__')}.json"


def save_confidence_model(model: ConfidenceModel, directory: Optional[Path] = None) -> Path:
    path = _path(model.dataset, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    return path


_CACHE: Dict[str, Tuple[float, ConfidenceModel]] = {}


def load_confidence_model(dataset: str, directory: Optional[Path] = None) -> ConfidenceModel:
    """Fitted model if the benchmark has been run, else an uncalibrated fallback."""
    path = _path(dataset, directory)
    if not path.exists():
        return ConfidenceModel(dataset=dataset)

    mtime = path.stat().st_mtime
    cached = _CACHE.get(str(path))
    if cached and cached[0] == mtime:
        return cached[1]

    model = ConfidenceModel.from_dict(json.loads(path.read_text(encoding="utf-8")))
    _CACHE[str(path)] = (mtime, model)
    return model


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------
def fit_from_reranked(
    dataset: str,
    reranked_by_qid: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, Set[str]],
    target_precision: float = 0.8,
    min_coverage: float = 0.1,
) -> ConfidenceModel:
    """
    reranked_by_qid: {qid: [(doc_id, cross_encoder_logit), ...]} (the production
    Hybrid -> reranker output). qrels: {qid: {relevant doc ids}}.
    """
    doc_X, doc_y, doc_g, q_X, q_y = [], [], [], [], []
    for qid, ranked in reranked_by_qid.items():
        rel = qrels.get(qid)
        if not rel or not ranked:
            continue
        for did, logit in ranked:
            doc_X.append([logit])
            doc_y.append(int(did in rel))
            doc_g.append(qid)
        q_X.append(query_features([s for _, s in ranked]))
        q_y.append(int(ranked[0][0] in rel))

    metrics: dict = {"n_queries": len(q_y), "n_candidates": len(doc_y), "pool": RERANK_POOL}
    model = ConfidenceModel(dataset=dataset, metrics=metrics)

    # ---- document-level
    if len(set(doc_y)) == 2:
        X, y, g = np.array(doc_X), np.array(doc_y), np.array(doc_g)
        metrics["doc"] = {"raw_sigmoid": calibration_metrics(sigmoid(X[:, 0]), y)}
        oof = _oof_predict(X, y, groups=g)
        if oof is not None:
            metrics["doc"]["calibrated_oof"] = calibration_metrics(oof, y)
        model.doc = fit_linear(X, y)

    # ---- query-level (+ abstention threshold)
    if len(set(q_y)) == 2:
        X, y = np.array(q_X), np.array(q_y)
        metrics["query"] = {"raw_sigmoid": calibration_metrics(sigmoid(X[:, 0]), y)}
        oof = _oof_predict(X, y)
        model.query = fit_linear(X, y)

        preds, honest = (oof, True) if oof is not None else (model.query.predict(X), False)
        if oof is not None:
            metrics["query"]["calibrated_oof"] = calibration_metrics(oof, y)

        thr, met, coverage, precision = choose_threshold(preds, y, target_precision, min_coverage)
        model.abstain_threshold = thr
        metrics["abstention"] = {
            "threshold": round(thr, 4),
            "target_precision": target_precision,
            "met_target": met,
            "coverage": round(coverage, 4),
            "precision": round(precision, 4),
            "out_of_fold": honest,
        }
    return model


# --------------------------------------------------------------------------
# Grounding helpers (pure functions so they can be unit-tested)
# --------------------------------------------------------------------------
def as_probs(raw) -> np.ndarray:
    """Softmax class logits; leaves rows alone if they already are probabilities."""
    raw = np.asarray(raw, dtype=float)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if (raw >= 0).all() and (raw <= 1).all() and np.allclose(raw.sum(axis=1), 1.0, atol=1e-3):
        return raw
    e = np.exp(raw - raw.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def grounding_summary(
    meta: Sequence[Tuple[int, str, int]],
    scores: Sequence[float],
    n_uncited: int,
    threshold: float,
    mode: str,
) -> dict:
    """
    meta: (sentence_index, sentence, source_number) per checked pair.
    A sentence counts as grounded if ANY of its cited sources supports it.
    """
    checks, supported_by_sentence = [], {}
    for (idx, sentence, source), score in zip(meta, scores):
        ok = float(score) >= threshold
        checks.append(
            {
                "sentence": sentence,
                "source": source,
                "support": round(float(score), 3),
                "supported": bool(ok),
            }
        )
        supported_by_sentence[idx] = supported_by_sentence.get(idx, False) or ok

    n = len(supported_by_sentence)
    grounding = sum(supported_by_sentence.values()) / n if n else 0.0
    return {
        "grounding": round(grounding, 3),
        "uncited_sentences": n_uncited,
        "checks": checks,
        "mode": mode,
        "threshold": threshold,
    }


def answer_confidence(retrieval: float, grounding: float, uncited: int, abstain_threshold: float) -> dict:
    """Heuristic high / medium / low label (cutoffs are NOT learned)."""
    if grounding < 0.5 or retrieval < max(0.35, abstain_threshold):
        label = "low"
    elif retrieval >= max(0.6, abstain_threshold) and grounding >= 0.8 and uncited == 0:
        label = "high"
    else:
        label = "medium"
    return {
        "label": label,
        "retrieval": round(float(retrieval), 3),
        "grounding": round(float(grounding), 3),
    }