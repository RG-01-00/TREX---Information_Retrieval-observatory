import time
import numpy as np
import pandas as pd

from dataclasses import dataclass, field
from typing import Dict, Set, Optional

from backend.data_loader import DATASET_NAMES, load_dataset
from backend.retrievers import VSMRetriever, LSIRetriever, DenseRetriever, HybridRetriever, rerank
from backend.evaluation import  (
    mean_average_precision,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    interpolated_pr_curve
)


DEFAULT_LSI_K = {
    "cisi": 1000,
    "beir/scifact/test": 1000,
    "beir/nfcorpus/test": 500,
    "beir/nq": 300,
}

@dataclass
class DatasetBundle:
    name: str
    docs: Dict[str, str]
    queries: Dict[str, str]
    qrels: Dict[str, Set[str]]
    vsm: object
    dense: object
    hybrid: object
    build_times_s: Dict[str, float]
    lsi_k: int = 1000
    _lsi: Optional[object] = None
    _scree_singular_values: Optional[np.ndarray] = None
    eval_df: Optional[pd.DataFrame] = None
    lsi_map_cache: Dict[int, float] = field(default_factory=dict)

    @property
    def lsi(self):
        if self._lsi is None:
            t0 = time.perf_counter()
            self._lsi = LSIRetriever(self.vsm, k=self.lsi_k)
            lsi_time = time.perf_counter() - t0
            self.build_times_s["LSI"] = self.build_times_s["VSM"] + lsi_time
        return self._lsi

    @property
    def scree_singular_values(self) -> np.ndarray:
        if self._scree_singular_values is None:
            max_k = min(self.vsm.tfidf_matrix.shape) - 1
            scree_k = min(300, max_k)
            if scree_k > self.lsi.k:
                A = self.vsm.tfidf_matrix.T.tocsc().astype(np.float64)
                _, s_all, _ = __import__("scipy.sparse.linalg", fromlist=["svds"]).svds(A, k=scree_k)
                self._scree_singular_values = np.sort(s_all)[::-1]
            else:
                self._scree_singular_values = self.lsi.S.copy()
        return self._scree_singular_values


DATASET_CACHE = {}


def get_dataset_bundle(name="cisi"):
    if name in DATASET_CACHE:
        return DATASET_CACHE[name]

    docs, queries, qrels = load_dataset(name)

    t0 = time.perf_counter()
    vsm = VSMRetriever(docs)
    vsm_time = time.perf_counter() - t0

    max_k = min(vsm.tfidf_matrix.shape) - 1
    lsi_k = min(DEFAULT_LSI_K.get(name, 1000), max_k)

    t0 = time.perf_counter()
    dense = DenseRetriever(docs)
    dense_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    hybrid = HybridRetriever(vsm, dense)
    hybrid_time = time.perf_counter() - t0

    build_times = {
        "VSM": vsm_time,
        "LSI": vsm_time,  # updated when lazy LSI is first accessed
        "Dense": dense_time,
        "Hybrid": vsm_time + dense_time + hybrid_time,
        "Hybrid + Reranker": vsm_time + dense_time + hybrid_time,
    }

    bundle = DatasetBundle(
        name=name,
        docs=docs,
        queries=queries,
        qrels=qrels,
        vsm=vsm,
        dense=dense,
        hybrid=hybrid,
        build_times_s=build_times,
        lsi_k=lsi_k,
    )
    DATASET_CACHE[name] = bundle
    return bundle

def retrieve_with_model(
    bundle,
    model_name,
    query,
    top_k=10,
    apply_rerank=False,
    rerank_top_n=30,
):
    top_k = max(1, int(top_k))
    candidate_count = max(top_k, int(rerank_top_n))

    retrievers = {
        "VSM": bundle.vsm,
        "LSI": bundle.lsi,
        "Dense": bundle.dense,
        "Hybrid": bundle.hybrid,
        "Hybrid + Reranker": bundle.hybrid,
    }

    if model_name not in retrievers:
        raise ValueError(f"Unknown model: {model_name}")

    use_reranker = (
        model_name == "Hybrid + Reranker" or apply_rerank
    )

    search_k = candidate_count if use_reranker else top_k

    results = retrievers[model_name].search(
        query,
        top_k=search_k,
    )

    if use_reranker:
        results = rerank(
            query,
            results,
            bundle.docs,
            top_n=candidate_count,
        )

    return results[:top_k]

def format_results(ranked, docs):
    return [
        {
            "rank": i,
            "doc_id": did,
            "score": float(score),
            "text": docs.get(did, ""),
        }
        for i, (did, score) in enumerate(ranked, start=1)
    ]

def _dense_cosine_lookup(bundle, query_emb, doc_ids):
    if not hasattr(bundle.dense, "_id_to_idx"):
        bundle.dense._id_to_idx = {
            did: i for i, did in enumerate(bundle.dense.doc_ids)
        }
    id_to_idx = bundle.dense._id_to_idx
    embs = bundle.dense.doc_embeddings
    return {
        did: float(embs[id_to_idx[did]] @ query_emb)
        for did in doc_ids
        if did in id_to_idx
    }


def retrieve_across_datasets(
    model_name,
    query,
    top_k=10,
    apply_rerank=False,
    rerank_top_n=30,
    datasets=None,
):
    """Search across multiple datasets and return [(dataset, doc_id, score, text), ...]."""
    top_k = max(1, int(top_k))
    target_datasets = list(datasets or DATASET_NAMES)
    use_reranker = model_name == "Hybrid + Reranker" or apply_rerank
    base_model = "Hybrid" if model_name == "Hybrid + Reranker" else model_name

    per_ds_k = max(top_k, min(int(rerank_top_n), 20)) if use_reranker else top_k
    bundles = {name: get_dataset_bundle(name) for name in target_datasets}

    # 1) Retrieve candidates from each dataset
    pooled = []  # (dataset, doc_id, raw_score)
    by_dataset = {}
    for name, bundle in bundles.items():
        hits = retrieve_with_model(
            bundle, base_model, query, top_k=per_ds_k, apply_rerank=False
        )
        by_dataset[name] = hits
        for did, score in hits:
            pooled.append((name, did, float(score)))

    if not pooled:
        return []

    # 2) Make scores comparable across datasets
    if use_reranker:
        # Cross-encoder logits are directly comparable across corpora
        keyed_docs = {
            f"{name}::{did}": bundles[name].docs.get(did, "")
            for name, did, _ in pooled
        }
        keyed_cands = [(f"{name}::{did}", s) for name, did, s in pooled]
        reranked = rerank(
            query, keyed_cands, keyed_docs, top_n=len(keyed_cands)
        )
        merged = []
        for uid, score in reranked[:top_k]:
            name, did = uid.split("::", 1)
            merged.append((name, did, float(score), bundles[name].docs.get(did, "")))
        return merged

    if base_model == "Dense":
        # Same bi-encoder -> cosine similarities are directly comparable
        pooled.sort(key=lambda x: x[2], reverse=True)
        return [
            (name, did, score, bundles[name].docs.get(did, ""))
            for name, did, score in pooled[:top_k]
        ]

    # VSM / LSI / Hybrid: blend per-dataset min-max score with shared dense cosine
    sample_bundle = next(iter(bundles.values()))
    q_emb = sample_bundle.dense.model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    q_emb = np.asarray(q_emb, dtype=np.float32)

    calibrated = []
    for name, hits in by_dataset.items():
        if not hits:
            continue
        raw_scores = [s for _, s in hits]
        s_min, s_max = min(raw_scores), max(raw_scores)
        span = s_max - s_min
        dense_map = _dense_cosine_lookup(
            bundles[name], q_emb, [did for did, _ in hits]
        )
        for did, raw in hits:
            local_norm = (raw - s_min) / span if span > 1e-12 else 0.5
            sem = max(0.0, dense_map.get(did, 0.0))
            combined = 0.5 * local_norm + 0.5 * sem
            calibrated.append((name, did, float(combined)))

    calibrated.sort(key=lambda x: x[2], reverse=True)
    return [
        (name, did, score, bundles[name].docs.get(did, ""))
        for name, did, score in calibrated[:top_k]
    ]


def format_multi_results(ranked):
    return [
        {
            "rank": i,
            "uid": f"{dataset}:{did}",
            "dataset": dataset,
            "doc_id": did,
            "score": float(score),
            "text": text
        }
        for i, (dataset, did, score, text) in enumerate(ranked, start=1)
    ]

def evaluate_dataset(name="cisi", force_recompute=False):
    bundle = get_dataset_bundle(name)

    if bundle.eval_df is not None and not force_recompute:
        return bundle.eval_df

    qids = list(bundle.qrels.keys())
    runners = {
        "VSM": lambda q: bundle.vsm.search(q),
        "LSI": lambda q: bundle.lsi.search(q),
        "Dense": lambda q: bundle.dense.search(q),
        "Hybrid": lambda q: bundle.hybrid.search(q),
        "Hybrid + Reranker": lambda q: rerank(
            q, bundle.hybrid.search(q, top_k=30), bundle.docs, top_n=30
        ),
    }

    rows = []
    for model, runner in runners.items():
        start = time.perf_counter()
        results_by_qid = {qid: runner(bundle.queries[qid]) for qid in qids}
        elapsed = time.perf_counter() - start

        rows.append({
            "Model": model,
            "MAP": round(mean_average_precision(results_by_qid, bundle.qrels), 4),
            "MRR": round(mean_reciprocal_rank(results_by_qid, bundle.qrels), 4),
            "nDCG@10": round(float(np.mean([
                ndcg_at_k(results_by_qid[qid], bundle.qrels[qid], 10)
                for qid in qids
            ])), 4),
            "P@10": round(float(np.mean([
                precision_at_k(results_by_qid[qid], bundle.qrels[qid], 10)
                for qid in qids
            ])), 4),
            "Index Build (s)": round(bundle.build_times_s[model], 2),
            "Avg Latency (ms)": round(elapsed / max(len(qids), 1) * 1000, 2),
        })

        if model == "LSI":
            bundle.lsi_map_cache[bundle.lsi.k] = rows[-1]["MAP"]

    bundle.eval_df = pd.DataFrame(rows)
    return bundle.eval_df

def get_pr_curves(bundle):
    runners = {
        "VSM": lambda q: bundle.vsm.search(q),
        "LSI": lambda q: bundle.lsi.search(q),
        "Dense": lambda q: bundle.dense.search(q),
        "Hybrid": lambda q: bundle.hybrid.search(q),
        "Hybrid + Reranker": lambda q: rerank(
            q, bundle.hybrid.search(q, top_k=30),
            bundle.docs, top_n=30
        ),
    }

    curves = {}

    for model, runner in runners.items():
        all_curves = []

        for qid, relevant_docs in bundle.qrels.items():
            ranked = runner(bundle.queries[qid])

            all_curves.append(
                interpolated_pr_curve(ranked, relevant_docs)
            )

        curves[model] = [
            {
                "recall": float(level / 10),
                "precision": float(np.mean([
                    curve[level]["precision"]
                    for curve in all_curves
                ]))
            }
            for level in range(11)
        ]

    return curves