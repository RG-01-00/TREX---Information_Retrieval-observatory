"""Nimbus retrieval models with persistent dense-vector / FAISS caching."""

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.preprocessing import preprocess

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

try:
    import faiss
except Exception:
    faiss = None

DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_BI_ENCODER = None
_CROSS_ENCODER = None


def get_device():
    """Return the device selected by PyTorch for sentence-transformers."""
    return DEVICE


def get_bi_encoder():
    global _BI_ENCODER
    if _BI_ENCODER is None:
        print(f"Loading embedding model on {DEVICE}...")
        _BI_ENCODER = SentenceTransformer(DENSE_MODEL_NAME, device=DEVICE)
    return _BI_ENCODER


def get_cross_encoder():
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        print(f"Loading reranker on {DEVICE}...")
        _CROSS_ENCODER = CrossEncoder(CROSS_ENCODER_NAME, device=DEVICE)
    return _CROSS_ENCODER

#unique hashes for the docs
def _cache_fingerprint(docs):
    """Hash model version + ordered document IDs and text to prevent stale reuse."""
    digest = hashlib.sha256()
    digest.update(DENSE_MODEL_NAME.encode("utf-8"))
    for doc_id, text in docs.items():
        digest.update(str(doc_id).encode("utf-8"))
        digest.update(b"\\0")
        digest.update(str(text).encode("utf-8"))
        digest.update(b"\\0")
    return digest.hexdigest()


def _atomic_json(path: Path, payload):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def _atomic_numpy(path: Path, array):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)

CACHE_DIR = Path(__file__).resolve().parent / "data" / "cache" / "ir_indexes"


def _atomic_pickle(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


class VSMRetriever:
    def __init__(self, docs: Dict[str, str]):
        self.doc_ids = list(docs.keys())
        self.n_docs = len(self.doc_ids)
        self.fingerprint = _cache_fingerprint(docs)
        cache_path = CACHE_DIR / f"vsm_{self.fingerprint[:20]}.pkl"

        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    state = pickle.load(f)
                if state.get("fingerprint") == self.fingerprint and state.get("doc_ids") == self.doc_ids:
                    self.vectorizer = state["vectorizer"]
                    self.idf = state["idf"]
                    self.tfidf_matrix = state["tfidf_matrix"]
                    self.doc_norms = state["doc_norms"]
                    print(f"VSM cache loaded: {self.n_docs} documents")
                    return
            except Exception as exc:
                print(f"Ignoring invalid VSM cache ({exc})")

        texts = [docs[did] for did in self.doc_ids]
        self.vectorizer = TfidfVectorizer(
            analyzer=preprocess,
            use_idf=False,
            norm=None,
            sublinear_tf=False,
            dtype=np.float64,
        )

        tf_matrix = self.vectorizer.fit_transform(texts)
        df = np.asarray((tf_matrix > 0).sum(axis=0)).ravel().astype(np.float64)
        self.idf = np.log(self.n_docs / np.maximum(df, 1.0))
      
        self.tfidf_matrix = tf_matrix.multiply(self.idf).tocsr()
       
        self.doc_norms = np.sqrt(
            np.asarray(
                self.tfidf_matrix.multiply(self.tfidf_matrix).sum(axis=1)
            ).ravel()
        )
        _atomic_pickle(cache_path, {
            "fingerprint": self.fingerprint,
            "doc_ids": self.doc_ids,
            "vectorizer": self.vectorizer,
            "idf": self.idf,
            "tfidf_matrix": self.tfidf_matrix,
            "doc_norms": self.doc_norms,
        })

    def encode_query(self, query):
        
        q_tf = self.vectorizer.transform([query])
        return q_tf.multiply(self.idf).tocsr()

    def search(self, query, top_k=None):
        q_vec = self.encode_query(query)
        q_norm = float(np.sqrt(q_vec.multiply(q_vec).sum()))

        if q_norm == 0:
            scores = np.zeros(self.n_docs)
        else:
            dots = self.tfidf_matrix.dot(q_vec.T).toarray().ravel()
            denom = self.doc_norms * q_norm
            scores = np.divide(
                dots, denom, out=np.zeros_like(dots), where=denom > 0
            )

        if top_k is not None and 0 < top_k < self.n_docs:
            selected = np.argpartition(scores, -top_k)[-top_k:]
            order = selected[np.argsort(scores[selected])[::-1]]
        else:
            order = np.argsort(scores)[::-1]
            if top_k is not None:
                order = order[:max(0, top_k)]

        return [(self.doc_ids[i], float(scores[i])) for i in order]


class LSIRetriever:
    def __init__(self, vsm, k=1000):
        self.vsm = vsm
        self.doc_ids = vsm.doc_ids
        max_valid_k = min(vsm.tfidf_matrix.shape) - 1
        if max_valid_k < 1:
            raise ValueError("Term-document matrix too small for SVD.")

        self.k = max(1, min(int(k), max_valid_k))
        cache_path = CACHE_DIR / f"lsi_{vsm.fingerprint[:20]}_k{self.k}.pkl"

        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    state = pickle.load(f)
                if state.get("fingerprint") == vsm.fingerprint and state.get("k") == self.k:
                    self.S = state["S"]
                    self.U = state["U"]
                    self.Vt = state["Vt"]
                    self.V = state["V"]
                    self.doc_norms = state["doc_norms"]
                    print(f"LSI cache loaded: k={self.k}")
                    return
            except Exception as exc:
                print(f"Ignoring invalid LSI cache ({exc})")

        A = vsm.tfidf_matrix.T.tocsc().astype(np.float64)
        u_raw, s_raw, vt_raw = svds(A, k=self.k)
        order = np.argsort(s_raw)[::-1]
        self.S = s_raw[order]
        self.U = u_raw[:, order]
        self.Vt = vt_raw[order, :]
        self.V = self.Vt.T * self.S
        self.doc_norms = np.linalg.norm(self.V, axis=1)

        _atomic_pickle(cache_path, {
            "fingerprint": vsm.fingerprint,
            "k": self.k,
            "S": self.S,
            "U": self.U,
            "Vt": self.Vt,
            "V": self.V,
            "doc_norms": self.doc_norms,
        })

    def search(self, query, top_k=None):
        q_sparse = self.vsm.encode_query(query)
        q_proj = q_sparse.dot(self.U).ravel()
        q_norm = float(np.linalg.norm(q_proj))

        if q_norm == 0:
            scores = np.zeros(len(self.doc_ids))
        else:
            dots = self.V @ q_proj
            denom = self.doc_norms * q_norm
            scores = np.divide(
                dots, denom, out=np.zeros_like(dots), where=denom > 0
            )

        if top_k is not None and 0 < top_k < len(scores):
            selected = np.argpartition(scores, -top_k)[-top_k:]
            order = selected[np.argsort(scores[selected])[::-1]]
        else:
            order = np.argsort(scores)[::-1]
            if top_k is not None:
                order = order[:max(0, top_k)]

        return [(self.doc_ids[i], float(scores[i])) for i in order]

class DenseRetriever:
    """Dense retrieval with persistent embeddings and an optional FAISS HNSW index.

    top_k=None deliberately uses exact NumPy ranking (useful for full evaluation
    runs). A finite top_k uses FAISS ANN when installed, otherwise exact NumPy.
    """

    def __init__(self, docs, batch_size=None):
        self.doc_ids = list(docs.keys())
        self.n_docs = len(self.doc_ids)
        self.model = get_bi_encoder()
        self.fingerprint = _cache_fingerprint(docs)
        self.cache_dir = Path(__file__).resolve().parent / "data" / "cache" / "ir_indexes"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        stem = f"dense_{self.fingerprint[:20]}"
        self.embedding_path = self.cache_dir / f"{stem}.npy"
        self.metadata_path = self.cache_dir / f"{stem}.json"
        self.faiss_path = self.cache_dir / f"{stem}.faiss"

        self.doc_embeddings = None
        self.index = None
        self.cache_hit = False

        if self._load_cache():
            self.cache_hit = True
            print(f"Dense cache loaded: {len(self.doc_ids)} documents")
        else:
            print(f"Encoding {len(self.doc_ids)} documents on {DEVICE}...")
            texts = [docs[did] for did in self.doc_ids]
            batch_size = batch_size or int(os.getenv("NIMBUS_EMBEDDING_BATCH_SIZE", "32"))
            self.doc_embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
            self.doc_embeddings = np.ascontiguousarray(
                self.doc_embeddings, dtype=np.float32
            )
            _atomic_numpy(self.embedding_path, self.doc_embeddings)
            _atomic_json(self.metadata_path, {
                "fingerprint": self.fingerprint,
                "model": DENSE_MODEL_NAME,
                "doc_ids": self.doc_ids,
                "shape": list(self.doc_embeddings.shape),
            })

        self._load_or_build_faiss()

    def _load_cache(self):
        if not self.embedding_path.exists() or not self.metadata_path.exists():
            return False
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if metadata.get("fingerprint") != self.fingerprint:
                return False
            if metadata.get("model") != DENSE_MODEL_NAME:
                return False
            if metadata.get("doc_ids") != self.doc_ids:
                return False

            embeddings = np.load(self.embedding_path, mmap_mode=None)
            if embeddings.ndim != 2 or embeddings.shape[0] != self.n_docs:
                return False
            if list(embeddings.shape) != metadata.get("shape"):
                return False
            self.doc_embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
            return True
        except Exception as exc:
            print(f"Ignoring invalid dense cache ({exc})")
            return False

    def _load_or_build_faiss(self):
        if faiss is None:
            print("FAISS not installed; Dense retrieval will use exact NumPy search.")
            return

        if self.faiss_path.exists():
            try:
                index = faiss.read_index(str(self.faiss_path))
                if index.ntotal == self.n_docs:
                    index.hnsw.efSearch = int(os.getenv("NIMBUS_HNSW_EF_SEARCH", "96"))
                    self.index = index
                    print("FAISS HNSW index loaded.")
                    return
            except Exception as exc:
                print(f"Rebuilding invalid FAISS index ({exc})")

        print("Building FAISS HNSW index...")
        dimension = self.doc_embeddings.shape[1]
        m = int(os.getenv("NIMBUS_HNSW_M", "32"))
        index = faiss.IndexHNSWFlat(dimension, m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = int(os.getenv("NIMBUS_HNSW_EF_CONSTRUCTION", "200"))
        index.hnsw.efSearch = int(os.getenv("NIMBUS_HNSW_EF_SEARCH", "96"))
        index.add(self.doc_embeddings)

        tmp = self.faiss_path.with_name(self.faiss_path.name + ".tmp")
        faiss.write_index(index, str(tmp))
        tmp.replace(self.faiss_path)
        self.index = index

    @staticmethod
    def _exact_top(scores, top_k):
        if top_k is None or top_k >= len(scores):
            order = np.argsort(scores)[::-1]
        elif top_k <= 0:
            return []
        else:
            selected = np.argpartition(scores, -top_k)[-top_k:]
            order = selected[np.argsort(scores[selected])[::-1]]
        return order

    def search(self, query, top_k=None):
        q_emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        q_emb = np.asarray(q_emb, dtype=np.float32)

        if top_k is not None and top_k <= 0:
            return []

        if self.index is not None and top_k is not None:
            k = min(int(top_k), self.n_docs)
            scores, indices = self.index.search(q_emb.reshape(1, -1), k)
            return [
                (self.doc_ids[int(i)], float(score))
                for i, score in zip(indices[0], scores[0])
                if 0 <= int(i) < self.n_docs
            ]

        scores = self.doc_embeddings @ q_emb
        order = self._exact_top(scores, top_k)
        return [(self.doc_ids[int(i)], float(scores[int(i)])) for i in order]


class HybridRetriever:
    def __init__(self, vsm, dense, rrf_k=60):
        self.vsm = vsm
        self.dense = dense
        self.rrf_k = rrf_k

    def search(self, query, top_k=None):
        # For a requested top-k, each retriever contributes only top-k candidates.
        # For top_k=None, preserve full rankings for complete evaluation.
        vsm_ranking = self.vsm.search(query, top_k=top_k)
        dense_ranking = self.dense.search(query, top_k=top_k)

        scores = {}
        for rank, (doc_id, _) in enumerate(vsm_ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (doc_id, _) in enumerate(dense_ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return ranked[:top_k] if top_k is not None else ranked


def rerank(query, candidates, docs, top_n=30):
    candidates = list(candidates[:top_n])
    if not candidates:
        return []

    pairs = [(query, docs[doc_id]) for doc_id, _ in candidates]
    scores = get_cross_encoder().predict(
        pairs, batch_size=32, show_progress_bar=False
    )
    ranked = [
        (doc_id, float(score))
        for (doc_id, _), score in zip(candidates, scores)
    ]
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked
