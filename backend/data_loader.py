"""
backend/data_loader.py -- datasets for Nimbus

Datasets
  cisi                 local CISI files (unchanged)
  beir/scifact/test    full corpus
  beir/nfcorpus/test   full corpus (small, biomedical, graded relevance)
  beir/fiqa/test       SAMPLED corpus (financial opinion QA)
  beir/nq              SAMPLED corpus (Natural Questions, Wikipedia passages)

Why sampling?
  The full NQ corpus has ~2.7M passages: dense-encoding it, or running an SVD
  for LSI, is not feasible on a laptop. For the large datasets we therefore keep
    * every relevant passage of the sampled queries, plus
    * a uniform random sample of the remaining passages (distractors).
  The sample is deterministic (fixed seed), cached on disk, and its size is set
  in DATASET_SPECS. Scores on a sampled corpus are NOT comparable to published
  full-corpus numbers (the task is easier with fewer distractors); they are only
  meaningful for comparing methods against each other.

Adding another BEIR dataset = one entry in DATASET_SPECS.
"""
import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

DATA_DIR = "backend/data"
CACHE_DIR = Path(DATA_DIR) / "cache"
SAMPLE_SEED = 13

DATASET_SPECS: Dict[str, dict] = {
    "cisi": {
        "label": "CISI",
        "description": "Library science abstracts",
        "kind": "cisi",
    },
    "beir/scifact/test": {
        "label": "SciFact",
        "description": "Scientific claims and paper abstracts",
        "kind": "beir",
        "ir_id": "beir/scifact/test",
        "n_queries": None,
        "n_distractors": None,
    },
    "beir/nfcorpus/test": {
        "label": "NFCorpus",
        "description": "Nutrition and medical articles",
        "kind": "beir",
        "ir_id": "beir/nfcorpus/test",
        "n_queries": None,
        "n_distractors": None,
    },

    "beir/nq": {
        "label": "Natural Questions",
        "description": "Real Google questions over Wikipedia (300 questions, 20k-passage sample)",
        "kind": "beir",
        "ir_id": "beir/nq",
        "n_queries": 300,
        "n_distractors": 20000,
    },
}

DATASET_NAMES = list(DATASET_SPECS)


def dataset_catalog() -> List[dict]:
    """[{id, label, description}] -- handy for the frontend DATASETS list."""
    return [
        {"id": k, "label": v["label"], "description": v["description"]}
        for k, v in DATASET_SPECS.items()
    ]


# --------------------------------------------------------------------------
# CISI (unchanged)
# --------------------------------------------------------------------------
def load_cisi(data_dir=DATA_DIR):
    docs, queries, qrels = {}, {}, {}

    with open(f"{data_dir}/CISI.ALL", encoding="latin-1") as f:
        content = f.read()

    for block in re.split(r"(?m)^\.I\s+", content)[1:]:
        doc_id = block.split("\n", 1)[0].strip()
        text = re.sub(r"(?m)^\.[A-Z]\s*", " ", block.split("\n", 1)[1])
        docs[doc_id] = " ".join(text.split())

    with open(f"{data_dir}/CISI.QRY", encoding="latin-1") as f:
        content = f.read()

    for block in re.split(r"(?m)^\.I\s+", content)[1:]:
        qid = block.split("\n", 1)[0].strip()
        text = re.sub(r"(?m)^\.[A-Z]\s*", " ", block.split("\n", 1)[1])
        queries[qid] = " ".join(text.split())

    with open(f"{data_dir}/CISI.REL", encoding="latin-1") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                qid, did = parts[:2]
                qrels.setdefault(qid, set()).add(did)

    qrels = {qid: rel for qid, rel in qrels.items() if qid in queries}
    return docs, queries, qrels


# --------------------------------------------------------------------------
# BEIR datasets via ir_datasets (with optional deterministic subsampling)
# --------------------------------------------------------------------------
def _text(obj) -> str:
    title = getattr(obj, "title", "") or ""
    text = getattr(obj, "text", "") or ""
    return f"{title} {text}".strip()


def subsample(
    docs_iter: Iterable,
    queries: Dict[str, str],
    qrels: Dict[str, Set[str]],
    n_queries: Optional[int],
    n_distractors: Optional[int],
    seed: int = SAMPLE_SEED,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Set[str]]]:
    """
    Single streaming pass over the corpus (reservoir sampling), so the full corpus
    never has to fit in memory. Keeps all relevant docs of the chosen queries plus
    `n_distractors` uniformly sampled other docs (None = keep everything).
    """
    rng = random.Random(seed)

    qids = sorted(q for q, rel in qrels.items() if rel and q in queries)
    if n_queries is not None and len(qids) > n_queries:
        qids = sorted(rng.sample(qids, n_queries))

    needed: Set[str] = set()
    for q in qids:
        needed |= set(qrels[q])

    kept: Dict[str, str] = {}
    reservoir: List[Tuple[str, str]] = []
    seen = 0  # distractor docs seen so far

    for doc in docs_iter:
        did = str(doc.doc_id)
        if did in needed:
            kept[did] = _text(doc)
            continue

        if n_distractors is None or seen < n_distractors:
            reservoir.append((did, _text(doc)))
        else:
            j = rng.randint(0, seen)
            if j < n_distractors:
                reservoir[j] = (did, _text(doc))
        seen += 1

    all_docs = dict(reservoir)
    all_docs.update(kept)

    # Shuffle document order so relevant docs are not systematically first/last,
    # which would bias tie-breaking for queries with all-zero scores.
    order = list(all_docs)
    rng.shuffle(order)
    docs = {d: all_docs[d] for d in order}

    out_qrels = {}
    for q in qids:
        rel = {d for d in qrels[q] if d in docs}
        if rel:
            out_qrels[q] = rel
    out_queries = {q: queries[q] for q in out_qrels}
    return docs, out_queries, out_qrels


def _cache_path(name, n_queries, n_distractors, seed) -> Path:
    safe = name.replace("/", "__")
    return CACHE_DIR / f"{safe}__q{n_queries}_d{n_distractors}_s{seed}.json"


def load_beir(
    name: str,
    ir_id: str,
    n_queries: Optional[int] = None,
    n_distractors: Optional[int] = None,
    seed: int = SAMPLE_SEED,
):
    sampled = n_queries is not None or n_distractors is not None
    cache = _cache_path(name, n_queries, n_distractors, seed)

    if sampled and cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
        qrels = {q: set(rel) for q, rel in raw["qrels"].items()}
        return raw["docs"], raw["queries"], qrels

    import ir_datasets  # imported lazily so tests / CISI-only use don't need it

    ds = ir_datasets.load(ir_id)
    queries = {str(q.query_id): _text(q) for q in ds.queries_iter()}

    qrels: Dict[str, Set[str]] = {}
    for qr in ds.qrels_iter():
        if qr.relevance > 0 and str(qr.query_id) in queries:
            qrels.setdefault(str(qr.query_id), set()).add(str(qr.doc_id))

    docs, queries, qrels = subsample(
        ds.docs_iter(), queries, qrels, n_queries, n_distractors, seed
    )

    if sampled:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps(
                {
                    "docs": docs,
                    "queries": queries,
                    "qrels": {q: sorted(rel) for q, rel in qrels.items()},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return docs, queries, qrels


def load_scifact():
    return load_beir("beir/scifact/test", "beir/scifact/test")


def load_dataset(name="cisi"):
    spec = DATASET_SPECS.get(name)
    if spec is None:
        raise ValueError(f"Unsupported dataset: {name}")
    if spec["kind"] == "cisi":
        return load_cisi()
    return load_beir(
        name,
        spec["ir_id"],
        n_queries=spec.get("n_queries"),
        n_distractors=spec.get("n_distractors"),
    )