"""
Run from the project root:   python -m unittest discover -s tests -v
(pytest also works).  These tests need only numpy + scikit-learn: no models,
no network, no datasets.
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend import confidence as C
from backend.data_loader import subsample


def fake_docs(n, prefix="d"):
    return [SimpleNamespace(doc_id=f"{prefix}{i}", title=f"T{i}", text=f"text {i}") for i in range(n)]


class SubsampleTests(unittest.TestCase):
    def setUp(self):
        self.docs = fake_docs(1000)
        self.queries = {f"q{i}": f"query {i}" for i in range(50)}
        # each query has 2 relevant docs; one query points at a doc that is absent
        self.qrels = {f"q{i}": {f"d{i}", f"d{i + 100}"} for i in range(49)}
        self.qrels["q49"] = {"missing-doc"}

    def test_keeps_relevant_docs_and_caps_distractors(self):
        docs, queries, qrels = subsample(iter(self.docs), self.queries, self.qrels, 10, 100)
        self.assertEqual(len(queries), 10)
        needed = set().union(*qrels.values())
        self.assertTrue(needed <= set(docs))
        # relevant docs + at most 100 distractors
        self.assertLessEqual(len(docs), len(needed) + 100)
        self.assertEqual(len([d for d in docs if d not in needed]), 100)

    def test_deterministic(self):
        a = subsample(iter(self.docs), self.queries, self.qrels, 10, 100, seed=5)
        b = subsample(iter(self.docs), self.queries, self.qrels, 10, 100, seed=5)
        self.assertEqual(list(a[0]), list(b[0]))
        self.assertEqual(a[2], b[2])

    def test_queries_without_surviving_relevant_docs_are_dropped(self):
        _, queries, qrels = subsample(iter(self.docs), self.queries, self.qrels, None, None)
        self.assertNotIn("q49", qrels)
        self.assertNotIn("q49", queries)
        self.assertEqual(set(queries), set(qrels))

    def test_no_sampling_keeps_everything(self):
        docs, _, _ = subsample(iter(self.docs), self.queries, self.qrels, None, None)
        self.assertEqual(len(docs), 1000)

    def test_reservoir_is_roughly_uniform(self):
        # distractor ids 0..999 sampled 100 at a time over many seeds: each half
        # of the id space should be hit about equally often.
        low = 0
        total = 0
        for seed in range(40):
            docs, _, _ = subsample(iter(self.docs), {}, {}, None, 100, seed=seed)
            for d in docs:
                total += 1
                low += int(int(d[1:]) < 500)
        self.assertAlmostEqual(low / total, 0.5, delta=0.05)


def synthetic_runs(n_queries=400, pool=30, seed=0):
    """Reranker logits where most irrelevant docs sit far below the relevant one."""
    rng = np.random.default_rng(seed)
    runs, qrels = {}, {}
    for i in range(n_queries):
        qid = f"q{i}"
        has_rel = rng.random() < 0.8
        logits = rng.normal(-4.0, 2.0, size=pool)
        ids = [f"{qid}-d{j}" for j in range(pool)]
        if has_rel:
            logits[0] = rng.normal(1.0, 2.5)
            qrels[qid] = {ids[0]}
        else:
            qrels[qid] = {f"{qid}-not-in-pool"}
        order = np.argsort(-logits)
        runs[qid] = [(ids[j], float(logits[j])) for j in order]
    return runs, qrels


class CalibrationTests(unittest.TestCase):
    def test_ece_perfect_and_worst(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(C.expected_calibration_error([0, 0, 1, 1], y), 0.0)
        self.assertAlmostEqual(C.expected_calibration_error([1, 1, 0, 0], y), 1.0)

    def test_calibration_beats_raw_sigmoid_out_of_fold(self):
        runs, qrels = synthetic_runs()
        model = C.fit_from_reranked("synthetic", runs, qrels)
        self.assertTrue(model.calibrated)

        doc = model.metrics["doc"]
        self.assertLess(doc["calibrated_oof"]["ece"], doc["raw_sigmoid"]["ece"])
        self.assertLess(doc["calibrated_oof"]["brier"], doc["raw_sigmoid"]["brier"])

        query = model.metrics["query"]
        self.assertLessEqual(query["calibrated_oof"]["ece"], query["raw_sigmoid"]["ece"] + 0.02)
        self.assertGreater(query["calibrated_oof"]["auroc"], 0.7)

    def test_probabilities_are_monotone_in_logit(self):
        runs, qrels = synthetic_runs()
        model = C.fit_from_reranked("synthetic", runs, qrels)
        probs = [model.doc_prob(x) for x in (-8, -4, 0, 4, 8)]
        self.assertEqual(probs, sorted(probs))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_threshold_hits_target_precision(self):
        rng = np.random.default_rng(1)
        y = (rng.random(2000) < 0.5).astype(int)
        p = np.clip(0.5 + (y - 0.5) * 0.4 + rng.normal(0, 0.2, 2000), 0, 1)
        thr, met, coverage, precision = C.choose_threshold(p, y, target_precision=0.8)
        self.assertTrue(met)
        self.assertGreaterEqual(precision, 0.8 - 1e-9)
        self.assertGreater(coverage, 0.1)

    def test_threshold_reports_when_target_unreachable(self):
        p = np.linspace(0, 1, 100)
        y = np.zeros(100, dtype=int)
        thr, met, _, _ = C.choose_threshold(p, y, target_precision=0.9)
        self.assertFalse(met)

    def test_single_class_labels_fall_back_to_uncalibrated(self):
        runs = {"q1": [("a", 2.0), ("b", -1.0)], "q2": [("c", 1.0), ("d", -2.0)]}
        qrels = {"q1": {"a"}, "q2": {"c"}}  # top-1 always relevant, but docs vary
        model = C.fit_from_reranked("tiny", runs, qrels)
        self.assertIsNone(model.query)
        self.assertAlmostEqual(model.query_prob([2.0, -1.0]), float(C.sigmoid(2.0)))

    def test_save_and_load_roundtrip(self):
        runs, qrels = synthetic_runs()
        model = C.fit_from_reranked("beir/nq", runs, qrels)
        with tempfile.TemporaryDirectory() as tmp:
            C.save_confidence_model(model, Path(tmp))
            loaded = C.load_confidence_model("beir/nq", Path(tmp))
        self.assertAlmostEqual(loaded.doc_prob(1.5), model.doc_prob(1.5))
        logits = [3.0, 0.5, -2.0, -4.0, -5.0]
        self.assertAlmostEqual(loaded.query_prob(logits), model.query_prob(logits))
        self.assertAlmostEqual(loaded.abstain_threshold, model.abstain_threshold)

    def test_missing_file_gives_uncalibrated_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = C.load_confidence_model("nope", Path(tmp))
        self.assertFalse(model.calibrated)


class GroundingTests(unittest.TestCase):
    def test_sentence_grounded_if_any_cited_source_supports_it(self):
        meta = [(0, "A.", 1), (0, "A.", 2), (1, "B.", 1)]
        out = C.grounding_summary(meta, [0.1, 0.9, 0.2], n_uncited=0, threshold=0.5, mode="nli")
        self.assertEqual(out["grounding"], 0.5)  # sentence 0 ok, sentence 1 not
        self.assertEqual([c["supported"] for c in out["checks"]], [False, True, False])

    def test_no_checks_gives_zero(self):
        out = C.grounding_summary([], [], n_uncited=2, threshold=0.5, mode="nli")
        self.assertEqual(out["grounding"], 0.0)

    def test_as_probs(self):
        logits = np.array([[2.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
        p = C.as_probs(logits)
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
        already = np.array([[0.2, 0.5, 0.3]])
        self.assertTrue(np.allclose(C.as_probs(already), already))

    def test_answer_confidence_labels(self):
        self.assertEqual(C.answer_confidence(0.9, 1.0, 0, 0.3)["label"], "high")
        self.assertEqual(C.answer_confidence(0.9, 0.6, 0, 0.3)["label"], "medium")
        self.assertEqual(C.answer_confidence(0.9, 0.3, 0, 0.3)["label"], "low")
        self.assertEqual(C.answer_confidence(0.2, 1.0, 0, 0.1)["label"], "low")
        self.assertEqual(C.answer_confidence(0.9, 1.0, 1, 0.3)["label"], "medium")


if __name__ == "__main__":
    unittest.main()