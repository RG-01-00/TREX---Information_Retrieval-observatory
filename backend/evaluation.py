import math
import numpy as np

from typing import Dict, Sequence, Set, Tuple


def precision_at_k(ranked, relevant, k):
    if k <= 0:
        return 0.0
    return sum(1 for did, _ in ranked[:k] if did in relevant) / k


def average_precision(ranked, relevant):
    if not relevant:
        return 0.0

    hits = 0
    ap_sum = 0.0
    for rank, (did, _) in enumerate(ranked, start=1):
        if did in relevant:
            hits += 1
            ap_sum += hits / rank
    return ap_sum / len(relevant)


def mean_average_precision(results_by_qid, qrels):
    scores = [
        average_precision(results_by_qid[qid], rel)
        for qid, rel in qrels.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def reciprocal_rank(ranked, relevant):
    for rank, (did, _) in enumerate(ranked, start=1):
        if did in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(results_by_qid, qrels):
    scores = [
        reciprocal_rank(results_by_qid[qid], rel)
        for qid, rel in qrels.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def dcg_at_k(gains, k):
    return sum(
        float(rel) / math.log2(i + 1)
        for i, rel in enumerate(gains[:k], start=1)
    )


def ndcg_at_k(ranked, relevant, k=10):
    if not relevant or k <= 0:
        return 0.0

    gains = [1.0 if did in relevant else 0.0 for did, _ in ranked[:k]]
    dcg = dcg_at_k(gains, k)
    ideal = dcg_at_k([1.0] * min(len(relevant), k), k)
    return dcg / ideal if ideal else 0.0

def interpolated_pr_curve(ranked_results, relevant_docs, num_points=11):
    recall_levels = np.linspace(0, 1, num_points)

    if not relevant_docs:
        return [
            {"recall": float(r), "precision": 0.0}
            for r in recall_levels
        ]

    hits = 0
    precisions = []
    recalls = []

    for rank, (doc_id, score) in enumerate(ranked_results, start=1):
        if doc_id in relevant_docs:
            hits += 1

        precisions.append(hits / rank)
        recalls.append(hits / len(relevant_docs))

    curve = []

    for recall_level in recall_levels:
        eligible = [
            p for r, p in zip(recalls, precisions)
            if r >= recall_level
        ]

        precision = max(eligible, default=0.0)

        curve.append({
            "recall": float(recall_level),
            "precision": float(precision)
        })

    return curve


def interpolated_pr_curve(ranked_results, relevant_docs, num_points=11):
    """
    Calculate an interpolated precision-recall curve.

    ranked_results: list of (doc_id, score) tuples
    relevant_docs: set of relevant document IDs
    """
    recall_levels = np.linspace(0, 1, num_points)

    if not relevant_docs:
        return [
            {"recall": float(r), "precision": 0.0}
            for r in recall_levels
        ]

    hits = 0
    precisions = []
    recalls = []

    for rank, (doc_id, score) in enumerate(ranked_results, start=1):
        if doc_id in relevant_docs:
            hits += 1

        precisions.append(hits / rank)
        recalls.append(hits / len(relevant_docs))

    curve = []

    for recall_level in recall_levels:
        eligible = [
            p for p, r in zip(precisions, recalls)
            if r >= recall_level
        ]

        precision = max(eligible) if eligible else 0.0

        curve.append({
            "recall": float(recall_level),
            "precision": float(precision)
        })

    return curve