"""
backend/benchmark.py -- run every retriever on every dataset and write reports.

    python -m backend.benchmark                          # all datasets
    python -m backend.benchmark --datasets cisi beir/nfcorpus/test
    python -m backend.benchmark --out reports/run1

Outputs (default folder backend/data/benchmarks/)
    results.csv / results.json   one row per (dataset, model)
    report.md                    readable tables + calibration report

It also FITS the confidence calibrators (backend/confidence.py) from the
Hybrid + Reranker run on each dataset, so the RAG endpoint's confidence scores
and abstention threshold come from real relevance judgments.

Notes on reading the numbers
  * Rankings are evaluated to depth 100 (Hybrid + Reranker only ranks its
    RERANK_POOL candidates, as in production). nDCG@10, MRR and P@10 are not
    affected by this; MAP is, so compare MAP across models with care.
  * "dnDCG vs VSM" is a PAIRED bootstrap on per-query nDCG@10 (95% CI). If the
    interval excludes 0 the difference is unlikely to be query-sampling noise.
  * FiQA and NQ use sampled corpora (see data_loader.py): fine for comparing
    methods, not comparable to published full-corpus scores.
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from backend import evaluation as ev
from backend.confidence import RERANK_POOL, fit_from_reranked, save_confidence_model
from backend.data_loader import DATASET_NAMES, DATASET_SPECS
from backend.engine import get_dataset_bundle
from backend.retrievers import rerank

DEPTH = 100
BOOTSTRAP = 2000


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return len({d for d, _ in ranked[:k]} & relevant) / len(relevant)


def bootstrap_ci(values, n=BOOTSTRAP, seed=0):
    v = np.asarray(values, float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_delta(a, b, n=BOOTSTRAP, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def make_runners(bundle):
    return {
        "VSM": lambda q: bundle.vsm.search(q, top_k=DEPTH),
        "LSI": lambda q: bundle.lsi.search(q, top_k=DEPTH),
        "Dense": lambda q: bundle.dense.search(q, top_k=DEPTH),
        "Hybrid": lambda q: bundle.hybrid.search(q, top_k=DEPTH),
        "Hybrid + Reranker": lambda q: rerank(
            q, bundle.hybrid.search(q, top_k=RERANK_POOL), bundle.docs, top_n=RERANK_POOL
        ),
    }


def run_dataset(name):
    bundle = get_dataset_bundle(name)
    qids = list(bundle.qrels)
    rows, ndcg_by_model, reranked_runs = [], {}, None

    for model, runner in make_runners(bundle).items():
        t0 = time.perf_counter()
        runs = {qid: runner(bundle.queries[qid]) for qid in qids}
        elapsed = time.perf_counter() - t0

        rel = bundle.qrels
        ndcg = np.array([ev.ndcg_at_k(runs[q], rel[q], 10) for q in qids])
        lo, hi = bootstrap_ci(ndcg)
        ndcg_by_model[model] = ndcg

        rows.append({
            "Dataset": name,
            "Model": model,
            "Queries": len(qids),
            "Docs": len(bundle.docs),
            "MAP": round(ev.mean_average_precision(runs, rel), 4),
            "MRR": round(ev.mean_reciprocal_rank(runs, rel), 4),
            "nDCG@10": round(float(ndcg.mean()), 4),
            "nDCG@10 95% CI": f"[{lo:.3f}, {hi:.3f}]",
            "P@10": round(float(np.mean([ev.precision_at_k(runs[q], rel[q], 10) for q in qids])), 4),
            "R@30": round(float(np.mean([recall_at_k(runs[q], rel[q], 30) for q in qids])), 4),
            "R@100": round(float(np.mean([recall_at_k(runs[q], rel[q], 100) for q in qids])), 4),
            "Latency (ms/query)": round(elapsed / max(len(qids), 1) * 1000, 1),
            "Index build (s)": round(bundle.build_times_s[model], 1),
        })
        if model == "Hybrid + Reranker":
            reranked_runs = runs

    # paired comparison against the classical VSM baseline
    base = ndcg_by_model["VSM"]
    for row in rows:
        d, lo, hi = paired_delta(ndcg_by_model[row["Model"]], base)
        row["dnDCG vs VSM"] = "baseline" if row["Model"] == "VSM" else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    # fit + save the confidence calibrators from the production reranker output
    cm = fit_from_reranked(name, reranked_runs, bundle.qrels)
    save_confidence_model(cm)
    return rows, cm.metrics


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def calibration_table(report: dict) -> pd.DataFrame:
    rows = []
    for dataset, m in report.items():
        for level in ("doc", "query"):
            if level not in m:
                continue
            for kind, label in (("raw_sigmoid", "raw sigmoid"), ("calibrated_oof", "calibrated (out-of-fold)")):
                if kind in m[level]:
                    s = m[level][kind]
                    rows.append({
                        "Dataset": dataset, "Level": level, "Scores": label,
                        "ECE": s["ece"], "Brier": s["brier"], "AUROC": s["auroc"], "Base rate": s["base_rate"],
                    })
    return pd.DataFrame(rows)


def write_reports(out: Path, all_rows, calib, failures):
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(out / "results.csv", index=False)
    (out / "results.json").write_text(
        json.dumps({"results": all_rows, "calibration": calib, "failures": failures}, indent=2),
        encoding="utf-8",
    )

    lines = ["# Nimbus IR benchmark", ""]
    lines.append(f"Depth {DEPTH}; reranker pool {RERANK_POOL}; bootstrap {BOOTSTRAP} resamples.")
    lines.append("")
    for name, group in df.groupby("Dataset", sort=False):
        spec = DATASET_SPECS.get(name, {})
        sampled = spec.get("n_queries") is not None or spec.get("n_distractors") is not None
        lines.append(f"## {spec.get('label', name)} (`{name}`){' - sampled corpus' if sampled else ''}")
        lines.append("")
        lines.append(md_table(group.drop(columns=["Dataset"])))
        best = group.loc[group["nDCG@10"].idxmax(), "Model"]
        lines += ["", f"Best nDCG@10: **{best}**.", ""]

    cal = calibration_table(calib)
    if len(cal):
        lines += ["## Confidence calibration", "",
                  "Lower ECE/Brier is better. AUROC should stay about the same: calibration fixes "
                  "how trustworthy the probabilities are, not how well they rank.", "",
                  md_table(cal), "", "### Abstention thresholds", ""]
        for dataset, m in calib.items():
            a = m.get("abstention")
            if a:
                lines.append(
                    f"- `{dataset}`: threshold {a['threshold']} -> answers {a['coverage']:.0%} of queries "
                    f"at {a['precision']:.0%} top-1 precision (target {a['target_precision']:.0%}, "
                    f"met: {a['met_target']}, out-of-fold: {a['out_of_fold']})"
                )
        lines.append("")

    if failures:
        lines += ["## Failed datasets", ""] + [f"- `{k}`: {v}" for k, v in failures.items()] + [""]

    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=DATASET_NAMES)
    ap.add_argument("--out", default="backend/data/benchmarks")
    args = ap.parse_args()

    all_rows, calib, failures = [], {}, {}
    for name in args.datasets:
        print(f"\n=== {name} ===", flush=True)
        t0 = time.perf_counter()
        try:
            rows, metrics = run_dataset(name)
        except Exception as e:  # keep going; one broken dataset shouldn't lose the rest
            traceback.print_exc()
            failures[name] = f"{type(e).__name__}: {e}"
            continue
        all_rows += rows
        calib[name] = metrics
        print(pd.DataFrame(rows)[["Model", "MAP", "MRR", "nDCG@10", "P@10", "R@30", "Latency (ms/query)"]]
              .to_string(index=False))
        print(f"({time.perf_counter() - t0:.0f}s)", flush=True)

    write_reports(Path(args.out), all_rows, calib, failures)
    print(f"\nReports written to {args.out}/ (report.md, results.csv, results.json)")
    return 1 if failures and not all_rows else 0


if __name__ == "__main__":
    raise SystemExit(main())