"""Compare the cloud reruns (PyTorch, bf16) with the Mac's runs (MLX) of the same two 0.6B recipes, on the test splits.

Two views. Matched pairs: a cloud run against the Mac run with the same starting weights and question order. All runs:
the cloud's average minus the Mac's within each recipe, then averaged over the two recipes. Both use a paired sign-flip
test over questions with a bootstrap 95% interval, which leaves out the variation between runs. The run-level p value
includes it: it shuffles which runs count as cloud, within recipe, over every possible split. Runs that share a seed are
treated as independent there. Collapsed runs have no test scores and are not in either view.
For scale, it also compares the Mac's two runs of seed 0, which differ only in precision.

    uv run --no-sync python scripts/cloud_compare.py     # prints a summary, writes docs/cloud_compare.json
"""
import gzip
import itertools
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ["decision-v7/test", "transfer-v4/test", "transfer-v9/test"]
RUNS = {
    "label": {"mac": ["20261023-085627-tino-adapter", "20261024-110527-tino-adapter-s1", "20261030-031703-tino-adapter-s2",
                      "20261102-210717-tino-adapter-bf16"],
              "cloud": ["20261223-145614-tino-adapter-cloud", "20261224-015211-tino-adapter-cloud-ck-s1",
                        "20261224-075023-tino-adapter-cloud-macstart-s1"]},
    "teacher": {"mac": ["20261023-153602-tino-distil", "20261025-014322-tino-distil-s1", "20261029-232613-tino-distil-s2"],
                "cloud": ["20261223-204236-tino-distil-cloud", "20261224-133904-tino-distil-cloud-macstart-s1",
                          "20261225-003547-tino-distil-cloud-macstart-s2"]},
}
PAIRS = {"label, seed 1": ("20261224-075023-tino-adapter-cloud-macstart-s1", "20261024-110527-tino-adapter-s1"),
         "teacher, seed 1": ("20261224-133904-tino-distil-cloud-macstart-s1", "20261025-014322-tino-distil-s1"),
         "teacher, seed 2": ("20261225-003547-tino-distil-cloud-macstart-s2", "20261029-232613-tino-distil-s2")}
NOISE = ("20261102-210717-tino-adapter-bf16", "20261023-085627-tino-adapter")  # one seed twice on the Mac: bf16 minus fp32
rng = np.random.default_rng(0)


def correct(run, split):
    path = os.path.join(ROOT, "runs", run, "predictions", split.replace("/", "--") + ".jsonl.gz")
    rows = map(json.loads, gzip.open(path, "rt"))
    return {(r["rec_idx"], r["qid"]): float(int(np.argmax(r["logits"])) == r["label"]) for r in rows}


def test(d):
    """Points, 95% bootstrap interval and sign-flip p value for per-question differences."""
    flips = np.abs((rng.choice([-1, 1], (10000, len(d))) * d).sum(1))
    boot = 100 * np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
    return {"points": round(float(100 * d.mean()), 1), "interval": [round(float(np.percentile(boot, q)), 1) for q in (2.5, 97.5)],
            "p": round(float((flips >= abs(d.sum()) - 1e-9).mean()), 3)}


def run_level_p(groups):
    """Exact permutation over runs: groups is one (cloud accuracies, mac accuracies) pair per recipe."""
    splits = []
    for cloud, mac in groups:
        pool, n = np.r_[cloud, mac], len(cloud)
        splits.append([pool[list(c)].mean() - np.delete(pool, list(c)).mean() for c in itertools.combinations(range(len(pool)), n)])
    seen = np.mean([c.mean() - m.mean() for c, m in groups])
    return round(float(np.mean([abs(np.mean(s)) >= abs(seen) - 1e-12 for s in itertools.product(*splits)])), 3)


def main():
    out = {"matched_pairs": {}, "all_runs": {}, "teacher_minus_label": {}, "calibration": {}, "mac_seed_0_twice": {}}
    for split in SPLITS:
        scores = {r: correct(r, split) for g in RUNS.values() for rs in g.values() for r in rs}
        ids = sorted(next(iter(scores.values())))
        assert all(set(s) == set(ids) for s in scores.values())
        X = {r: np.array([s[i] for i in ids]) for r, s in scores.items()}
        diffs = {k: X[c] - X[m] for k, (c, m) in PAIRS.items()}
        out["matched_pairs"][split] = {k: test(d) for k, d in diffs.items()} | {"average": test(np.mean(list(diffs.values()), 0))}
        mean = {(k, w): np.mean([X[r] for r in RUNS[k][w]], 0) for k in RUNS for w in ("cloud", "mac")}
        gap = {k: mean[k, "cloud"] - mean[k, "mac"] for k in RUNS}
        acc = [tuple(np.array([X[r].mean() for r in RUNS[k][w]]) for w in ("cloud", "mac")) for k in RUNS]
        out["all_runs"][split] = {k: test(d) for k, d in gap.items()} | {
            "average": test(np.mean(list(gap.values()), 0)) | {"run_level_p": run_level_p(acc)}}
        out["teacher_minus_label"][split] = {w: test(mean["teacher", w] - mean["label", w]) for w in ("mac", "cloud")}
    for split in SPLITS:
        a, b = (correct(r, split) for r in NOISE)
        out["mac_seed_0_twice"][split] = {"bf16 minus fp32": test(np.array([a[i] - b[i] for i in sorted(a)]))}
    for k, g in RUNS.items():
        for w, rs in g.items():
            F = [json.load(open(os.path.join(ROOT, "runs", r, "final.json"))) for r in rs]
            out["calibration"][f"{k}, {w}"] = {"temperature": [round(f["temperature"], 2) for f in F]} | {
                "raw ece " + s: [round(f["evals"][s]["raw"]["ece"], 3) for f in F] for s in SPLITS}
    json.dump(out, open(os.path.join(ROOT, "docs", "cloud_compare.json"), "w"), indent=1)
    for part, rows in out.items():
        print(f"\n{part}")
        for k, v in rows.items():
            for name, r in v.items():
                print(f"  {k:18s} {name:26s} {r}")


if __name__ == "__main__":
    main()
