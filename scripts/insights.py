"""Exploratory analyses over the saved per-question predictions: what the finished runs say beyond the planned tests.

Needs no weights and no MLX, so it runs anywhere. Inputs: runs/*/predictions, runs/*/final.json, the two suite
evaluations, and the teacher labels on the Hub (pinned revision). Output: docs/insights/insights.json and a printout.

Everything here was chosen after the runs finished, so it is exploratory: intervals are bootstrap 95%, p values are
paired sign-flip tests on per-question differences with seeds averaged, and none is corrected for multiple tests. Any
setting that had to be chosen (blend weight, confidence gate) was chosen on the development splits only.

    uv run --no-project --with numpy --with huggingface_hub python scripts/insights.py
"""
import glob
import gzip
import json
import os
import re

import numpy as np
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS, LABELS_REV = "BrandeisPatrick/tino-teacher-labels", "e3b9803b3b3b674ecaac505fe175cdecfa410024"
SUITES_REPO, SUITES_REV = "jaredpalmer/kev-suites", "cc4bac803e73112689ec327ffa481c519cbc7a05"
TEACHER, TEACHER_T = "qwen3-4b-instruct-2507", 9.0
D7, T4, T9 = "decision-v7/test", "transfer-v4/test", "transfer-v9/test"
D7D, T4D = "decision-v7/development", "transfer-v4/development"
SUITE_RUNS = ["20261029-214858-suite-eval", "20261104-064327-suite-eval-phase2"]
NEW_SUITES = {"SemIf": "semif-v1--development", "Scienthoon": "scienthoon-v1--development", "Binding": "binding-v1--all",
              "Public trio": "public-trio", "transfer-r3": "transfer-r3--test"}
rng = np.random.default_rng(0)


def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    e = np.exp(z - z.max())
    return e / e.sum()


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def final(run):
    return json.load(open(f"{ROOT}/runs/{run}/final.json"))


def preds(run, split):
    return read(f"{ROOT}/runs/{run}/predictions/{split.replace('/', '--')}.jsonl.gz")


def recipes():
    out = {}
    for d in sorted(glob.glob(f"{ROOT}/runs/*-tino-*")):
        run = os.path.basename(d)
        if "smoke" not in run and os.path.exists(f"{d}/final.json") and os.path.isdir(f"{d}/predictions"):
            out.setdefault(re.sub(r"-s\d$", "", run[16:]), []).append(run)
    return out


def test(d, perms=10000, boots=4000):
    """Paired difference in points: mean, bootstrap interval, two-sided sign-flip p."""
    d = np.asarray(d, float)
    boot = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(boots // 500)])
    hits = sum(int((np.abs((rng.choice([-1.0, 1.0], (1000, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12).sum())
               for _ in range(perms // 1000))
    return {"diff": round(100 * d.mean(), 2), "lo": round(100 * np.percentile(boot, 2.5), 2),
            "hi": round(100 * np.percentile(boot, 97.5), 2), "p": round((hits + 1) / (perms + 1), 5), "n": len(d)}


def correct(rows):
    return np.array([np.argmax(r["logits"]) == r["label"] for r in rows], float)


def by_seed(R, recipe, split):
    return np.array([correct(preds(run, split)) for run in R[recipe]])


# 1. Student size on the suites nobody looked at while choosing recipes
def size(R):
    names = {m for s in SUITE_RUNS for m in final(s)["models"]}

    def suite(recipe, s):
        out = []
        for n in (recipe, f"{recipe}-s1", f"{recipe}-s2"):
            if n in names:
                path = next(p for p in (f"{ROOT}/runs/{r}/predictions/{n}--{s}.jsonl.gz" for r in SUITE_RUNS) if os.path.exists(p))
                out.append(correct(read(path)))
        return np.array(out)

    out = {}
    for label, small in (("against 0.6B at the same precision (1 seed)", "tino-adapter-bf16"), ("against 0.6B fp32 (3 seeds)", "tino-adapter")):
        rows = {}
        for name, s in NEW_SUITES.items():
            a, b = suite("tino-adapter-1.7b", s), suite(small, s)
            rows[name] = {"big": a.mean(), "small": b.mean(), **test(a.mean(0) - b.mean(0)),
                          "every_big_seed_above_every_small_seed": bool(a.mean(1).min() > b.mean(1).max())}
        for name, s in (("transfer-v4", T4), ("transfer-v9", T9), ("decision-v7", D7)):
            a, b = by_seed(R, "tino-adapter-1.7b", s), by_seed(R, small, s)
            rows[name] = {"big": a.mean(), "small": b.mean(), **test(a.mean(0) - b.mean(0)),
                          "every_big_seed_above_every_small_seed": bool(a.mean(1).min() > b.mean(1).max())}
        out[label] = rows
    return out


# 2. More data of the same kind (development splits; the uncollapsed runs, with the collapsed ones listed)
def data_size():
    out = []
    for n, name in ((1000, "abl-finetuned-1k"), (4000, "abl-finetuned-4k"), (15576, "tino-finetuned"),
                    (1000, "abl-adapter-1k"), (4000, "abl-adapter-4k"), (15576, "tino-adapter")):
        for d in sorted(glob.glob(f"{ROOT}/runs/*-{name}") + glob.glob(f"{ROOT}/runs/*-{name}-s?")):
            if os.path.exists(f"{d}/final.json"):
                e = json.load(open(f"{d}/final.json"))["evals"]
                acc = {k: e[k].get("raw", e[k])["accuracy"] for k in (D7D, T4D)}
                out.append({"questions": n, "method": "adapter" if "adapter" in name else "full fine-tune",
                            "run": os.path.basename(d), "trained": acc[D7D], "new": acc[T4D], "learned": acc[D7D] > 0.45})
    return out


# 3. Small model first, 4B teacher only when it is unsure
def teacher_logp(split):
    path = hf_hub_download(LABELS, f"{TEACHER}/{split}.jsonl", repo_type="dataset", revision=LABELS_REV)
    return {(r["rec_idx"], r["qid"]): r["teacher_logp"] for r in map(json.loads, open(path))}


def blend(R):
    teach = {s: teacher_logp(s) for s in (D7, T4, T9, D7D, T4D)}

    def pair(run, split):
        T, rows = final(run)["temperature"], preds(run, split)
        K = max(len(r["logits"]) for r in rows)
        A, B = np.full((len(rows), K), -1e9), np.full((len(rows), K), -1e9)
        has = np.zeros(len(rows), bool)
        for i, r in enumerate(rows):
            A[i, : len(r["logits"])] = np.log(softmax(r["logits"], T) + 1e-12)
            t = teach[split].get((r["rec_idx"], r["qid"]))
            if t is not None:
                B[i, : len(t)] = np.log(softmax(t, TEACHER_T) + 1e-12)
                has[i] = True
        return np.array([r["label"] for r in rows]), A, B, has

    def apply(q, w, gate):
        y, A, B, has = q
        ask = (np.exp(A.max(1)) < gate) & has
        return (np.where(ask[:, None], (1 - w) * A + w * B, A).argmax(1) == y).astype(float), ask

    out = {}
    for recipe in ("tino-distil-a025", "tino-distil", "tino-adapter-bf16", "tino-adapter-1.7b", "tino-distil-1.7b"):
        alone, gated, asked, chosen = ({s: [] for s in (D7, T4, T9)} for _ in range(4))
        for run in R[recipe]:
            dev = [pair(run, s) for s in (D7D, T4D)]
            grid = []
            for w in np.arange(0, 1.001, 0.05):
                for g in np.arange(0, 1.001, 0.05):
                    r = [apply(q, w, g) for q in dev]
                    grid.append((np.mean([x[0].mean() for x in r]), np.mean([x[1].mean() for x in r]), w, g))
            best = max(grid)[0]
            _, _, w, g = min((x for x in grid if x[0] >= best - 0.005), key=lambda x: x[1])  # cheapest within half a point
            for s in (D7, T4, T9):
                q = pair(run, s)
                ok, ask = apply(q, w, g)
                alone[s].append(apply(q, 0, 0)[0]); gated[s].append(ok); asked[s].append(ask.mean())
                chosen[s].append([round(float(w), 2), round(float(g), 2)])
        out[recipe] = {s: {"alone": np.mean(alone[s]), "gated": np.mean(gated[s]), "asked": np.mean(asked[s]),
                           "weight_and_gate_per_seed": chosen[s], **test(np.mean(gated[s], 0) - np.mean(alone[s], 0))} for s in (D7, T4, T9)}
    q = [pair(R["tino-distil"][0], s) for s in (D7, T4, T9)]
    out["4B teacher alone"] = {s: {"all questions": float((x[2].argmax(1) == x[0])[x[3]].sum() / len(x[0])),
                                   "questions it can letter": float((x[2].argmax(1) == x[0])[x[3]].mean())} for s, x in zip((D7, T4, T9), q)}
    return out


# 4. Does confidence fall when the deciding fact is removed? (110 pairs in transfer-v9)
def unknowable(R):
    recs = [json.loads(x) for x in open(hf_hub_download(SUITES_REPO, "v9/transfer-v9/test.jsonl", repo_type="dataset", revision=SUITES_REV))]
    at = {r["_meta"]["id"]: i for i, r in enumerate(recs)}
    pairs = [(i, at[r["_meta"]["control_id"]]) for i, r in enumerate(recs) if r["_meta"].get("source") == "unknowable"]
    out, drops = {}, {}
    for recipe in R:
        U, C, auc = [], [], []
        for run in R[recipe]:
            T = final(run)["temperature"]
            c = {r["rec_idx"]: softmax(r["logits"], T).max() for r in preds(run, T9)}
            u, k = np.array([c[a] for a, _ in pairs]), np.array([c[b] for _, b in pairs])
            U.append(u); C.append(k)
            auc.append(np.mean([(x > u).mean() + 0.5 * (x == u).mean() for x in k]))
        drops[recipe] = np.mean(C, 0) - np.mean(U, 0)
        out[recipe] = {"over_80_missing": float((np.array(U) > 0.8).mean()), "over_80_present": float((np.array(C) > 0.8).mean()),
                       "auroc": float(np.mean(auc)), "auroc_per_seed": [round(float(a), 3) for a in auc], "drop": test(drops[recipe])}
    out["tests"] = {"distil - adapter, 0.6B": test(drops["tino-distil"] - drops["tino-adapter"]),
                    "distil - adapter, 1.7B": test(drops["tino-distil-1.7b"] - drops["tino-adapter-1.7b"])}
    return out


# 5. Smaller ones: seeds, ensembles, checkpoint selection, score questions
def small(R):
    out = {"ensembles": {}, "seed_churn": {}, "score": {}}
    for recipe in ("tino-adapter", "tino-adapter-1.7b", "tino-finetuned", "tino-distil"):
        out["ensembles"][recipe] = {}
        for s in (D7, T4, T9):
            P = [[softmax(r["logits"], final(run)["temperature"]) for r in preds(run, s)] for run in R[recipe]]
            y = [r["label"] for r in preds(R[recipe][0], s)]
            ens = np.array([np.argmax(np.mean([p[i] for p in P], 0)) == y[i] for i in range(len(y))], float)
            one = by_seed(R, recipe, s).mean(0)
            out["ensembles"][recipe][s] = {"single": one.mean(), "ensemble": ens.mean(), **test(ens - one)}
            if recipe == "tino-adapter":
                out["ensembles"].setdefault("one 1.7B - three 0.6B", {})[s] = test(by_seed(R, "tino-adapter-1.7b", s).mean(0) - ens)
    for recipe in ("tino-adapter", "tino-adapter-1.7b"):
        for s in (D7, T4):
            A = np.array([[np.argmax(r["logits"]) for r in preds(run, s)] for run in R[recipe]])
            out["seed_churn"][f"{recipe} {s}"] = float(np.mean([(A[i] != A[j]).mean() for i in range(len(A)) for j in range(i)]))
    X = []
    for recipe, runs in R.items():
        if "1.7b" in recipe and recipe != "tino-distil-t1.7b":
            continue
        for run in runs:
            e = final(run)["evals"]
            X.append([(e[k].get("raw") or e[k])["accuracy"] if "raw" in e[k] else e[k]["accuracy"] for k in (D7D, T4D, D7, T4)])
    X = np.array(X)
    c = np.corrcoef(X.T)
    out["dev_to_test_correlation"] = {"runs": len(X), "d7 dev -> d7 test": c[0, 2], "d7 dev -> new-source test": c[0, 3],
                                      "new-source dev -> new-source test": c[1, 3]}
    for recipe in ("tino-adapter", "tino-distil", "tino-distil-a1", "tino-adapter-1.7b"):
        arg, med, near = [], [], []
        for run in R[recipe]:
            T = final(run)["temperature"]
            rows = [r for r in preds(run, D7) if r["qtype"] == "score"]
            p = [softmax(r["logits"], T) for r in rows]
            y = np.array([r["label"] for r in rows])
            a, m = np.array([np.argmax(q) for q in p]), np.array([np.searchsorted(np.cumsum(q), 0.5) for q in p])
            arg.append(a == y); med.append(m == y); near.append(np.abs(a - y) <= 1)
        out["score"][recipe] = {"exact": np.mean(arg), "within_one": np.mean(near), "exact_median_decoding": np.mean(med),
                                **test(np.mean(med, 0) - np.mean(arg, 0))}
    return out


def main():
    R = recipes()
    out = {"size": size(R), "data_size": data_size(), "blend": blend(R), "unknowable": unknowable(R), **small(R)}
    os.makedirs(f"{ROOT}/docs/insights", exist_ok=True)
    text = json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    text = re.sub(r"(\d\.\d{4})\d+", r"\1", text)
    open(f"{ROOT}/docs/insights/insights.json", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
