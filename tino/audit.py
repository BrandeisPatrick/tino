"""Verify the frozen Tino records and emit aggregate evidence only.

This program reads existing scores. It does not import the Tino trainer, fit a
model or temperature, select a gate, or access the five proposed test suites.
The original bootstrap and sign-flip sequence is checked for all 39 tests.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
REV = "989f4081f122525f251e92ca4d1afd0282949ba8"
DATA = "cc4bac803e73112689ec327ffa481c519cbc7a05"
LABELS = "31e5bfd7100cb600f8272437c33a7ab755a1cfbe"
REPLAY = "e3b9803b3b3b674ecaac505fe175cdecfa410024"
TEACHER = "20261023-140510-teacher-qwen3-4b"
PREFIX = "qwen3-4b-instruct-2507"
D7, V4, V9 = "decision-v7", "transfer-v4", "transfer-v9"
SUITES = (D7, V4, V9)
CLOUD = {
    "cloud-label": ["20261223-145614-tino-adapter-cloud",
                    "20261224-015211-tino-adapter-cloud-ck-s1",
                    "20261224-075023-tino-adapter-cloud-macstart-s1"],
    "cloud-mixed": ["20261223-204236-tino-distil-cloud",
                    "20261224-133904-tino-distil-cloud-macstart-s1",
                    "20261225-003547-tino-distil-cloud-macstart-s2"],
}
STOPS = ["20261224-011140-tino-adapter-cloud-s1",
         "20261224-072908-tino-distil-cloud-ck-s1",
         "20261224-193500-tino-adapter-cloud-macstart-s2",
         "20261029-205913-tino-adapter-s2",
         "20261029-230744-tino-adapter-s2"]
MAC = {
    "label": "adapter", "mixed": "teacher 0.5", "quarter": "teacher 0.25",
    "three-quarter": "teacher 0.75", "teacher": "teacher only",
    "unsoftened": "teacher 0.5, unsoftened", "larger-label": "adapter 1.7B",
    "larger-mixed": "teacher 0.5, 1.7B", "precision": "adapter, bf16",
}
POLICIES = {"quarter": "tino-distil-a025", "mixed": "tino-distil",
            "larger-label": "tino-adapter-1.7b", "larger-mixed": "tino-distil-1.7b",
            "precision": "tino-adapter-bf16"}
METRICS = ("accuracy", "mean_confidence", "ece", "nll", "brier", "confident_error")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Inputs:
    def __init__(self, archive, cache, fetch):
        self.archive, self.cache, self.fetch = archive, cache, fetch
        head = subprocess.check_output(["git", "-C", archive, "rev-parse", "HEAD"], text=True).strip()
        require(head == REV, "Check out Tino commit " + REV + " before auditing.")
        self.hashes = {}

    def read(self, name):
        data = (self.archive / name).read_bytes()
        self.hashes[name] = digest(data)
        return data

    def js(self, name):
        return json.loads(self.read(name))

    def public(self, repo, rev, file, sha=None):
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
        local = self.cache / repo / rev / file
        if not local.exists() and self.fetch:
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if sha:
                require(digest(data) == sha, "Unexpected checksum for " + file)
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
        if not local.exists():
            raise FileNotFoundError(f"Missing {local}, populate the external cache with --fetch")
        data = local.read_bytes()
        self.hashes[url] = digest(data)
        require(not sha or self.hashes[url] == sha, "Checksum mismatch for " + file)
        return data


def read_rows(data):
    return [json.loads(line) for line in data.splitlines()]


def key(r):
    return r["rec_idx"], r["qid"]


def signature(r):
    return (*key(r), r["src"], r["qtype"], r["label"], r["k"] if "k" in r else len(r["logits"]))


def probabilities(logits, temperature):
    m = max(logits)
    values = [math.exp((x - m) / temperature) for x in logits]
    total = sum(values)
    return [v / total for v in values]


def winner(p):
    return max(range(len(p)), key=p.__getitem__)


def summarize(rows, temperature):
    """Independent implementation. Confidence bins are (j/15, (j+1)/15]."""
    n = len(rows)
    bins = [0.] * 15
    correct = confidence = errors = brier = nll = 0
    sources = defaultdict(lambda: [0, 0, 0.])
    for row in rows:
        p = probabilities(row["logits"], temperature)
        y = row["label"]
        ok, c = int(winner(p) == y), max(p)
        correct += ok
        confidence += c
        nll -= math.log(max(p[y], 1e-12))
        brier += sum((x - int(i == y))**2 for i, x in enumerate(p))
        errors += int(c >= .9 and not ok)
        bins[math.ceil(15 * c) - 1] += c - ok
        s = sources[row["src"]]
        s[0] += 1
        s[1] += ok
        s[2] += c
    metric = dict(zip(METRICS, [correct/n, confidence/n, sum(map(abs, bins))/n,
                                nll/n, brier/n, errors/n]))
    by_source = {k: {"n": size, "correct": hits, "confidence": conf/size,
                     "gap": (conf - hits)/size} for k, (size, hits, conf) in sources.items()}
    return metric, by_source


def inspect_suites(inputs, teacher):
    """Only original tests, manifests and the existing teacher records."""
    origin, test, groups, labels = {}, {}, {}, {}
    for suite, version in zip(SUITES, (7, 4, 9)):
        folder = f"v{version}/{suite}"
        manifest = json.loads(inputs.public("jaredpalmer/kev-suites", DATA, folder + "/manifest.json"))
        if suite == D7:
            for split in ("train", "development", "calibration", "test"):
                entry = manifest["files"][split + ".jsonl"]
                ref = teacher["splits"][f"{D7}/{split}"]
                require(entry["questions"] == ref["questions"] and
                        entry["sha256"] == ref["data"]["sha256"], split)
                origin[split] = {k: entry[k] for k in ("records", "questions", "sha256")}
        test[suite] = inputs.public("jaredpalmer/kev-suites", DATA, folder + "/test.jsonl",
                                    manifest["files"]["test.jsonl"]["sha256"])
        rows = read_rows(test[suite])
        names, counts, source_ids = [], Counter(), defaultdict(set)
        for i, r in enumerate(rows):
            gid = r["_meta"]["group_id"]
            for qid, q in r["questions"].items():
                src = q["src"]
                o = q["criteria"] if q["type"] != "noul" else [False, True]
                y = list(o).index(q["label"]) if q["type"] == "choice" else int(q["label"])
                names.append((i, qid, src, q["type"], y, len(o)))
                counts[gid] += 1
                source_ids[src].add(gid)
        groups[suite] = {"questions": len(names), "records": len(rows), "groups": len(counts),
                         "group_sizes": dict(Counter(counts.values())),
                         "groups_per_source": {k: len(v) for k, v in source_ids.items()}}
        file = f"{PREFIX}/{suite}/test.jsonl"
        tb = inputs.public("BrandeisPatrick/tino-teacher-labels", REPLAY, file)
        require(tb == inputs.public("BrandeisPatrick/tino-teacher-labels", LABELS, file),
                "Teacher test data changed between revisions")
        saved = read_rows(tb)
        require([signature(r) for r in saved] == names and len(set(map(key, saved))) == len(names),
                f"Teacher rows misaligned on {suite}")
        require(all((r["teacher_logp"] is None) == (r["k"] > 26) for r in saved), suite)
        labels[suite] = saved
    require(test[V9].startswith(test[V4]), "Expected the entire v4 test file as v9 prefix")
    require(groups[V4]["group_sizes"] == {1: 444, 2: 40, 4: 60}, "Unexpected groups")
    require(len([r for r in labels[V9] if r["src"].startswith("unknowable_") and "control" not in r["src"]]) == 110, "Check v9")
    return origin, groups, labels


def replay(rows, teach, temperature, weight, gate):
    """Count decisions at one historical setting. No fitting or grid search."""
    direct = routed = asked = 0
    for row, other in zip(rows, teach, strict=True):
        p = probabilities(row["logits"], temperature)
        y, answer = row["label"], winner(p)
        direct += (answer == y)
        if other["teacher_logp"] is not None and max(p) + 1e-12 < gate:
            asked += 1
            q = probabilities(other["teacher_logp"], 9.)
            z = [(1 - weight)*math.log(a + 1e-12) + weight*math.log(b + 1e-12)
                 for a, b in zip(p, q, strict=True)]
            answer = winner(z)
        routed += (answer == y)
    return {"weight": weight, "gate": gate, "n": len(rows),
            "student": direct, "cascade": routed, "calls": asked}


def check_inference(inputs, sc):
    """Reproduce the archived tests in order, keeping the same RNG stream."""
    rng = np.random.default_rng(0)
    focal = {}
    for t in sc["tests"]:
        split = t["split"]
        ids = None
        def vector(rid):
            nonlocal ids
            name = split.replace("/", "--") + ".jsonl.gz"
            rows = sorted(read_rows(gzip.decompress(inputs.read(f"runs/{rid}/predictions/{name}"))), key=key)
            labels = [signature(r) for r in rows]
            if ids is None:
                ids = labels
            require(labels == ids, "Mismatched signatures")
            return [(r["written_idx"] if "written_idx" in r else winner(r["logits"]))
                    == r["label"] for r in rows]
        a, b = [np.array([vector(r) for r in sc["recipes"][t[x]]["runs"]], float)
                for x in ("a", "b")]
        differences = a.mean(0) - b.mean(0)
        observed, n = differences.mean(), len(differences)
        hits = 0
        for _ in range(10):
            null = (differences * rng.choice([-1., 1.], size=(2000, n))).mean(1)
            hits += int((np.abs(null) >= abs(observed) - 1e-12).sum())
        samples = differences[rng.integers(0, n, size=(5000, n))].mean(1)
        require(n == t["n"] and abs(observed - t["diff"]) < 1e-12 and (hits + 1)/20001 == t["p"] and
                np.allclose(np.percentile(samples, [2.5, 97.5]), t["ci95"], atol=1e-12, rtol=0),
                "Archived intervals or tests disagree")
        if t["a"] == "teacher 0.5" and t["b"] == "adapter":
            focal[split] = {k: t[k] for k in ("n", "diff", "ci95", "p", "p_holm", "p_holm_all")}
            focal[split]["matched"] = (a.mean(1) - b.mean(1)).tolist()
    families = defaultdict(list)
    for t in sc["tests"]:
        families[t["question"]].append(t)
    require(len(families["RQ4"]) == 15 and len(families["H4"]) == 3 and
            len(sc["tests"]) == 39, "Changed family")
    for tests in [*families.values(), sc["tests"]]:
        field = "p_holm_all" if tests is sc["tests"] else "p_holm"
        adjusted = 0
        for i, row in enumerate(sorted(tests, key=lambda x: x["p"])):
            adjusted = max(adjusted, min(1., row["p"] * (len(tests) - i)))
            require(abs(adjusted - row[field]) < 1e-12, "Holm correction mismatch")
    require(len(focal) == 3, "Missing focal test")
    return focal


def audit(inputs):
    sc = inputs.js("docs/seed_compare.json")
    cloud = inputs.js("docs/cloud_compare.json")
    blend = inputs.js("docs/insights/insights.json")["blend"]
    teacher = inputs.js(f"runs/{TEACHER}/final.json")
    require(teacher["labels_revision"] == LABELS, "Teacher revision mismatch")
    teacher_cfg = inputs.js("configs/teacher-qwen3-4b.json")
    require(all(teacher_cfg[k] == teacher[k] for k in ("teacher", "teacher_revision"))
            and teacher_cfg["teacher_revision"] == "50d42775", "Teacher model mismatch")
    origin, groups, labels = inspect_suites(inputs, teacher)
    for name in ("docs/PHASE2.md", "docs/insights/README.md", "scripts/seed_compare.py",
                 "scripts/cloud_compare.py", "scripts/cloud.jobs", "scripts/insights.py",
                 "scripts/train.py", "scripts/train_torch.py", "scripts/label_teacher.py",
                 "tino/model.py", "tino/metrics.py", "tino/api.py", "tino/distil.py",
                 "tino/format.py", "tino/teacher.py", "HANDOFF.md", "TAKEOVER_PROMPT.md"):
        inputs.read(name)
    teacher_counts = {}
    for suite, ts in labels.items():
        answered = [r for r in ts if r["teacher_logp"] is not None]
        hits = sum(winner(r["teacher_logp"]) == r["label"] for r in answered)
        ref = teacher["splits"][suite + "/test"]
        require(len(answered) == ref["labelled"] and
                abs(hits/len(answered) - ref["raw"]["accuracy"]) < 1e-12, suite)
        teacher_counts[suite] = {"correct": hits, "eligible": len(answered), "total": len(ts)}
    for split, n in (("train", 14576), ("calibration", 1088)):
        saved = read_rows(inputs.public("BrandeisPatrick/tino-teacher-labels", LABELS,
                                        f"{PREFIX}/{D7}/{split}.jsonl"))
        require(len(saved) == origin[split]["questions"] and
                sum(r["teacher_logp"] is not None for r in saved) == n, split)
        require(all(r["src"] == "banking77" for r in saved if r["teacher_logp"] is None), split)
        origin[split]["teacher_eligible"] = n
    cohorts = {k: sc["recipes"][name]["runs"] for k, name in MAC.items()} | CLOUD
    records, cascades, sources = {}, {}, {}
    unsoftened_ece = []
    counts = Counter()
    tolerance = defaultdict(float)
    for group, run_ids in cohorts.items():
        for i, rid in enumerate(run_ids):
            root = f"runs/{rid}/"
            cfg, data, pv, final = [inputs.js(root + f + ".json") for f in
                                    ("config", "data", "provenance", "final")]
            steps = {x["step"]: x["accuracy"] for x in read_rows(inputs.read(root+"evals.jsonl"))}
            require(final["run_id"] == rid and not pv["code"]["dirty"], rid)
            require(max(sorted(steps), key=steps.get) == final["best_step"], rid + " selection")
            require(data["train"]["sha256"] == origin["train"]["sha256"] and
                    data["dev"]["sha256"] == origin["development"]["sha256"] and
                    data["train_questions"] == 15576 and data["dev_questions"] == 1468 and
                    final["calibration_data"]["sha256"] == origin["calibration"]["sha256"], rid)
            require(cfg["calibration"] == [D7, "calibration"] and
                    cfg["lora"] == {"rank": 16, "scale": 2., "dropout": .05}
                    and cfg["epochs"] == 2 and cfg["pointer_dim"] == 256
                    and cfg["token_budget"] == 2048 and cfg["accum_microbatches"] == 1
                    and cfg["backbone_optimizer"] == "adamw" and cfg["backbone_lr"] == 1e-4
                    and cfg["head_lr"] == 2e-4
                    and cfg["max_state"] == 384 and cfg["max_row"] == 1536, rid + " config")
            if group in ("label", "mixed", *CLOUD):
                require(final["trainable_params"] == 10617344, rid + " trainable count")
            teacher_data = data.get("teacher", {})
            if teacher_data:
                require(teacher_data["revision"] == LABELS and
                        teacher_data["coverage"] == {"with_teacher": 14576, "without_teacher": 1000}
                        and teacher_data["temperature"] == (1 if group == "unsoftened" else teacher["temperature"]),
                        rid + " teacher")
            rec = {"seed": cfg["seed"], "group": group, "dtype": cfg["dtype"],
                   "code": pv["code"]["commit"], "base": cfg["base_model"], "base_revision": cfg["base_revision"],
                   "teacher_weight": teacher_data.get("alpha", 0), "teacher_T": teacher_data.get("temperature"),
                   "temperature": final["temperature"], "step": final["best_step"],
                   "trainable": final["trainable_params"], "external_start": cfg.get("mlx_start", False),
                   "cloud_redraw": cfg.get("torch_grad_checkpoint", False), "tests": {}}
            require(rec["seed"] == ([0, 1, 1][i] if group == "cloud-label" else i), rid + " seed")
            require(rec["teacher_weight"] == {
                "quarter": .25, "mixed": .5, "cloud-mixed": .5, "larger-mixed": .5,
                "three-quarter": .75, "teacher": 1, "unsoftened": .5,
            }.get(group, 0), rid + " training weight")
            bf16 = group in CLOUD or group.startswith("larger-") or group == "precision"
            require(rec["dtype"] == ("bfloat16" if bf16 else "float32"), rid + " precision")
            for suite in SUITES:
                ref = final["evals"][suite + "/test"]
                if suite == V4 and group in POLICIES:
                    dev_sources = final["evals"][V4 + "/development"]["raw"]["by_source"]
                    test_sources = ref["raw"]["by_source"]
                    seen = {s: v["n"] for s, v in test_sources.items() if s in dev_sources}
                    require(len(seen) == 8 and sum(seen.values()) == 668, "Gate source overlap")
                    groups[V4]["also_in_development"] = seen
                pred = read_rows(gzip.decompress(inputs.read(root + f"predictions/{suite}--test.jsonl.gz")))
                counts["test"] += 1
                ts = labels[suite]
                require([signature(r) for r in pred] == [signature(r) for r in ts], rid + " alignment")
                require(ref["raw"]["n"] == len(ts) and not any(ref["data"]["skipped"].values()), rid)
                rec["tests"][suite] = {}
                for mode, temp in (("raw", 1.), ("calibrated", final["temperature"])):
                    metrics, src = summarize(pred, temp)
                    if suite == V4 and group == "unsoftened" and mode == "raw":
                        unsoftened_ece.append(metrics["ece"])
                    for k, value in metrics.items():
                        err = abs(value - ref[mode][k])
                        if suite == V4 and group in ("label", "mixed", *CLOUD):
                            tolerance[k] = max(tolerance[k], err)
                        if k == "accuracy":
                            require(err < 1e-12, rid + " accuracy")
                        if k in ("nll", "brier", "mean_confidence"):
                            require(err < .00001, rid + " " + k)
                        if k == "ece":
                            require(err < .002, rid + " ECE")
                    rec["tests"][suite][mode] = {k: ref[mode][k] for k in METRICS}
                    if suite == V4 and group in ("label", "mixed"):
                        for s, cell in src.items():
                            check = ref[mode]["by_source"][s]
                            require(check["n"] == cell["n"] and
                                    abs(check["accuracy"] - cell["correct"]/cell["n"]) < 1e-12, s)
                        sources.setdefault(rid, {})[mode] = src
                if group in POLICIES:
                    w, g = blend[POLICIES[group]][suite + "/test"]["weight_and_gate_per_seed"][i]
                    cascades.setdefault(rid, {})[suite] = replay(pred, ts, final["temperature"], w, g)
            if group in CLOUD:
                for dev in (D7, V4):
                    path = root + f"predictions/{dev}--development.jsonl.gz"
                    pred = read_rows(gzip.decompress(inputs.read(path)))
                    require(len(set(map(key, pred))) == len(pred), path)
                    metrics, _ = summarize(pred, 1.)
                    ref = final["evals"][dev + "/development"]["raw"]
                    require(len(pred) == ref["n"] and abs(metrics["accuracy"]-ref["accuracy"]) < 1e-12,
                            path + " accuracy")
                counts["cloud_files"] += 5
            records[rid] = rec
    require(counts["cloud_files"] == 30 and tolerance["ece"] < 1e-6, "Check rounding or run set")
    for group, recipe in POLICIES.items():
        for suite in SUITES:
            rows = [cascades[r][suite] for r in cohorts[group]]
            ref = blend[recipe][suite + "/test"]
            for field, archived in (("student", "alone"), ("cascade", "gated"), ("calls", "asked")):
                rate = sum(r[field] for r in rows)/sum(r["n"] for r in rows)
                # insights.py truncates serialized proportions at four decimals.
                require(abs(rate - ref[archived]) < 1.000001e-4, recipe + " " + field)
            gain = mean(100*(r["cascade"] - r["student"])/r["n"] for r in rows)
            require(abs(gain - ref["diff"]) <= .0050001, recipe + " difference")
    for group in CLOUD:
        keyname = ("label" if group == "cloud-label" else "teacher") + ", cloud"
        raw = [round(records[r]["tests"][V4]["raw"]["ece"], 3) for r in cohorts[group]]
        require(raw == cloud["calibration"][keyname]["raw ece transfer-v4/test"], group)
    stopped = {r: inputs.js(f"runs/{r}/aborted.json")["step"] for r in STOPS}
    collapse = read_rows(inputs.read(f"runs/{STOPS[2]}/evals.jsonl"))[0]
    require(stopped[STOPS[2]] == 522 and round(collapse["nll"], 4) == 1.4785, "Collapse record")
    return {"archive": REV, "suites_revision": DATA, "teacher_labels": LABELS, "replay_labels": REPLAY,
            "teacher_run": TEACHER, "teacher_temperature": teacher["temperature"],
            "teacher_model": teacher["teacher"], "teacher_revision": teacher["teacher_revision"],
            "teacher_prompt_digest_prefix": teacher["prompt_sha"],
            "teacher_test": teacher_counts, "decision_v7": origin, "split_metadata": groups,
            "cohorts": cohorts, "runs": records, "v4_by_source": sources,
            "accuracy_tests": check_inference(inputs, sc), "replay": cascades,
            "stopped_steps": stopped, "collapse_first_dev_nll": collapse["nll"],
            "checked_archives": dict(counts), "v4_max_abs_rounding_error_main": dict(tolerance),
            "v4_unsoftened_raw_ece_rounded_logits": unsoftened_ece}


def stable(obj):
    """Ignore differences in the last floating-point bits across platforms."""
    if isinstance(obj, float):
        return round(obj, 12)
    if isinstance(obj, dict):
        return {k: stable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [stable(v) for v in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local Tino checkout pinned to " + REV)
    parser.add_argument("cache", type=Path, help="Outside both repositories, for public data files")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing public files into cache")
    parser.add_argument("--write", action="store_true", help="Regenerate the aggregate exhibits' inputs")
    args = parser.parse_args()
    for base in (ROOT.parent, args.archive.resolve()):
        require(not args.cache.resolve().is_relative_to(base), "Keep data outside the repositories")
    inputs = Inputs(args.archive, args.cache, args.fetch)
    report = audit(inputs)
    for name, obj in (("evidence", report), ("checksums", inputs.hashes)):
        path = ROOT / "generated" / (name + ".json")
        content = json.dumps(stable(obj), indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.write:
            path.write_text(content)
        else:
            require(path.read_text() == content, f"{name} has changed")
    print(f'Verified {len(report["runs"])} finished runs, {report["checked_archives"]["cloud_files"]} '
          f'cloud archives, 39 archived tests, 15 historical cascade rows and {len(inputs.hashes)} input checksums.')


if __name__ == "__main__":
    main()
