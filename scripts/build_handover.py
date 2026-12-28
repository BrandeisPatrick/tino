"""Build the hand-over data set: what Tino already has, in eight tidy tables for whoever takes over.

    HF_HUB_DISABLE_XET=1 uv run --no-project --with pandas --with pyarrow --with huggingface_hub \\
        python scripts/build_handover.py OUT_DIR

It trains nothing, scores nothing new and builds no Phase 3 question. It reads this repository, and kev-suites at its
pinned commit (only to index the questions; their text is not copied). The same commit gives the same tables. Every
check at the end must pass, or nothing should be uploaded. What each table holds is on the data card, work/data_card.md.
"""
import collections, glob, gzip, hashlib, json, math, os, re, subprocess, sys, urllib.request

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEV, KEV_REV = "jaredpalmer/kev-suites", "cc4bac803e73112689ec327ffa481c519cbc7a05"  # as in tino/data.py
FILES = {("decision-v7", s): f"v7/decision-v7/{s}.jsonl" for s in ("train", "development", "calibration", "test")}
FILES |= {("transfer-v4", s): f"v4/transfer-v4/{s}.jsonl" for s in ("development", "test")}
FILES |= {("transfer-v9", "test"): "v9/transfer-v9/test.jsonl", ("decision-v4", "development"): "v4/decision-v4/development.jsonl",
          ("transfer-r3", "test"): "round3/transfer-r3/test.jsonl", ("semif-v1", "development"): "external/semif-v1/development.jsonl",
          ("scienthoon-v1", "development"): "external/scienthoon-v1/development.jsonl",
          ("binding-v1", "all"): "diagnostics/binding-v1.jsonl", ("public-pool-v6", "test"): "public-pool-v6/test.jsonl"}
TRIO = {"arc", "openbookqa", "csqa"}  # the only sources of public-pool-v6 that were ever scored
SPECIAL = {"public-trio": ("public-pool-v6", "test"), "kev-check-decision-v4": ("decision-v4", "development"),
           "kev-check-transfer-v4": ("transfer-v4", "development")}

# Licence class, read from the words each data set states. Not legal advice.
USE = {"free": "Use and share, with credit", "share-alike": "Use; shared rows keep the same licence",
       "non-commercial": "Research tests only, never training", "unclear": "Research use here; do not hand out rows",
       "none stated": "Research use here; do not hand out rows"}
KEV_LICENCE = {  # source name in kev-suites -> (data set, licence class)
    "banking77": ("BANKING77", "free"), "boolq": ("BoolQ", "share-alike"), "agnews": ("AG News", "none stated"),
    "mnli": ("MultiNLI", "unclear"), "sst5": ("SST-5", "none stated"), "yelp": ("Yelp reviews", "unclear"),
    "trec": ("TREC", "none stated"), "dbpedia14": ("DBpedia", "share-alike"), "amazon": ("Amazon reviews", "unclear"),
    "imdb": ("IMDB", "none stated"), "mmlu": ("MMLU", "free"), "mmlu_pro": ("MMLU-Pro", "free"), "emotion": ("Emotion", "unclear"),
    "tweet_offensive": ("TweetEval, offensive", "unclear"), "qnli": ("QNLI", "unclear"), "paws": ("PAWS", "free"),
    "sciq": ("SciQ", "non-commercial"), "arc": ("ARC", "share-alike"), "openbookqa": ("OpenBookQA", "unclear"),
    "csqa": ("CommonsenseQA", "free"), "semif": ("SemIf", "free"), "scienthoon": ("Scienthoon", "free")}


def kev_source(src):
    base = re.sub(r"^buried_|_yn$", "", src)
    if base in KEV_LICENCE:
        return KEV_LICENCE[base]
    if base.split("_")[0] in ("semif", "scienthoon"):
        return KEV_LICENCE[base.split("_")[0]]
    return "made by code for kev-suites", "none stated"


def licence_class(words):
    w = words.lower()
    if "none usable" in w:
        return "none stated"
    if "-nc" in w:
        return "non-commercial"
    if any(x in w for x in ("unknown", "other", "yelp", "uploader", "mixed", "by-sa in the link", "blank")):
        return "unclear"
    return "share-alike" if "-sa" in w else "free" if re.match(r"(mit|apache|cc0|cc-by)", w) else "unclear"


def load(path):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def text_of(x):
    return re.sub(r"\s+", " ", x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True)).strip().lower()


def digest(*parts):
    return hashlib.sha256("\x1f".join(text_of(p) for p in parts).encode()).hexdigest()


def gold_index(q):
    label, crit = q.get("label"), q.get("criteria")
    if q["type"] == "noul":
        return None if label is None else int(bool(label))
    if q["type"] == "score":
        return label
    keys = list(crit) if isinstance(crit, dict) else crit
    return keys.index(label) if label in keys else None


def questions():
    rows, file_sha = [], {}
    for (suite, split), file in FILES.items():
        path = hf_hub_download(KEV, file, repo_type="dataset", revision=KEV_REV)
        file_sha[file] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        for i, line in enumerate(l for l in open(path) if l.strip()):
            rec = json.loads(line)
            for qid, q in rec["questions"].items():
                src = q.get("src") or (rec.get("_meta") or {}).get("source") or ""
                if suite == "public-pool-v6" and src not in TRIO:
                    continue
                name, cls = kev_source(src)
                rows.append(dict(question_id=f"{suite}/{split}/{i}/{qid}", suite=suite, split=split, record=i, qid=qid, file=file,
                                 source=src, made_from=name, licence_class=cls, allowed_use=USE[cls], type=q["type"],
                                 answer=text_of(q["label"]) if q.get("label") is not None else None, order=digest(json.dumps(q.get("criteria") or "")),
                                 options=2 if q["type"] == "noul" else len(q.get("criteria") or []), gold=gold_index(q),
                                 text_sha256=digest(rec["state"], q.get("instructions", ""), q.get("criteria") or "", q["type"]),
                                 state_sha256=digest(rec["state"])))
    d = pd.DataFrame(rows)
    first = d.groupby("text_sha256")["question_id"].transform("first")
    d["same_as"] = first.where(first != d["question_id"])
    by_id = d.set_index("question_id")
    other = d.same_as.dropna()
    d["copy"] = pd.Series(["same" if by_id.order[a] == by_id.order[b] else "options in another order" for a, b in zip(d.question_id[other.index], other)], index=other.index, dtype=object)
    d["copy_answer_differs"] = pd.Series([by_id.answer[a] != by_id.answer[b] for a, b in zip(d.question_id[other.index], other)], index=other.index, dtype=object).astype("boolean")
    trained = set(d[(d.suite == "decision-v7") & (d.split == "train")].state_sha256)
    d["state_in_training"] = d.state_sha256.isin(trained)
    d["gold"] = d.gold.astype("Int64")
    return d.drop(columns=["order", "answer"]), file_sha


def runs():
    R = load("docs/results.json")["runs"]
    keep = ["id", "name", "kind", "method", "status", "stopped_reason", "smoke", "collapsed", "base_model", "base_revision", "seed", "epochs",
            "train_limit", "alpha", "backbone_lr", "brier_weight", "temperature", "best_step", "train_minutes", "trainable_params",
            "peak_gb", "teacher", "teacher_temperature", "labels_revision", "code_commit", "code_dirty", "has_predictions"]
    mac_only = "Patrick's Mac only"
    out, scores = [], []
    for r in R:
        cfg = load(f"runs/{r['id']}/config.json")
        cloud, ck = "-cloud" in r["id"], os.path.join(ROOT, "runs", r["id"], "checkpoint.json")
        pub = (json.load(open(ck)) if os.path.exists(ck) else {}).get("published")
        w = (f"public: {pub['repo']}@{pub['revision'][:8]}" if pub else None if not os.path.exists(ck) or r["smoke"]
             else f"private: BrandeisPatrick/tino-cloud-runs/{r['id']}" if cloud else mac_only)
        out.append({**{k: r.get(k) for k in keep}, "machine": "cloud" if cloud else "mac", "lora_rank": (r.get("lora") or {}).get("rank"),
                    "started": r["started"], "dtype": cfg.get("dtype"), "weights": w, "config": json.dumps(cfg, sort_keys=True)})
        for where, m in (r.get("metrics") or {}).items():
            if isinstance(m, dict) and "acc" in m:
                scores.append({"run_id": r["id"], "model": r["name"], "smoke": r["smoke"], "test": where, **{k: m.get(k) for k in ("n", "acc", "brier", "ece_raw", "ece_cal", "ms")}})
        for model, s in (r.get("suite_eval") or {}).items():
            for where, m in s.items():
                if isinstance(m, dict) and "acc" in m:
                    scores.append({"run_id": r["id"], "model": model, "smoke": False, "test": where, **{k: m.get(k) for k in ("n", "acc", "brier", "ece_raw", "ece_cal", "ms")}})
    return pd.DataFrame(out), pd.DataFrame(scores)


def predictions(q, run_table):
    info = run_table.set_index("id")
    gold, copies = q.set_index("question_id").gold.to_dict(), set(q[q.same_as.notna()].question_id)
    made = {}  # model name in a suite evaluation -> training run
    for f in glob.glob(f"{ROOT}/runs/*suite-eval*/config.json"):
        for m in json.load(open(f))["models"]:
            if "run" in m:
                made[m["name"]] = os.path.basename(sorted(glob.glob(os.path.join(ROOT, m["run"])))[-1])
    out = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{ROOT}/runs/*/predictions/*.jsonl.gz")):
        run = f.split("/")[-3]
        if info.smoke[run]:
            continue
        parts = os.path.basename(f)[:-9].split("--")
        model, test = (parts[0], parts[1:]) if parts[0] not in ("decision-v7", "transfer-v4", "transfer-v9") else (info.name[run], parts)
        suite, split = SPECIAL.get(test[0]) or test
        trained_by = made.get(model) if "suite-eval" in run else run
        seen = set()
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            z = np.array(r["logits"], float)
            logp = z - z.max(); logp -= math.log(np.exp(logp).sum())
            qid = f"{suite}/{split}/{r['rec_idx']}/{r['qid']}"
            seen.add(qid)
            row = dict(question_id=qid, scored_in=run, model=model, training_run=trained_by, suite=suite, split=split, source=r["src"], type=r["qtype"],
                       gold=r["label"], predicted=int(z.argmax()), correct=bool(z.argmax() == r["label"]), tied=int((z == z.max()).sum()) > 1, gold_at_top=bool(z[r["label"]] == z.max()), p_gold=float(np.exp(logp[r["label"]])),
                       brier=float(((np.exp(logp) - np.eye(len(z))[r["label"]]) ** 2).sum()), logits=[float(x) for x in z],
                       written=r.get("written"), written_index=r.get("written_idx"), written_correct=(r["written_idx"] == r["label"]) if "written_idx" in r else None, repeat=qid in copies, gold_agrees=gold.get(qid) == r["label"])
            for k, v in row.items():
                out[k].append(v)
        assert len(seen) == sum(1 for _ in gzip.open(f, "rt")), f
    d = pd.DataFrame(out)
    d["written_index"] = d.written_index.astype("Int64")
    d["written_correct"] = d.written_correct.astype("boolean")
    return d


ALIAS = {"Yelp reviews": "Yelp review full", "TREC": "TREC question types", "Amazon reviews": "Amazon reviews (en)", "DBpedia": "DBpedia-14",
         "SQuAD 2.0": "SQuAD 2.0 (can it be answered?)", "MASSIVE": "MASSIVE (en)", "CFPB complaints": "CFPB consumer complaints",
         "LEDGAR": "LexGLUE: LEDGAR, UNFAIR-ToS, CaseHOLD", "UNFAIR-ToS": "LexGLUE: LEDGAR, UNFAIR-ToS, CaseHOLD",
         "CaseHOLD": "LexGLUE: LEDGAR, UNFAIR-ToS, CaseHOLD", "HelpSteer3": "HelpSteer3 (preference)", "CLINC150": "CLINC150 + out-of-scope",
         "TweetEval, offensive": "TweetEval (offensive)", "PubMedQA": "PubMedQA (labelled)"}


def data_sources():
    checked, S, out, used = {d["name"]: d for d in load("docs/review/data_check.json")}, load("plan/sources.json"), [], set()
    for s in S["sources"]:
        c = checked[ALIAS.get(s["name"], s["name"])]
        used.add(c["name"])
        cls = licence_class(s["licence_stated"])
        if c["licence_words"].lower().count("freely used for any purpose"):
            cls = "free"
        out.append(dict(name=s["name"], in_plan=", ".join(s["roles"]), repo=s["repo"], revision=s["revision"], part=json.dumps(s["part"]) if "part" in s else None,
                        licence_stated=s["licence_stated"], licence_words=c["licence_words"], licence_class=cls,
                        allowed_use=USE["non-commercial"] if cls == "non-commercial" else USE[cls], watch_for=s.get("note"), size_seen=c["size_seen"], check=c["verdict"], check_note=c["note"]))
    for n, c in checked.items():
        if n not in used:
            out.append(dict(name=n, in_plan="no", licence_words=c["licence_words"], size_seen=c["size_seen"], check=c["verdict"], check_note=c["note"]))
    return pd.DataFrame(out)


def models():
    def tag(repo):
        try:
            d = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=40))
            return (d.get("cardData") or {}).get("license") or next((t[8:] for t in d.get("tags", []) if t.startswith("license:")), "none stated")
        except Exception as e:
            raise SystemExit(f"{repo}: {e}")
    out = [dict(name=m["repo"], made_by="others", where=m["repo"], revision=m["revision"], use=m["use"], licence_stated=tag(m["repo"])) for m in load("plan/sources.json")["models"]]
    page = open(f"{ROOT}/work/data.md").read()
    for n, sha in re.findall(r"^\| `(tino-[\w-]+)` \|.*`([0-9a-f]{64})` \|$", page, re.M):
        out.append(dict(name=n, made_by="Tino", where=f"BrandeisPatrick/{n} (public)", use="released model", sha256=sha, licence_stated=tag(f"BrandeisPatrick/{n}")))
    for sha, n in re.findall(r"^([0-9a-f]{64})  (\S+)$", open(f"{ROOT}/work/README.md").read(), re.M):
        out.append(dict(name=n, made_by="Tino", where=f"BrandeisPatrick/tino-cloud-runs/{n} (private)", use="cloud rerun", sha256=sha, licence_stated="not released"))
    return pd.DataFrame(out)


def closest():
    return pd.DataFrame([{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)) for k, v in c.items()} for c in load("docs/review/closest_studies.json")])


def papers():
    P = [{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in p.items()} for p in load("docs/review/papers.json")]
    return pd.DataFrame(P).astype(str)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(f"{out}/data", exist_ok=True)
    q, shas = questions()
    r, s = runs()
    p = predictions(q, r)
    full = r[(r.kind == "training") & (r.status == "finished") & ~r.smoke & r.train_limit.isna() & (r.collapsed != True)].id
    q["share_correct"] = q.question_id.map(p[p.training_run.isin(full)].groupby("question_id").correct.mean())
    q["times_scored"] = q.question_id.map(p.groupby("question_id").size()).fillna(0).astype(int)
    t = dict(questions=q, predictions=p.drop(columns=["gold_agrees", "gold_at_top"]), runs=r, scores=s, papers=papers(), closest_studies=closest(), data_sources=data_sources(), models=models())

    # checks
    known = set(q.question_id)
    assert q.question_id.is_unique and p.question_id.isin(known).all(), "every prediction points at one question"
    assert not p.duplicated(["question_id", "scored_in", "model"]).any(), "no question twice in one run"
    print("answers that agree with the source file:", f"{p.gold_agrees.mean():.4%}")
    if not p.gold_agrees.all():
        print(p[~p.gold_agrees].groupby(["suite", "type"]).size())
    # Saved scores are rounded, so an exact tie for the top option can go either way: accept anything between both readings.
    # Models that write their answer are recorded by what they wrote.
    p["low"] = p.written_correct.astype("Float64").fillna((p.correct & ~p.tied).astype(float)).astype(float)
    p["high"] = p.written_correct.astype("Float64").fillna(p.gold_at_top.astype(float)).astype(float)
    acc = p.assign(test=p.suite + "/" + p.split).groupby(["scored_in", "model", "test"]).agg(low=("low", "mean"), high=("high", "mean"), size=("low", "size"), mean=("correct", "mean"))
    bad = n = exact = 0
    for x in s[~s.smoke].itertuples():
        test = "/".join(SPECIAL[x.test]) if x.test in SPECIAL else x.test
        if (x.run_id, x.model, test) in acc.index:
            a = acc.loc[(x.run_id, x.model, test)]
            n += 1
            exact += abs(a["mean"] - x.acc) <= 6e-5
            if not a["low"] - 6e-5 <= x.acc <= a["high"] + 6e-5 or (x.n and x.n != a["size"]):
                bad += 1
                print("differs", x.run_id, x.model, test, a["mean"], x.acc, a["size"], x.n)
    print(f"accuracy recomputed for {n} run and test pairs: {exact} the same from the saved scores, {n - exact - bad} the same once ties or written answers are counted as the run did, {bad} differ")
    assert q.source.ne("").all() and t["data_sources"].name.is_unique and t["papers"].url.is_unique
    man = {"built_from_commit": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(), "kev_suites": {"revision": KEV_REV, "files": shas}, "tables": {}}
    for name, d in t.items():
        f = f"{out}/data/{name}.parquet"
        d.reset_index(drop=True).to_parquet(f, index=False, compression="zstd")
        man["tables"][name] = {"rows": len(d), "columns": len(d.columns), "bytes": os.path.getsize(f), "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()}
        print(name, man["tables"][name])
    json.dump(man, open(f"{out}/manifest.json", "w"), indent=1)
