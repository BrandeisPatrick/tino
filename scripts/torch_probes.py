"""Run released tino models on a Linux CPU with PyTorch, and two probes that need new inference.

MLX is slow on x86 CPUs; this port reuses tino/format.py and tino/data.py (no MLX import), merges the LoRA weights and
applies the pointer head. `--check` compares it with the logits the Mac recorded for the same model.

Probes (fixed before running, nothing tuned):
- order: every transfer-v4 choice question under four option orders (as written, reversed, two random), then the
  average of the four distributions. Does averaging away the order effect make the model more accurate?
- days: rule questions about dates, with the day count worked out in code and added to the case. Is the arithmetic
  what the model fails at, or the rule?

    uv venv /tmp/tv && uv pip install --python /tmp/tv/bin/python torch transformers huggingface_hub numpy
    /tmp/tv/bin/python scripts/torch_probes.py --model tino-distil --check
    /tmp/tv/bin/python scripts/torch_probes.py --model tino-distil          # about 15 minutes on 2 cores, bf16
    /tmp/tv/bin/python scripts/torch_probes.py --model tino-distil --summary
"""
import argparse
import copy
import datetime
import glob
import gzip
import importlib.util
import json
import math
import os
import random
import re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads; the xet host is often not allowed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def module(name):
    """tino/<name>.py without importing the package, whose other modules need MLX."""
    spec = importlib.util.spec_from_file_location(f"tino_{name}", f"{ROOT}/tino/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F, D = module("format"), module("data")


class Port:
    def __init__(self, repo, bf16):
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        path = snapshot_download(repo)
        meta = json.load(open(f"{path}/tino_config.json"))
        if meta.get("weights") != "adapter":
            raise SystemExit("only adapter checkpoints are ported")
        w = load_file(f"{path}/model.safetensors")
        base = snapshot_download(meta["base_model"], revision=meta["base_revision"], allow_patterns=["*.json", "*.safetensors", "*.txt"])
        self.net = AutoModel.from_pretrained(base, dtype=torch.float32, attn_implementation="sdpa")
        params = dict(self.net.named_parameters())
        for k in w:
            if k.endswith(".lora_a"):
                a, b = w[k].float(), w[k[:-1] + "b"].float()
                params[k[len("backbone."):-len(".lora_a")] + ".weight"].data += meta["lora"]["scale"] * (b.T @ a.T)
        self.net = self.net.to(torch.bfloat16 if bf16 else torch.float32).eval()
        self.head = {k[len("head."):]: v.float() for k, v in w.items() if k.startswith("head.")}
        self.tok = AutoTokenizer.from_pretrained(path)
        self.enc = F.Encoder(self.tok, meta.get("max_state", 384), meta.get("max_row", 1536))

    def predict(self, records, budget=4096):
        torch, h = self.torch, self.head
        rows, _ = D.build_rows(self.enc, records)
        out = [None] * len(rows)
        with torch.inference_mode():
            for idx in D.batches(rows, budget):
                ids = torch.full((len(idx), max(len(rows[i]["ids"]) for i in idx)), self.enc.pad_id)
                for b, i in enumerate(idx):
                    ids[b, : len(rows[i]["ids"])] = torch.tensor(rows[i]["ids"])
                H = self.net(input_ids=ids, use_cache=False).last_hidden_state.float()
                for b, i in enumerate(idx):
                    r = rows[i]
                    q = H[b, r["decide_idx"]] @ h["q.weight"].T + h["q.bias"]
                    k = H[b, r["opt_idx"]] @ h["k.weight"].T + h["k.bias"]
                    out[i] = {"logits": [round(float(x), 4) for x in k @ q / math.sqrt(q.numel())], "label": r["label"],
                              "src": r["src"], "rec_idx": r["rec_idx"], "qid": r["qid"], "keys": r["keys"]}
        return out


def with_days(rec, src):
    """The same record with the day count between its two dates written out as a last sentence."""
    case, when = rec["state"]["case"], {}
    for s in re.split(r"(?<=\d{4})\.\s*|(?<=[a-z])\.\s+", case):
        m = re.search(r"([A-Z][a-z]+ \d{1,2}, \d{4})", s)
        if m:
            when["end" if "received on" in s or "submitted on" in s else "start"] = datetime.datetime.strptime(m[1], "%B %d, %Y")
    n = (when["end"] - when["start"]).days
    count = f"{abs(n)} day{'' if abs(n) == 1 else 's'}"
    if src == "contrastive_deadline":
        fact = f"The report was received {count + ' after' if n > 0 else count + ' before' if n < 0 else 'on the day of'} the deadline."
    else:
        fact = f"The return request was submitted {count} after the purchase."
    out = copy.deepcopy(rec)
    out["state"]["case"] = f"{case} {fact}"
    return out


def run(port):
    out = {"days": [], "order": []}
    for suite, src in (("transfer-v4", "contrastive_deadline"), ("decision-v7", "contrastive_return_window")):
        for split in ("development", "test"):
            recs = [r for r in D.load_records(suite, split)[0] if any(q.get("src") == src for q in r["questions"].values())]
            out["days"].append({"src": src, "split": split, "base": port.predict(recs), "plus": port.predict([with_days(r, src) for r in recs])})
    rng = random.Random(0)
    for split in ("development", "test"):
        recs = [r for r in D.load_records("transfer-v4", split)[0] if all(q["type"] == "choice" for q in r["questions"].values())]
        orders = []
        for r in recs:
            keys = list(next(iter(r["questions"].values()))["criteria"])
            shuffled = [keys[:], keys[:]]
            for s in shuffled:
                rng.shuffle(s)
            orders.append([keys, keys[::-1], *shuffled])
        for o in range(4):
            new = copy.deepcopy(recs)
            for r, k in zip(new, orders):
                q = next(iter(r["questions"].values()))
                q["criteria"] = {key: q["criteria"][key] for key in k[o]}
            out["order"].append({"split": split, "order": o, "preds": port.predict(new)})
            print("order", split, o, flush=True)
    return out


def summary(out):
    def ok(ps):
        return np.array([np.argmax(p["logits"]) == p["label"] for p in ps], float)

    def interval(d, rng=np.random.default_rng(0)):
        b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1) * 100
        return [round(float(x), 1) for x in (100 * d.mean(), *np.percentile(b, [2.5, 97.5]))]

    res = {"days": {}, "order": {}}
    for src in ("contrastive_return_window", "contrastive_deadline"):
        a = np.concatenate([ok(d["base"]) for d in out["days"] if d["src"] == src])
        b = np.concatenate([ok(d["plus"]) for d in out["days"] if d["src"] == src])
        res["days"][src] = {"n": len(a), "as written": a.mean(), "with the day count": b.mean(), "difference": interval(b - a)}
        answers = [int(np.argmax(p["logits"])) for d in out["days"] if d["src"] == src for p in d["plus"]]
        res["days"][src]["answers with the day count"] = {str(k): answers.count(k) for k in sorted(set(answers))}
    for split in ("development", "test"):
        P = [d["preds"] for d in sorted((d for d in out["order"] if d["split"] == split), key=lambda d: d["order"])]
        probs = []
        for ps in P:
            row = []
            for p in ps:
                z = np.array(p["logits"])
                e = np.exp(z - z.max())
                row.append(dict(zip(p["keys"], e / e.sum())))
            probs.append(row)
        gold = [p["keys"][p["label"]] for p in P[0]]
        single = np.array([[max(r, key=r.get) == g for r, g in zip(row, gold)] for row in probs], float)
        mean = [{k: np.mean([row[i][k] for row in probs]) for k in probs[0][i]} for i in range(len(gold))]
        avg = np.array([max(r, key=r.get) == g for r, g in zip(mean, gold)], float)
        same = np.mean([len({max(row[i], key=row[i].get) for row in probs}) == 1 for i in range(len(gold))])
        res["order"][split] = {"n": len(gold), "accuracy by order": single.mean(1).tolist(), "average of four": avg.mean(),
                               "average - as written": interval(avg - single[0]), "average - mean single order": interval(avg - single.mean(0)),
                               "same answer in all four orders": same}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="released adapter model, for example tino-distil")
    ap.add_argument("--check", action="store_true", help="compare every seventh transfer-v4 test question with the Mac's logits, in fp32")
    ap.add_argument("--summary", action="store_true", help="summarize saved probe predictions without running the model")
    a = ap.parse_args()
    path = f"{ROOT}/docs/insights/probes-{a.model}.json.gz"
    if a.check:
        ref = f"{sorted(glob.glob(f'{ROOT}/runs/*[0-9]-{a.model}'))[0]}/predictions/transfer-v4--test.jsonl.gz"
        want = {(r["rec_idx"], r["qid"]): r["logits"] for r in map(json.loads, gzip.open(ref, "rt"))}
        recs = D.load_records("transfer-v4", "test")[0]
        got = Port(f"BrandeisPatrick/{a.model}", bf16=False).predict(recs[::7])
        d = [(np.abs(np.array(p["logits"]) - want[p["rec_idx"] * 7, p["qid"]]).max(),
              np.argmax(p["logits"]) != np.argmax(want[p["rec_idx"] * 7, p["qid"]])) for p in got]
        print(f"{len(d)} questions: largest logit difference {max(x[0] for x in d):.5f}, answers changed {sum(x[1] for x in d)}")
        return
    if not a.summary:
        out = run(Port(f"BrandeisPatrick/{a.model}", bf16=True))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with gzip.open(path, "wt") as f:
            json.dump(out, f)
    print(json.dumps(summary(json.load(gzip.open(path, "rt"))), indent=1, default=float))


if __name__ == "__main__":
    main()
