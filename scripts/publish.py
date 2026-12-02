"""Upload a finished run's checkpoint to a private Hugging Face repo with a model card built from its results,
then record the Hub revision in the run directory and push that to GitHub.

    uv run python scripts/publish.py --run runs/<run-id> [--repo BrandeisPatrick/tino-finetuned]

Rebuild the card of a model that is already on the Hub, leaving its weights and pinned revision alone:

    uv run python scripts/publish.py --run runs/<run-id> --card-only
    uv run python scripts/publish.py --run runs/<run-id> --dry-run <dir>     # write the card to <dir>, upload nothing

The usage example on a card and that model's own answer to it come from docs/card_examples.json.
"""
import argparse
import ast
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import HfApi

from tino.track import REPO_ROOT, git

KEV_06B = {"decision-v7/test": 0.808, "transfer-v4/test": 0.642, "transfer-v4/development": 0.620}
JEV = {"transfer-v4/development": 0.857}
GITHUB = "https://github.com/BrandeisPatrick/tino"
EXAMPLES = os.path.join(REPO_ROOT, "docs", "card_examples.json")
FAMILY = [
    ("tino-distil", "LoRA adapter, loss half on gold labels and half on a Qwen3-4B teacher; the default pick, because its raw probabilities are already calibrated"),
    ("tino-adapter", "LoRA adapter, gold labels"),
    ("tino-finetuned", "full fine-tune, gold labels"),
    ("tino-adapter-post", "LoRA adapter on the post-trained Qwen3-0.6B, gold labels"),
    ("tino-distil-a1", "LoRA adapter, teacher labels only"),
]
DEMO = '''{
    "state": "Customer message: I was charged twice for the same order. "
             "Please reverse one of the charges today.",
    "questions": {
        "topic": {"type": "choice", "instructions": "What is this message about?",
                  "criteria": {"billing": None, "shipping": None, "account": None, "technical": None}},
        "urgent": {"type": "noul", "instructions": "Does the customer ask for action today?"},
        "mood": {"type": "score", "instructions": "How satisfied is the customer?",
                 "criteria": ["very dissatisfied", "dissatisfied", "neutral", "satisfied", "very satisfied"]},
    },
}'''


def fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


METHOD = {
    "full_finetune": {
        "tag": "full-finetune",
        "intro": "This is the **full fine-tune** member of the tino family: every transformer layer of `{base}` is trained together with a pointer head; the token embeddings stay frozen.",
        "trainable": "all transformer layers + pointer head; embeddings frozen",
        "optimizer": "Adafactor (backbone, peak lr {backbone_lr}), AdamW (head, peak lr {head_lr})",
        "weights": "full fp32 weights (~{size})",
    },
    "distil": {
        "tag": "distillation",
        "intro": "This is the **distilled** member of the tino family: the same rank-{rank} LoRA student as `tino-adapter` on frozen `{base}`, trained with loss = {alpha} x KL to a teacher's option probabilities + {one_minus} x cross-entropy on gold labels. The teacher is `{teacher}`, a larger LLM shown each question as lettered multiple choice; its probabilities are softened with T = {t_temp:.2f}.{uncovered}",
        "intro_teacher_only": "This is the **teacher-only** member of the tino family: the same rank-{rank} LoRA student as `tino-adapter` on frozen `{base}`, trained on a teacher's option probabilities with no gold labels. The teacher is `{teacher}`, a larger LLM shown each question as lettered multiple choice; its probabilities are softened with T = {t_temp:.2f}.{uncovered}",
        "trainable": "LoRA rank {rank} (scale {scale}, dropout {dropout}) on q/k/v/o and gate/up/down in all layers + pointer head; base frozen",
        "optimizer": "AdamW (LoRA, peak lr {backbone_lr}, weight decay {weight_decay}), AdamW (head, peak lr {head_lr})",
        "weights": "adapter + head only (~{size}); the base loads from the Hub at its pinned revision",
    },
    "lora": {
        "tag": "lora",
        "intro": "This is the **adapter** member of the tino family: `{base}` stays frozen; only rank-{rank} LoRA adapters on every attention and MLP projection and a pointer head are trained.",
        "trainable": "LoRA rank {rank} (scale {scale}, dropout {dropout}) on q/k/v/o and gate/up/down in all layers + pointer head; base frozen",
        "optimizer": "AdamW (LoRA, peak lr {backbone_lr}, weight decay {weight_decay}), AdamW (head, peak lr {head_lr})",
        "weights": "adapter + head only (~{size}); the base loads from the Hub at its pinned revision",
    },
}


def recorded_example(name, revision):
    """-> (all recorded examples, this model's entry or None). The card's snippet must be the request that was run,
    and an entry counts only if it was recorded from the weights the card describes."""
    if not os.path.exists(EXAMPLES):
        return None, None
    ex = json.load(open(EXAMPLES))
    if ast.literal_eval(DEMO) != ex["demo_request"]:
        raise SystemExit("The usage example in scripts/publish.py differs from the request recorded in docs/card_examples.json.")
    entry = ex["models"].get(name)
    return ex, entry if entry and entry["revision"] == revision else None


# A run records its chip and memory, not the machine model. Patrick named the machine on December 2, 2026.
MACHINES = {("Apple M4", 16): "Mac mini"}


def hardware(prov):
    """-> (sentence for the intro, cell for the training table), from what the run recorded plus MACHINES."""
    env = (prov or {}).get("environment", {})
    chip, mem = env.get("chip"), env.get("memory_gb")
    if not chip or not mem:
        return "Trained with MLX.", "MLX"
    machine = MACHINES.get((chip, mem))
    if machine:
        return f"Trained with MLX on a {machine} ({chip}, {mem} GB of unified memory).", f"{machine}, {chip}, {mem} GB, MLX"
    return f"Trained with MLX on an {chip} with {mem} GB of unified memory.", f"{chip}, {mem} GB, MLX"


def family_table(name):
    rows = ["| Model | Recipe |", "|---|---|"]
    for n, recipe in FAMILY:
        link = f"[`{n}`](https://huggingface.co/BrandeisPatrick/{n})"
        rows.append(f"| {link + ' (this model)' if n == name else link} | {recipe} |")
    return "\n".join(rows)


def seed_note(cfg):
    """How this run sits among the finished seeds of its recipe, read from docs/results.json."""
    path = os.path.join(REPO_ROOT, "docs", "results.json")
    if not os.path.exists(path):
        return ""
    stem = lambda n: re.sub(r"-s\d+$", "", n)
    sib = [r for r in json.load(open(path))["runs"] if stem(r["name"]) == stem(cfg["name"]) and r.get("status") == "finished"
           and not r["smoke"] and not r.get("collapsed") and "decision-v7/test" in (r.get("metrics") or {})]
    if len(sib) < 2:
        return ""
    finals = [json.load(open(os.path.join(REPO_ROOT, r["dir"], "final.json")))["evals"] for r in sib]
    span = lambda s: "{:.3f} to {:.3f}".format(*(f([e[s]["raw"]["accuracy"] for e in finals]) for f in (min, max)))
    return (f"These weights are seed {cfg['seed']} of {len(sib)}. Across the seeds of this recipe, test accuracy ran from {span('decision-v7/test')} on "
            f"trained sources and from {span('transfer-v4/test')} on new sources, so a gap of a few points between two tino models can be seed noise.")


def show(out):
    """A decide() result as Python literal text: one block per question, scalar fields first, nested dicts on their own lines."""
    blocks = []
    for qid, a in out["answers"].items():
        head = f"    {qid!r}: {{"
        parts = [", ".join(f"{k!r}: {v!r}" for k, v in a.items() if not isinstance(v, dict))]
        parts += [f"{k!r}: {v!r}" for k, v in a.items() if isinstance(v, dict)]
        blocks.append(head + (",\n" + " " * len(head)).join(parts) + "}")
    text = "{'answers': {\n" + ",\n".join(blocks) + "},\n 'state_truncated': " + repr(out["state_truncated"]) + "}"
    assert ast.literal_eval(text) == out
    return text


def usage(repo, entry):
    out = ""
    if entry:
        out = (f"\nThis model's own output for that request, reformatted (recorded from these weights with MLX on a CPU; "
               f"the last digit can differ on a Mac):\n\n```python\n{show(entry['demo_output'])}\n```\n")
    return f"""```python
# git clone {GITHUB} && cd tino && uv sync
from tino.api import Decider

d = Decider.load("{repo}")
print(d.decide({DEMO}))
```
{out}
`choice` returns the top option with a probability per option, `noul` (Jev's name for yes/no) the probability of yes,
and `score` the expected level with a probability per level. `confidence` is 0 for a uniform guess and 1 for certainty.
Inference needs MLX, so an Apple silicon Mac."""


def limits(cfg, final, ex, entry):
    size = (re.search(r"(\d+(?:\.\d+)?B)", cfg["base_model"]) or [None, "small"])[1]
    out = [f"- A {size} model. Accuracy drops sharply on sources it never trained on; treat its probabilities there as advisory."]
    raw = final["evals"].get("transfer-v4/test", {}).get("raw", {})
    deadline = (raw.get("by_source") or {}).get("contrastive_deadline")
    probe = (entry or {}).get("probe_output", {}).get("answers", {}).get("returnable", {}).get("noul")
    if probe is not None and (probe > 0.5) != ex["probe_correct_answer"]:
        line = (f"- It does not do date arithmetic. Asked whether an order placed 40 days ago was still inside a 14-day return window, "
                f"it answered yes at {probe:.2f}.")
        if deadline:
            line += f" On the {deadline['n']} held-out deadline questions it scores {deadline['accuracy']:.2f}."
        out.append(line)
    elif deadline:
        out.append(f"- Rules over dates are weak: on the {deadline['n']} held-out deadline questions it scores {deadline['accuracy']:.2f}.")
    by_type = final["evals"].get("decision-v7/test", {}).get("raw", {}).get("by_type") or {}
    if "score" in by_type and "choice" in by_type:
        out.append(f"- Score questions are the weak spot: {by_type['score']['accuracy']:.2f} exact-level accuracy on trained sources, "
                   f"against {by_type['choice']['accuracy']:.2f} on choice questions.")
    out.append("- The training data is English.")
    return "\n".join(out)


def model_card(cfg, final, run_id, repo, size_mb=20.0, teacher=None, prov=None, revision=None):
    m = METHOD["distil" if cfg.get("distil") else cfg["method"]]
    lora = cfg.get("lora") or {}
    d = cfg.get("distil") or {}
    size = f"{size_mb / 1000:.1f} GB" if size_mb >= 1000 else f"{size_mb:.0f} MB"
    cov = (teacher or {}).get("coverage") or {}
    uncovered = (f" The {cov['without_teacher']:,} training questions the teacher could not label (more than 26 options) keep their gold labels."
                 if cov.get("without_teacher") else "")
    intro = m["intro_teacher_only"] if d.get("alpha") == 1.0 else m["intro"]
    if not cfg["base_model"].endswith("-Base"):
        intro += " This base is the post-trained Qwen3 (chat and thinking), not the base model the other tino models start from."
    kev_base = "the same base and data" if cfg["base_model"] == "Qwen/Qwen3-0.6B-Base" else "`Qwen/Qwen3-0.6B-Base` and the same data"
    params = final["trainable_params"] / 1e6
    hw_sentence, hw_cell = hardware(prov)
    fill = dict(uncovered=uncovered, base=cfg["base_model"], backbone_lr=cfg["backbone_lr"], head_lr=cfg["head_lr"], weight_decay=cfg.get("weight_decay"),
                rank=lora.get("rank"), scale=lora.get("scale"), dropout=lora.get("dropout"), size=size,
                teacher=(teacher or {}).get("teacher"), alpha=d.get("alpha"), one_minus=None if d.get("alpha") is None else round(1 - d["alpha"], 2),
                t_temp=(teacher or {}).get("temperature") or 0.0)
    rows = []
    for name, r in final["evals"].items():
        raw, cal = r["raw"], r["calibrated"]
        rows.append(f"| {name} | {raw['n']} | {fmt(raw['accuracy'])} | {fmt(raw['brier'])} | {fmt(raw['ece'])} | {fmt(cal['ece'])} | "
                    f"{fmt(raw['confident_error'])} | {fmt(KEV_06B.get(name))} | {fmt(JEV.get(name))} |")
    per_src = final["evals"].get("transfer-v4/test", {}).get("raw", {}).get("by_source", {})
    src_line = ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in per_src.items())
    gh = f"{GITHUB}/tree/main/runs/{run_id}"
    ex, entry = recorded_example(cfg["name"], revision)
    datasets = "[jaredpalmer/kev-suites, BrandeisPatrick/tino-teacher-labels]" if d else "[jaredpalmer/kev-suites]"
    return f"""---
license: apache-2.0
language: en
base_model: {cfg['base_model']}
base_model_relation: {'adapter' if lora else 'finetune'}
pipeline_tag: text-classification
library_name: mlx
tags: [decision-model, calibration, jev, typesafe, mlx, {m['tag']}]
datasets: {datasets}
---

# {cfg['name']}

A [Jev](https://openrouter.ai/blog/insights/what-is-jev/)-style **decision model**: a state plus typed questions (choice, score, yes/no) in, a probability distribution per
question out, in one forward pass with no generated text. {intro.format(**fill)} Weights: {m['weights'].format(**fill)}.

Part of [tino]({GITHUB}): train your own decision model on a Mac mini ([中文]({GITHUB}/blob/main/README_zh.md)).
{hw_sentence} Run record, config, logs, and provenance: [{run_id}]({gh}).

The released family:

{family_table(cfg['name'])}

## Usage

{usage(repo, entry)}

## Results

Accuracy and calibration on frozen [kev-suites](https://huggingface.co/datasets/jaredpalmer/kev-suites) splits
(revision `{final['evals'][next(iter(final['evals']))]['data']['revision'][:8]}`). Test splits were read once. ECE uses 15 bins;
"calibrated" divides logits by T = {final['temperature']:.2f}, fitted on the decision-v7 calibration split. Confident error is the
share of all answers that are wrong with top probability ≥ 0.9. Kev-0.6B is a LoRA adapter on {kev_base}
(numbers from its model card); Jev was run by Kev's authors on the development split only.

| Suite / split | Questions | Accuracy | Brier | ECE raw | ECE calibrated | Confident error | Kev-0.6B acc | Jev acc |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

decision-v7 = held-out examples from the ten training datasets ("trained sources"). transfer-v4 = datasets never trained
on ("new sources"). transfer-v9 adds MMLU-Pro, buried evidence, and unknowable records.

{seed_note(cfg)}

Per-source accuracy on transfer-v4 test: {src_line}.

## Training

| | |
|---|---|
| Base | `{cfg['base_model']}` @ `{cfg['base_revision'][:8]}` |
| Trainable | {f"{params:.0f}" if params >= 100 else f"{params:.1f}"}M parameters ({m['trainable'].format(**fill)}) |
| Data | decision-v7 train: {final.get('train_questions', '15,576')} questions, {cfg['epochs']} epochs |
| Optimizer | {m['optimizer'].format(**fill)}, warmup {cfg['warmup_frac']:.0%}, cosine to {cfg['min_lr_frac']:.0%} |
| Batching | length-bucketed, ≤ {cfg['token_budget']} padded tokens per step |
| Selection | best development accuracy, step {final['best_step']} |
| Hardware | {hw_cell}; {final['train_minutes']:.0f} minutes |

## Limits

{limits(cfg, final, ex, entry)}

Input layout, delimiter tokens and pointer head follow [Kev](https://github.com/jaredpalmer/kev) (Apache-2.0).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--card-only", action="store_true", help="rebuild the card of a published model and upload README.md alone")
    ap.add_argument("--dry-run", metavar="DIR", help="write the card to DIR/<name>.md and upload nothing")
    args = ap.parse_args()
    run_dir = os.path.join(REPO_ROOT, args.run) if not os.path.isabs(args.run) else args.run
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    final = json.load(open(os.path.join(run_dir, "final.json")))
    data = json.load(open(os.path.join(run_dir, "data.json")))
    prov = json.load(open(os.path.join(run_dir, "provenance.json")))
    final["train_questions"] = f"{data['train_questions']:,}"
    ck = json.load(open(os.path.join(run_dir, "checkpoint.json")))
    run_id = os.path.basename(run_dir.rstrip("/"))
    rel = os.path.relpath(run_dir, REPO_ROOT)
    api = HfApi()

    if args.card_only or args.dry_run:
        pub = ck.get("published")
        if not pub:
            raise SystemExit(f"{run_id} is not on the Hub yet; publish it first.")
        repo = args.repo or pub["repo"]
        files = api.model_info(repo, revision=pub["revision"], files_metadata=True).siblings
        size_mb = next(f.size for f in files if f.rfilename == "model.safetensors") / 1e6
        card = model_card(cfg, final, run_id, repo, size_mb, data.get("teacher"), prov, pub["revision"])
        if args.dry_run:
            os.makedirs(args.dry_run, exist_ok=True)
            open(os.path.join(args.dry_run, f"{cfg['name']}.md"), "w").write(card)
            print(f"[publish] card written to {os.path.join(args.dry_run, cfg['name'] + '.md')}; nothing uploaded")
            return
        info = api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, commit_message=f"Model card rebuilt from run {run_id}")
        pub["card_revision"] = info.oid   # pub["revision"] still pins the weights that produced the run's numbers
        json.dump(ck, open(os.path.join(run_dir, "checkpoint.json"), "w"), indent=1)
        git("add", rel)
        git("commit", "-m", f"run {run_id}: model card rebuilt, {repo}@{info.oid[:8]}", "--", rel)
        git("push", "-q", "origin", "HEAD")
        print(f"[publish] card {repo}@{info.oid}")
        return

    local = os.path.join(REPO_ROOT, ck["local_dir"])
    repo = args.repo or f"BrandeisPatrick/{cfg['name']}"
    size_mb = os.path.getsize(os.path.join(local, "model.safetensors")) / 1e6
    open(os.path.join(local, "README.md"), "w").write(model_card(cfg, final, run_id, repo, size_mb, data.get("teacher"), prov))
    json.dump(final, open(os.path.join(local, "results.json"), "w"), indent=1)
    api.create_repo(repo, private=True, exist_ok=True)
    info = api.upload_folder(repo_id=repo, folder_path=local, commit_message=f"{cfg['name']} from run {run_id}")
    rev = info.oid
    ck["published"] = {"repo": repo, "revision": rev, "url": f"https://huggingface.co/{repo}/tree/{rev}"}
    json.dump(ck, open(os.path.join(run_dir, "checkpoint.json"), "w"), indent=1)
    git("add", rel)
    git("commit", "-m", f"run {run_id}: published to {repo}@{rev[:8]}", "--", rel)
    git("push", "-q", "origin", "HEAD")
    print(f"[publish] {repo}@{rev}")


if __name__ == "__main__":
    main()
