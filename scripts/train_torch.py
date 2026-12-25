"""Train a tino adapter on a Linux CPU with PyTorch: the recipe of scripts/train.py, which needs MLX on a Mac.

Same configs, rows, batches, step count, losses, selection rule, calibration, final evaluations and run record. The parts
where PyTorch's defaults differ from MLX's are written out here to match MLX: AdamW without bias correction, the
learning rate read before the step count advances (so the first step has rate 0), uniform initialisation of the LoRA A
matrices and of the head with its biases, LoRA arithmetic in fp32 over a bf16 base, and clipping by the global norm.
Random draws differ between the two frameworks, so a run here is another seed of the recipe, not a copy of a Mac run.

Set torch_grad_checkpoint=true to train as the Mac did. There every layer is recomputed in the backward pass, and MLX draws
new dropout masks for it, so the gradients use other masks than the loss. The recomputation here does the same, 30% slower.
Without it the masks are the same in both, which is standard dropout.

Set mlx_start=true to begin from the weights the Mac draws for the same seed: MLX's generator gives the same numbers on
both machines. The question order already depends on the seed alone, so such a run differs from the Mac's run of that seed
only in its dropout masks and in rounding. Without it PyTorch draws the starting weights, which makes it another seed.
mask_seed=N draws other dropout masks and leaves everything else of the run as it was.
A run whose scores stop separating the options (a collapse) ends at its next evaluation, with exit code 4.

`--check` tests the optimizer, the schedule and the loss against MLX; scripts/check_torch.py tests the whole model.

Checkpoints use the same format, so tino/api.py loads them on the Mac. The training state is saved every
`--save-every` steps to checkpoints/<run id>/state.pt; `--resume <run id>` continues from it. scripts/cloud_queue.py runs
a list of jobs this way, in legs.

    uv sync --frozen --group cloud
    uv run --no-sync python scripts/train_torch.py --config configs/tino-adapter.json --set dtype=bfloat16 name=... [--smoke]
    uv run --no-sync python scripts/train_torch.py --resume <run id>
"""
import argparse
import ctypes
import json
import math
import os
import random
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads; the xet host is not on the allow list
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ["TZ"] = "America/New_York"  # run ids are in the Mac's local time; this machine's clock is UTC
time.tzset()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF
from torch.utils.checkpoint import checkpoint

from tino.data import batches, build_rows, load_records
from tino.format import Encoder
from tino.metrics import fit_temperature, summarize
from tino.track import REPO_ROOT, Run

LORA_KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]  # tino/model.py, whose import needs MLX


class MemoryAbort(RuntimeError):
    pass


def release_memory():
    """Return the freed memory that the allocator keeps to the system: jemalloc's when it is preloaded, else glibc's."""
    lib = ctypes.CDLL(None)
    if hasattr(lib, "mallctl"):
        return lib.mallctl(b"arena.4096.purge", None, None, None, ctypes.c_size_t(0))  # 4096: every arena
    return lib.malloc_trim(0)


class MemoryGuard:
    """The free-memory limits of tino/guard.py, read from /proc/meminfo. There is no swap here to watch. Ten points above
    the pause level this process first hands back the memory it has freed but still holds: waiting cannot free that."""

    def __init__(self, pause_free_pct=25, abort_free_pct=12, max_pause_min=30, **_):
        self.pause, self.abort, self.max_pause = pause_free_pct, abort_free_pct, max_pause_min * 60
        self.paused, self.released = 0.0, 0

    @staticmethod
    def free_pct():
        m = dict(line.split(":") for line in open("/proc/meminfo"))
        return 100 * int(m["MemAvailable"].split()[0]) / int(m["MemTotal"].split()[0])

    def snapshot(self):
        rss = next(int(x.split()[1]) for x in open("/proc/self/status") if x.startswith("VmRSS"))
        return {"free_pct": round(self.free_pct(), 1), "rss_gb": round(rss / 2**20, 2), "paused_sec": round(self.paused), "released": self.released}

    def check(self):
        f = self.free_pct()
        if f < self.pause + 10:
            release_memory()
            self.released += 1
            f = self.free_pct()
        if f < self.abort:
            raise MemoryAbort(f"free memory at {f:.0f}% (abort below {self.abort}%)")
        if f < self.pause:
            print(f"[guard] {f:.0f}% free, pausing", flush=True)
        while f < self.pause:
            if self.paused > self.max_pause:
                raise MemoryAbort(f"paused for more than {self.max_pause / 60:.0f} min waiting for memory")
            time.sleep(10)
            self.paused += 10
            f = self.free_pct()
            if f < self.abort:
                raise MemoryAbort(f"free memory fell to {f:.0f}% while paused")


def uniform(shape, fan_in):
    s = 1 / math.sqrt(fan_in)
    return nn.Parameter(torch.empty(shape).uniform_(-s, s))


MASKS = np.random.Generator(np.random.SFC64(0))  # seeded in main(); torch's own dropout took a third of each step on this CPU


def drop_mask(shape, p):
    """True where dropout zeroes an element, with probability round(65536 p) / 65536."""
    n = math.prod(shape)
    raw = MASKS.bit_generator.random_raw((n + 3) // 4).view(np.int16)[:n]
    return torch.from_numpy(raw).view(shape) < round(65536 * p) - 32768


class LoRA(nn.Module):
    """mlx_lm's LoRALinear: y = W x + scale * (dropout(x) A) B, the second term in fp32."""

    def __init__(self, linear, rank, scale, dropout):
        super().__init__()
        self.linear, self.scale, self.p = linear, scale, dropout
        self.lora_a = uniform((linear.in_features, rank), linear.in_features)
        self.lora_b = nn.Parameter(torch.zeros(rank, linear.out_features))

    def forward(self, x):
        inp, scale = x.float(), self.scale
        if self.training and self.p:
            inp, scale = inp.masked_fill(drop_mask(x.shape, self.p), 0.0), scale / (1 - self.p)
        return self.linear(x) + ((inp @ self.lora_a) @ (scale * self.lora_b)).to(x.dtype)


class DecisionModel(nn.Module):
    """tino/model.py: decoder backbone, then score(option) = <W_k h(</OPT>), W_q h(<DECIDE>)> / sqrt(dp)."""

    def __init__(self, backbone, hidden, dp, lora, grad_checkpoint=False):
        super().__init__()
        self.backbone, self.scale, self.grad_checkpoint = backbone, 1 / math.sqrt(dp), grad_checkpoint
        backbone.requires_grad_(False)
        for layer in backbone.layers:
            for key in lora.get("keys", LORA_KEYS):
                parent, name = key.split(".")
                part = getattr(layer, parent)
                setattr(part, name, LoRA(getattr(part, name), lora["rank"], lora["scale"], lora.get("dropout", 0.0)))
            if grad_checkpoint:
                layer.forward = self._checkpointed(layer.forward)
        self.head = nn.ParameterDict({k: v for n in "qk" for k, v in
                                      ((f"{n}_weight", uniform((dp, hidden), hidden)), (f"{n}_bias", uniform((dp,), hidden)))})

    def _checkpointed(self, forward):
        def fn(*a, **k):
            return checkpoint(forward, *a, use_reentrant=False, **k) if self.training else forward(*a, **k)
        return fn

    def forward(self, ids, dec, opt, mask):
        h = self.backbone(input_ids=ids, use_cache=False).last_hidden_state
        rows = torch.arange(len(ids))
        q = tF.linear(h[rows, dec].float(), self.head["q_weight"], self.head["q_bias"])
        k = tF.linear(h[rows[:, None], opt].float(), self.head["k_weight"], self.head["k_bias"])
        return ((k @ q[..., None]).squeeze(-1) * self.scale).masked_fill(~mask, -1e9)

    def trainable(self):
        """name -> parameter, under the names the MLX checkpoints use."""
        return {n.replace("head.q_", "head.q.").replace("head.k_", "head.k."): p for n, p in self.named_parameters() if p.requires_grad}


def collate(batch, pad):
    B, L, K = len(batch), max(len(r["ids"]) for r in batch), max(len(r["opt_idx"]) for r in batch)
    ids, opt, mask = np.full((B, L), pad), np.zeros((B, K), int), np.zeros((B, K), bool)
    for b, r in enumerate(batch):
        ids[b, : len(r["ids"])] = r["ids"]
        opt[b, : len(r["opt_idx"])] = r["opt_idx"]
        mask[b, : len(r["opt_idx"])] = True
    return (*map(torch.from_numpy, (ids, np.array([r["decide_idx"] for r in batch]), opt, mask)), torch.tensor([r["label"] for r in batch]))


def make_loss(alpha=None, brier_weight=0.0):
    """Summed over the batch: cross-entropy (plus Brier), or alpha * KL(teacher) + (1 - alpha) * cross-entropy."""
    def fn(z, labels, batch):
        logp = z.log_softmax(-1)
        ce = -logp.gather(1, labels[:, None]).squeeze(1)
        if alpha is not None:
            P, has = np.zeros(z.shape, np.float32), np.zeros(len(batch), np.float32)
            for b, r in enumerate(batch):
                if r.get("teacher_p") is not None:
                    P[b, : len(r["teacher_p"])], has[b] = r["teacher_p"], 1
            P, has = torch.from_numpy(P), torch.from_numpy(has)
            kl = (P * (P.where(P > 0, torch.ones(())).log() - logp)).sum(-1)
            return (has * (alpha * kl + (1 - alpha) * ce) + (1 - has) * ce).sum()
        if brier_weight:
            ce = ce + brier_weight * ((logp.exp() - tF.one_hot(labels, z.shape[1])) ** 2).sum(-1)
        return ce.sum()
    return fn


def schedule(peak, warm, total, min_frac):
    """MLX's linear warm-up joined to a cosine decay."""
    decay, end = max(1, total - warm), peak * min_frac

    def lr(step):
        if step < warm:
            return peak * step / warm
        return end + 0.5 * (1 + math.cos(math.pi / decay * min(step - warm, decay))) * (peak - end)
    return lr


class AdamW:
    """mlx.optimizers.AdamW with its default bias_correction=False. groups: (names, schedule, weight decay)."""

    def __init__(self, params, groups):
        self.params, self.groups, self.step_count = params, groups, 0
        self.m = {n: torch.zeros_like(p) for n, p in params.items()}
        self.v = {n: torch.zeros_like(p) for n, p in params.items()}

    @torch.no_grad()
    def step(self):
        for names, lr_at, wd in self.groups:
            lr = lr_at(self.step_count)
            P, G = [self.params[n] for n in names], [self.params[n].grad for n in names]
            M, V = [self.m[n] for n in names], [self.v[n] for n in names]
            torch._foreach_mul_(P, 1 - lr * wd)
            torch._foreach_mul_(M, 0.9)
            torch._foreach_add_(M, G, alpha=0.1)
            torch._foreach_mul_(V, 0.999)
            torch._foreach_addcmul_(V, G, G, value=0.001)
            D = torch._foreach_sqrt(V)
            torch._foreach_add_(D, 1e-8)
            torch._foreach_addcdiv_(P, M, D, value=-lr)
        self.step_count += 1


@torch.no_grad()
def clip(grads, max_norm):
    norm = torch.sqrt(sum(g.square().sum() for g in grads))
    torch._foreach_mul_(grads, min(max_norm / (norm.item() + 1e-6), 1.0))
    return norm.item()


def predict(model, rows, pad, budget, guard):
    model.eval()
    out, t0 = [None] * len(rows), time.time()
    with torch.inference_mode():
        for idx in batches(rows, budget):
            guard.check()
            z = model(*collate([rows[i] for i in idx], pad)[:4]).numpy()
            for j, i in enumerate(idx):
                r = rows[i]
                out[i] = {"logits": z[j, : len(r["opt_idx"])].tolist(), **{k: r[k] for k in ("label", "src", "qtype", "rec_idx", "qid")}}
    model.train()
    return out, (time.time() - t0) / max(1, len(rows))


def collapsed(preds, nll):
    """True when the scores no longer separate the options: the log-loss is that of guessing them all equally."""
    return abs(nll - np.mean([math.log(len(p["logits"])) for p in preds])) < 0.005


def load_model(cfg):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    path = snapshot_download(cfg["base_model"], revision=cfg["base_revision"], allow_patterns=["*.json", "*.safetensors", "*.txt"])
    backbone = AutoModel.from_pretrained(path, dtype=getattr(torch, cfg["dtype"]), attn_implementation="sdpa")
    model = DecisionModel(backbone, backbone.config.hidden_size, cfg["pointer_dim"], cfg["lora"], cfg.get("torch_grad_checkpoint", False))
    return model, AutoTokenizer.from_pretrained(path), json.load(open(f"{path}/config.json"))


def mlx_start(cfg, out_dir):
    """Write the LoRA and head weights that scripts/train.py starts from with this seed. The backbone is never read."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from tino.model import apply_lora, load_base
    mx.random.seed(cfg["seed"])
    model = apply_lora(load_base(cfg["base_model"], cfg["base_revision"], cfg["pointer_dim"])[0], cfg["lora"])
    mx.save_safetensors(f"{out_dir}/model.safetensors", dict(tree_flatten(model.trainable_parameters())))


def save_checkpoint(model, out_dir, tok, base_config, meta):
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    save_file({n: p.detach().contiguous().clone() for n, p in model.trainable().items()}, f"{out_dir}/model.safetensors")
    json.dump(base_config, open(f"{out_dir}/config.json", "w"), indent=1)
    json.dump(meta, open(f"{out_dir}/tino_config.json", "w"), indent=1)
    tok.save_pretrained(out_dir)


def load_weights(model, ckpt_dir):
    from safetensors.torch import load_file
    w, mine = load_file(f"{ckpt_dir}/model.safetensors"), model.trainable()
    if set(w) != set(mine):
        raise ValueError(f"checkpoint and model differ in {sorted(set(w) ^ set(mine))[:4]}")
    with torch.no_grad():
        for n, p in mine.items():
            p.copy_(w[n])


def write_predictions(run_dir, name, preds):
    import gzip
    os.makedirs(f"{run_dir}/predictions", exist_ok=True)
    with gzip.open(f"{run_dir}/predictions/{name.replace('/', '--')}.jsonl.gz", "wt") as f:
        for p in preds:
            f.write(json.dumps({k: p[k] for k in ("rec_idx", "qid", "src", "qtype", "label")} |
                               {"logits": [round(float(x), 4) for x in p["logits"]]}) + "\n")


def check():
    """Optimizer, schedule, clipping, loss gradients and dropout rate, against MLX where it applies, on random numbers."""
    import mlx.core as mx
    import mlx.optimizers as optim

    from tino.distil import distil_loss
    rng = np.random.default_rng(0)
    warm, total, peak = 7, 60, 1e-2
    lr = schedule(peak, warm, total, 0.1)
    ref = optim.join_schedules([optim.linear_schedule(0.0, peak, warm), optim.cosine_decay(peak, total - warm, peak * 0.1)], [warm])
    print("schedule: largest difference", max(abs(lr(s) - float(ref(mx.array(s)))) for s in range(total + 3)))
    w0 = {"backbone.a": rng.normal(size=(5, 3)).astype(np.float32), "head.b": rng.normal(size=4).astype(np.float32)}
    mine = {k: nn.Parameter(torch.tensor(v)) for k, v in w0.items()}
    opt = AdamW(mine, [(["head.b"], lambda s: 2 * lr(s), 0.0), (["backbone.a"], lr, 0.01)])
    theirs = {"backbone": {"a": mx.array(w0["backbone.a"])}, "head": {"b": mx.array(w0["head.b"])}}
    double = optim.join_schedules([optim.linear_schedule(0.0, 2 * peak, warm), optim.cosine_decay(2 * peak, total - warm, 2 * peak * 0.1)], [warm])
    mopt = optim.MultiOptimizer([optim.AdamW(learning_rate=double, weight_decay=0.0), optim.AdamW(learning_rate=ref, weight_decay=0.01)],
                                [lambda path, _: path.startswith("head")])
    for _ in range(total):
        g = {k: rng.normal(size=v.shape).astype(np.float32) * 3 for k, v in w0.items()}
        for k, p in mine.items():
            p.grad = torch.tensor(g[k])
        n1 = clip([p.grad for p in mine.values()], 1.0)
        mg, n2 = optim.clip_grad_norm({"backbone": {"a": mx.array(g["backbone.a"])}, "head": {"b": mx.array(g["head.b"])}}, 1.0)
        opt.step()
        theirs = mopt.apply_gradients(mg, theirs)
        assert abs(n1 - n2.item()) < 1e-4
    print("AdamW after 60 steps: largest difference", max(np.abs(mine["backbone.a"].detach().numpy() - np.array(theirs["backbone"]["a"])).max(),
                                                          np.abs(mine["head.b"].detach().numpy() - np.array(theirs["head"]["b"])).max()))
    z, y = rng.normal(size=(6, 4)).astype(np.float32), rng.integers(0, 3, 6)
    z[:3, 3] = -1e9
    P = rng.dirichlet(np.ones(4), 6).astype(np.float32)
    P[:3] = np.c_[P[:3, :3] / P[:3, :3].sum(1, keepdims=True), np.zeros(3)]
    batch = [{"teacher_p": None if i == 5 else P[i, : 3 if i < 3 else 4]} for i in range(6)]
    has = np.array([1, 1, 1, 1, 1, 0], np.float32)
    tz = torch.tensor(z, requires_grad=True)
    make_loss(alpha=0.5)(tz, torch.tensor(y), batch).backward()
    fn = mx.grad(lambda a: distil_loss(a, mx.array(y), mx.array(P * has[:, None]), mx.array(has), 0.5).sum())
    print("dropout rate for p = 0.05:", round(drop_mask((4000, 4000), 0.05).float().mean().item(), 5))
    print("distillation loss gradient: largest difference", np.abs(tz.grad.numpy() - np.array(fn(mx.array(z)))).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--resume", metavar="RUN_ID")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, few steps: checks the whole pipeline")
    ap.add_argument("--check", action="store_true", help="compare optimizer, schedule and loss with MLX, then stop")
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--stop-after", type=int, help="save the state and stop at this step (to test --resume)")
    ap.add_argument("--max-minutes", type=float, help="save the state and stop training after this long, with exit code 75")
    ap.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. --set seed=1 dtype=bfloat16")
    args = ap.parse_args()
    if args.check:
        return check()
    started = time.time()

    if args.resume:
        ckpt_root = os.path.join(REPO_ROOT, "checkpoints", args.resume)
        state = torch.load(f"{ckpt_root}/state.pt", weights_only=False)
        run = Run.reopen(args.resume, sync=not args.no_sync)
        cfg = json.load(open(f"{run.dir}/config.json"))
        smoke = cfg["smoke"]
    else:
        state, cfg, smoke = None, json.load(open(args.config)), args.smoke
        for kv in args.set:
            k, v = kv.split("=", 1)
            try:
                cfg[k] = json.loads(v)
            except json.JSONDecodeError:
                cfg[k] = v
        if cfg["method"] != "lora":
            raise SystemExit("only adapter recipes are ported")
        cfg["trainer"] = "torch"
        run = Run(cfg["name"] + ("-smoke" if smoke else ""), cfg | {"smoke": smoke}, allow_dirty=smoke, sync=not args.no_sync)
        ckpt_root = os.path.join(REPO_ROOT, "checkpoints", run.id)
        os.makedirs(ckpt_root, exist_ok=True)
    print(f"[run] {run.id}{' (resumed)' if state else ''}", flush=True)
    torch.manual_seed(cfg["seed"])
    MASKS.bit_generator.state = np.random.SFC64(cfg.get("mask_seed", cfg["seed"])).state
    guard = MemoryGuard(**cfg.get("guard", {}))
    model, tok, base_config = load_model(cfg)
    if cfg.get("mlx_start") and not state:
        with tempfile.TemporaryDirectory() as d:
            mlx_start(cfg, d)
            load_weights(model, d)
    params = model.trainable()
    enc = Encoder(tok, cfg["max_state"], cfg["max_row"])

    prov = {}
    recs, prov["train"] = load_records(cfg["train_suite"], "train")
    train_rows, prov["train"]["skipped"] = build_rows(enc, recs, cfg["train_suite"])
    recs, prov["dev"] = load_records(cfg["dev_suite"], "development")
    dev_rows, _ = build_rows(enc, recs, cfg["dev_suite"])
    dcfg = cfg.get("distil")
    if dcfg:
        from tino.distil import attach, load_teacher_labels
        labels, man = load_teacher_labels(dcfg["labels_repo"], dcfg["labels_prefix"], dcfg["labels_revision"], cfg["train_suite"], "train")
        t_temp = man["temperature"] if dcfg.get("teacher_temperature", "manifest") == "manifest" else float(dcfg["teacher_temperature"])
        prov["teacher"] = {"repo": dcfg["labels_repo"], "prefix": dcfg["labels_prefix"], "revision": dcfg["labels_revision"], "teacher": man["teacher"],
                           "teacher_revision": man["teacher_revision"], "prompt_sha": man["prompt_sha"], "temperature": t_temp,
                           "alpha": dcfg["alpha"], "coverage": attach(train_rows, labels, t_temp)}
    if cfg.get("train_limit"):
        pick = sorted(random.Random(cfg.get("subset_seed", 0)).sample(range(len(train_rows)), min(cfg["train_limit"], len(train_rows))))
        train_rows = [train_rows[i] for i in pick]
    if smoke:
        train_rows, dev_rows = train_rows[:: max(1, len(train_rows) // 240)][:240], dev_rows[:: max(1, len(dev_rows) // 120)][:120]
    n_tok = sum(len(r["ids"]) for r in train_rows)
    epochs = 1 if smoke else cfg["epochs"]
    todo = [(e, b) for e in range(epochs) for b in batches(train_rows, cfg["token_budget"], shuffle=True, seed=cfg["seed"] * 1000 + e)]
    if cfg["accum_microbatches"] != 1:
        raise SystemExit("gradient accumulation is not ported")
    total = len(todo)
    warm = max(1, int(cfg["warmup_frac"] * total))
    head = [n for n in params if n.startswith("head")]
    opt = AdamW(params, [(head, schedule(cfg["head_lr"], warm, total, cfg["min_lr_frac"]), cfg.get("head_weight_decay", 0.0)),
                         ([n for n in params if n not in head], schedule(cfg["backbone_lr"], warm, total, cfg["min_lr_frac"]), cfg["weight_decay"])])
    trainable = sum(p.numel() for p in params.values())
    print(f"[data] train {len(train_rows)} questions / {n_tok:,} tokens; dev {len(dev_rows)}\n[model] trainable {trainable / 1e6:.1f}M; {total} steps", flush=True)

    loss_fn = make_loss(dcfg["alpha"] if dcfg else None, cfg.get("brier_weight", 0.0))
    eval_every = max(1, total // (cfg["evals_per_epoch"] * epochs)) if not smoke else max(1, total // 2)
    meta = {"name": cfg["name"], "method": "lora", "base_model": cfg["base_model"], "base_revision": cfg["base_revision"],
            "pointer_dim": cfg["pointer_dim"], "max_state": cfg["max_state"], "max_row": cfg["max_row"], "run_id": run.id,
            "temperature": 1.0, "weights": "adapter", "lora": cfg["lora"], "base_dtype": cfg["dtype"]}
    window = lambda: {"loss": 0.0, "correct": 0, "rows": 0, "tokens": 0, "sec": 0.0}
    step, elapsed, best, win = 0, 0.0, {"accuracy": -1}, window()
    if state:
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(state["params"][n])
        opt.m, opt.v, opt.step_count = state["m"], state["v"], state["step"]
        step, elapsed, best, win = state["step"], state["elapsed"], state["best"], state["win"]
        MASKS.bit_generator.state = state["rng"]
        run.trim(step)
        print(f"[resume] step {step}/{total}, best dev {best['accuracy']:.4f}", flush=True)
    else:
        run.write("data.json", prov | {"train_questions": len(train_rows), "train_tokens": n_tok, "dev_questions": len(dev_rows)})

    def save_state():
        torch.save({"step": step, "elapsed": elapsed, "best": best, "win": win, "rng": MASKS.bit_generator.state, "m": opt.m, "v": opt.v,
                    "params": {n: p.detach() for n, p in params.items()}}, f"{ckpt_root}/state.tmp")
        os.replace(f"{ckpt_root}/state.tmp", f"{ckpt_root}/state.pt")

    if not state:
        save_state()
    first = step
    model.train()
    try:
        for e, idx in todo[step:]:
            t = time.time()
            guard.check()
            batch = [train_rows[i] for i in idx]
            *inputs, labels = collate(batch, enc.pad_id)
            z = model(*inputs)
            loss = loss_fn(z, labels, batch)
            for p in params.values():
                p.grad = None
            (loss / len(batch)).backward()
            gnorm = clip([p.grad for p in params.values()], cfg["grad_clip"])
            lr_used = opt.groups[1][1](opt.step_count)
            opt.step()
            step += 1
            dt = time.time() - t
            elapsed += dt
            for k, v in (("loss", loss.item()), ("correct", (z.argmax(-1) == labels).sum().item()), ("rows", len(batch)),
                         ("tokens", sum(len(r["ids"]) for r in batch)), ("sec", dt)):
                win[k] += v
            if step % cfg["log_every"] == 0 or step == total:
                rec = {"step": step, "epoch": e, "loss": win["loss"] / win["rows"], "accuracy": win["correct"] / win["rows"], "grad_norm": gnorm,
                       "lr_backbone": lr_used, "tokens_per_sec": win["tokens"] / win["sec"], "questions_per_sec": win["rows"] / win["sec"],
                       "elapsed_min": elapsed / 60}
                run.log("train_log.jsonl", rec, step)
                run.log("resources.jsonl", {"step": step} | guard.snapshot(), step)
                print(f"[train] step {step}/{total} loss {rec['loss']:.4f} acc {rec['accuracy']:.3f} {rec['tokens_per_sec']:.0f} tok/s "
                      f"free {guard.free_pct():.0f}% eta {elapsed / step * (total - step) / 60:.0f}m", flush=True)
                win = window()
            if step % eval_every == 0 or step == total:
                t = time.time()
                preds, sec = predict(model, dev_rows, enc.pad_id, cfg["eval_token_budget"], guard)
                elapsed += time.time() - t
                m = summarize(preds) | {"sec_per_question": sec, "step": step, "epoch": e}
                m["best"] = m["accuracy"] > best["accuracy"]
                run.log("evals.jsonl", {k: v for k, v in m.items() if k != "by_type"}, step)
                print(f"[eval] step {step} dev acc {m['accuracy']:.4f} nll {m['nll']:.4f} ece {m['ece']:.4f}{' (best)' if m['best'] else ''}", flush=True)
                if m["best"]:
                    best = {"accuracy": m["accuracy"], "step": step}
                    save_checkpoint(model, f"{ckpt_root}/best", tok, base_config, meta | {"step": step})
                save_state()
                run.sync(f"step {step}, dev acc {m['accuracy']:.4f}")
                if not smoke and collapsed(preds, m["nll"]):
                    os.replace(f"{ckpt_root}/state.pt", f"{ckpt_root}/state.collapsed.pt")
                    run.write("aborted.json", {"reason": f"collapsed: development log-loss {m['nll']:.4f} is that of a uniform guess", "step": step,
                                               "best_dev_accuracy": best["accuracy"]})
                    run.sync(f"stopped at step {step}: collapsed")
                    print("[stop] collapsed", flush=True)
                    sys.exit(4)
            elif step % args.save_every == 0:
                save_state()
            if step < total and (step == args.stop_after or args.max_minutes and time.time() - started > 60 * args.max_minutes):
                save_state()
                print(f"[stop] state saved at step {step}/{total}", flush=True)
                sys.exit(75)
    except MemoryAbort as err:
        if step >= first + 2 * args.save_every:  # memory this process built up: a fresh one continues from the last saved state
            print(f"[guard] {err} at step {step}/{total}; to be restarted", flush=True)
            run.log("restarts.jsonl", {"step": step, "reason": str(err)} | guard.snapshot())
            sys.exit(75)
        run.write("aborted.json", {"reason": str(err), "step": step, "resources": guard.snapshot(), "best_dev_accuracy": best["accuracy"]})
        run.sync(f"aborted by memory guard at step {step}: {err}")
        sys.exit(3)

    load_weights(model, f"{ckpt_root}/best")
    suite, split = cfg["calibration"]
    recs, cal_prov = load_records(suite, split)
    rows, _ = build_rows(enc, recs, suite)
    T = fit_temperature(predict(model, rows[:100] if smoke else rows, enc.pad_id, cfg["eval_token_budget"], guard)[0])
    final = {"run_id": run.id, "best_step": best["step"], "temperature": T, "calibration_data": cal_prov,
             "train_minutes": elapsed / 60, "trainable_params": trainable, "evals": {}}
    for suite, split in cfg["final_evals"]:
        recs, p = load_records(suite, split)
        rows, skipped = build_rows(enc, recs, suite)
        preds, sec = predict(model, rows[:100] if smoke else rows, enc.pad_id, cfg["eval_token_budget"], guard)
        write_predictions(run.dir, f"{suite}/{split}", preds)
        r = final["evals"][f"{suite}/{split}"] = {"raw": summarize(preds), "calibrated": summarize(preds, T), "sec_per_question": sec,
                                                  "data": p | {"skipped": skipped}}
        print(f"[final] {suite}/{split}: acc {r['raw']['accuracy']:.4f} ece raw {r['raw']['ece']:.4f} / T={T:.2f} {r['calibrated']['ece']:.4f}", flush=True)
    run.write("final.json", final)
    save_checkpoint(model, f"{ckpt_root}/publish", tok, base_config, meta | {"step": best["step"], "temperature": T})
    run.write("checkpoint.json", {"local_dir": os.path.relpath(f"{ckpt_root}/publish", REPO_ROOT), "published": None})
    run.sync("final evaluation")
    os.remove(f"{ckpt_root}/state.pt")
    print(f"[done] {run.id} -> {ckpt_root}/publish", flush=True)


if __name__ == "__main__":
    main()
