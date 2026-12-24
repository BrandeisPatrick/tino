"""Does scripts/train_torch.py do what the Mac's MLX code does? The gradients of one training batch, and a full test set.

Both sides load the released `tino-adapter` weights and take the same real training questions, of different lengths, so
padding is tested too. Dropout is off for the comparison, because the two frameworks draw different masks. The two sides
run one after the other in processes of their own, to keep memory low. A third part shows how dropout behaves under
gradient checkpointing in MLX, which the Mac runs used. `--score` instead scores released Mac models on every transfer-v4
test question in bf16 and compares with the logits the Mac recorded. `--long` takes five whole training batches of up to
882 tokens and compares PyTorch with itself: plain attention in fp32 against the fast attention, bf16 and checkpointing.

    uv run --no-sync python scripts/check_torch.py [--rows 3]     # about 3 minutes
    uv run --no-sync python scripts/check_torch.py --score         # about 3 minutes
    uv run --no-sync python scripts/check_torch.py --long          # about 3 minutes
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, f"{ROOT}/scripts"]
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
REPO = "BrandeisPatrick/tino-adapter"


def rows(tok, n, longest):
    from tino.data import build_rows, load_records
    from tino.format import Encoder
    enc = Encoder(tok, 3072, 4096)
    recs, _ = load_records("decision-v7", "train")
    every = sorted((r for r in build_rows(enc, recs[::40], "decision-v7")[0] if len(r["ids"]) <= longest), key=lambda r: len(r["ids"]))
    pick = [every[i * (len(every) - 1) // (n - 1)] for i in range(n)]
    # the next option as the label: the model knows these questions, and with the right label the loss is almost zero
    return [r | {"label": (r["label"] + 1) % len(r["opt_idx"])} for r in pick], enc.pad_id


def mlx_side(out, n, longest, dtype):
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.trainer import grad_checkpoint

    from tino.model import collate, load_checkpoint
    from train import make_ce_loss
    model, tok, _ = load_checkpoint(REPO)
    if dtype != "float32":
        for layer in model.backbone.layers:
            layer.set_dtype(getattr(mx, dtype))
        model.backbone.embed_tokens.set_dtype(getattr(mx, dtype))
        model.backbone.norm.set_dtype(getattr(mx, dtype))
        model.load_weights([(k, v) for k, v in mx.load(os.path.join(snapshot(), "model.safetensors")).items()], strict=False)
    for _, m in model.named_modules():
        if isinstance(m, nn.Dropout):
            m._p_1 = 1.0
    grad_checkpoint(model.backbone.layers[0])
    model.train()
    batch, pad = rows(tok, n, longest)
    (loss, _), g = nn.value_and_grad(model, make_ce_loss(0.0))(model, *collate(batch, pad))
    mx.eval(loss, g)
    np.savez(out, loss=np.array(loss), **{k: np.array(v.astype(mx.float32)) for k, v in tree_flatten(g)})


def snapshot():
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO)


def torch_side(out, n, longest, dtype):
    import json

    import numpy as np
    import torch

    import train_torch as T
    meta = json.load(open(f"{snapshot()}/tino_config.json"))
    for ck in (False, True):
        cfg = {**meta, "dtype": dtype, "lora": {**meta["lora"], "dropout": 0.0}, "torch_grad_checkpoint": ck}
        model, tok, _ = T.load_model(cfg)
        T.load_weights(model, snapshot())
        model.train()
        batch, pad = rows(tok, n, longest)
        *inputs, labels = T.collate(batch, pad)
        loss = T.make_loss()(model(*inputs), labels, batch)
        loss.backward()
        np.savez(out.replace(".npz", "-ck.npz") if ck else out, loss=loss.item(), **{k: p.grad.numpy() for k, p in model.trainable().items()})
        del model
    print("batch: lengths", [len(r["ids"]) for r in batch], "sources", [r["src"] for r in batch])


def compare(a, b, name):
    import numpy as np
    A, B = np.load(a), np.load(b)
    assert set(A.files) == set(B.files), set(A.files) ^ set(B.files)
    keys = [k for k in A.files if k not in ("loss", "head.k.bias")]  # that bias adds the same to every option: its gradient is 0
    rel = {k: float(np.linalg.norm(A[k] - B[k]) / np.linalg.norm(A[k])) for k in keys}
    x, y = (np.concatenate([Z[k].ravel() for k in keys]) for Z in (A, B))
    worst = max(rel, key=rel.get)
    print(f"{name}: loss {float(A['loss']):.6f} / {float(B['loss']):.6f}; {len(keys)} tensors with a gradient; whole gradient off by {np.linalg.norm(x - y) / np.linalg.norm(x):.2e}, "
          f"cosine {x @ y / np.linalg.norm(x) / np.linalg.norm(y):.8f}; worst tensor {rel[worst]:.2e} ({worst})")


def masks():
    """The gradient of w in y = dropout(x) * w is the backward mask; the zeros of y are the forward mask."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tuner.trainer import grad_checkpoint
    for ck in (False, True):
        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.w, self.drop = mx.ones((100000,)), nn.Dropout(0.5)

            def __call__(self, x):
                return self.drop(x) * self.w
        layer = Layer()
        layer.train()
        if ck:
            grad_checkpoint(layer)
        (_, y), g = nn.value_and_grad(layer, lambda m, x: ((z := m(x)).sum(), z))(layer, mx.ones((100000,)))
        print(f"MLX dropout at p = 0.5, checkpointing {ck}: forward and backward masks agree on {((y != 0) == (g['w'] != 0)).mean().item():.1%}")


def score():
    import gzip
    import json

    import numpy as np

    import train_torch as T
    from huggingface_hub import snapshot_download
    from tino.data import build_rows, load_records
    from tino.format import Encoder
    for name, run in (("tino-adapter", "20261023-085627-tino-adapter"), ("tino-distil", "20261023-153602-tino-distil")):
        path = snapshot_download(f"BrandeisPatrick/{name}")
        meta = json.load(open(f"{path}/tino_config.json"))
        model, tok, _ = T.load_model({**meta, "dtype": "bfloat16"})
        T.load_weights(model, path)
        data, _ = build_rows(Encoder(tok, meta["max_state"], meta["max_row"]), load_records("transfer-v4", "test")[0], "transfer-v4")
        preds, _ = T.predict(model, data, tok.pad_token_id or 0, 2048, T.MemoryGuard())
        with gzip.open(f"{ROOT}/runs/{run}/predictions/transfer-v4--test.jsonl.gz", "rt") as f:
            mac = {(d["rec_idx"], d["qid"]): d["logits"] for d in map(json.loads, f)}
        pairs = [(np.array(p["logits"]), np.array(mac[p["rec_idx"], p["qid"]]), p["label"]) for p in preds]
        a, b = (np.mean([z[i].argmax() == z[2] for z in pairs]) for i in (0, 1))
        print(f"{name}: {len(pairs)} questions, accuracy here {a:.4f}, on the Mac {b:.4f}; {sum(x.argmax() != y.argmax() for x, y, _ in pairs)} answers differ; "
              f"largest logit difference {max(np.abs(x - y).max() for x, y, _ in pairs):.3f}", flush=True)
        del model


def long():
    import json

    import numpy as np

    import train_torch as T
    from tino.data import batches, build_rows, load_records
    from tino.format import Encoder
    path = snapshot()
    meta, cfg = json.load(open(f"{path}/tino_config.json")), json.load(open(f"{ROOT}/configs/tino-adapter.json"))
    picked, ref = None, {}
    for name, dtype, attention, ck in (("fp32 plain", "float32", "eager", False), ("fp32 fast", "float32", "sdpa", False),
                                       ("bf16 fast", "bfloat16", "sdpa", False), ("bf16 fast, checkpointed", "bfloat16", "sdpa", True)):
        model, tok, _ = T.load_model({**meta, "dtype": dtype, "lora": {**meta["lora"], "dropout": 0.0}, "torch_grad_checkpoint": ck})
        model.backbone.set_attn_implementation(attention)
        T.load_weights(model, path)
        model.train()
        if not picked:
            enc = Encoder(tok, cfg["max_state"], cfg["max_row"])
            data, _ = build_rows(enc, load_records("decision-v7", "train")[0], "decision-v7")
            every = sorted(batches(data, cfg["token_budget"], shuffle=True, seed=1000), key=lambda b: max(len(data[i]["ids"]) for i in b))
            picked = [[data[i] | {"label": (data[i]["label"] + 1) % len(data[i]["opt_idx"])} for i in every[int(q * (len(every) - 1))]]
                      for q in (.3, .6, .85, .97, 1)]
        for j, batch in enumerate(picked):
            *inputs, labels = T.collate(batch, enc.pad_id)
            loss = T.make_loss()(model(*inputs), labels, batch)
            for p in model.trainable().values():
                p.grad = None
            loss.backward()
            g = np.concatenate([p.grad.numpy().ravel() for n, p in model.trainable().items() if n != "head.k.bias"])
            base, g0 = ref.setdefault(j, (loss.item(), g))
            print(f"{name:24s} batch {tuple(inputs[0].shape)}: loss {loss.item():.4f} / {base:.4f}; gradient off by {np.linalg.norm(g - g0) / np.linalg.norm(g0):.1e}", flush=True)
        del model


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--longest", type=int, default=70, help="tokens in the longest question; MLX uses one slow core on Linux")
    ap.add_argument("--side", choices=["mlx", "torch"])
    ap.add_argument("--out")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--long", action="store_true")
    args = ap.parse_args()
    if args.side:
        {"mlx": mlx_side, "torch": torch_side}[args.side](args.out, args.rows, args.longest, args.dtype)
        sys.exit()
    if args.score:
        sys.exit(score())
    if args.long:
        sys.exit(long())
    with tempfile.TemporaryDirectory() as d:
        for side in ("torch", "mlx"):
            t = time.time()
            subprocess.run([sys.executable, "-W", "ignore", __file__, "--side", side, "--out", f"{d}/{side}.npz", "--rows", str(args.rows), "--longest", str(args.longest), "--dtype", args.dtype], check=True)
            print(f"{side} side took {time.time() - t:.0f} s", flush=True)
        compare(f"{d}/mlx.npz", f"{d}/torch.npz", "MLX against PyTorch")
        compare(f"{d}/torch.npz", f"{d}/torch-ck.npz", "PyTorch, plain against checkpointed")
    masks()
