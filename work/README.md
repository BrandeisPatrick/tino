# Work: code and data

The code, configs and finished runs stay in their old folders, because scripts, run records and links depend on those paths.

| What | Where |
|---|---|
| Library, scripts, recipes | [`tino/`](../tino/), [`scripts/`](../scripts/), [`configs/`](../configs/) |
| Finished runs: settings, logs, scores, every prediction | [`runs/`](../runs/INDEX.md) |
| Weights | `checkpoints/<run id>/`, ignored by git; released models on the Hugging Face Hub ([registry](../docs/MODELS.md)) |
| Old training and test questions | `jaredpalmer/kev-suites` on the Hub, pinned in [`tino/data.py`](../tino/data.py) |
| Phase 3 data: every source and model, pinned | [plan/sources.json](../plan/sources.json) |
| **How to build Phase 3, task by task** | [build.md](build.md). Not started |
| Run folder format, how to add an experiment | [docs/TRACKING.md](../docs/TRACKING.md) |

New Phase 3 code goes to `scripts/` and `tino/`, where the trainer's check for uncommitted code sees it.

## Set up and check (Linux, no GPU)

You need 4 CPU cores, 16 GB of memory, about 10 GB of disk, Python 3.12 with `uv`, and access to huggingface.co. No keys and no paid service. All five checks passed on December 28, 2026.

```bash
uv sync --frozen --group cloud
apt-get install -y libjemalloc2            # the job runner loads it; lowers peak memory
export HF_HUB_DISABLE_XET=1                # plain HTTPS downloads

uv run --no-sync python scripts/cloud_queue.py --list      # expect 6 lines, all "done"
uv run --no-sync python scripts/cloud_compare.py           # rewrites docs/cloud_compare.json; expect no change in git
uv run --no-sync python scripts/collapse_probe.py          # expect 10 lines
uv run --no-sync python scripts/train_torch.py --check     # seconds; expect differences of 3e-7 or less
uv run --no-sync python scripts/check_torch.py             # 3 to 6 minutes; expect "whole gradient off by" about 6e-06
```

There is no unit-test suite; these checks take its place.

## Run the current code

**These start training. They need Patrick's word first** ([AGENTS.md](../AGENTS.md)).

```bash
# the whole pipeline on a tiny subset, about 10 minutes; --no-sync keeps it from committing
uv run --no-sync python scripts/train_torch.py --config configs/tino-distil.json --smoke --no-sync --set dtype=bfloat16 eval_token_budget=2048
```

- **A full run on Linux:** add a line to `scripts/cloud.jobs`, commit, then run `uv run --no-sync python scripts/cloud_queue.py --minutes 95` until the job is done. Exit code 75 means unfinished, run it again. Exit code 4 means the run collapsed. A 0.6B run takes 4.3 to 5.7 hours plus about 15 minutes of scoring.
- An idle cloud machine is shut down. A run then continues from `checkpoints/<id>/state.pt`, if the disk is still there.
- **On the Mac (MLX):** `uv sync`, then `scripts/train.py` or `scripts/train_gen.py` through the queue in [AGENTS.md](../AGENTS.md). Full fine-tunes, the generative arm and 1.7B training have only ever run there.
- **Use a model:** `from tino.api import Decider; Decider.load("BrandeisPatrick/tino-distil")`, or a path to a local `publish` folder.
- **After any run:** `uv run --no-sync python scripts/collect_results.py`, then commit.

## The six cloud models

Trained December 23 to 25, 2026. They exist only in `checkpoints/` on one temporary machine; see "What still runs" in [HANDOFF.md](../HANDOFF.md). Do not upload them without Patrick's yes, and do not commit them. If they are gone, no result is lost: only re-scoring needs the weights. Making all six again takes about 31 hours of training.

Path: `checkpoints/<run id>/publish/model.safetensors`, 42,513,432 bytes each. The adapter needs `Qwen/Qwen3-0.6B-Base` at revision `da87bfb6`.

| Run id | Made from | Commit |
|---|---|---|
| `20261223-145614-tino-adapter-cloud` | label recipe, seed 0 | `1253c4d` |
| `20261223-204236-tino-distil-cloud` | teacher recipe, seed 0 | `32c15e4` |
| `20261224-015211-tino-adapter-cloud-ck-s1` | label recipe, seed 1, `ck` | `084d4fd` |
| `20261224-075023-tino-adapter-cloud-macstart-s1` | label recipe, seed 1, `ck`, `macstart` | `65e222f` |
| `20261224-133904-tino-distil-cloud-macstart-s1` | teacher recipe, seed 1, `ck`, `macstart` | `14decc2` |
| `20261225-003547-tino-distil-cloud-macstart-s2` | teacher recipe, seed 2, `ck`, `macstart` | `27f31af` |

- **Label recipe:** correct answers only, `configs/tino-adapter.json`. **Teacher recipe:** half on the probabilities of Qwen3-4B, `configs/tino-distil.json`. All six used `dtype=bfloat16 eval_token_budget=2048`.
- `ck` is `torch_grad_checkpoint=true`. `macstart` is `mlx_start=true`, the Mac's starting weights for that seed.
- To make one again, add its line from `scripts/cloud.jobs` with a **new name**; the runner skips a name that has a finished run.

SHA-256 of each `model.safetensors`:

```
90ee366e223b8b05ce112bfa8c01e537f8c234cfaa407978d129797d14ad66c0  20261223-145614-tino-adapter-cloud
8ad1d47b904eddb101b5cd7fb179e5a804eb05bbfd68de77fdec106e11ab9028  20261223-204236-tino-distil-cloud
496e97fcbdd2ce0446fe391ffe371fb2defee2618d375535580348a9f9977897  20261224-015211-tino-adapter-cloud-ck-s1
9022157fc458764510093575dd3f0722b2b7d8046bb69a1ed088628616d33cbe  20261224-075023-tino-adapter-cloud-macstart-s1
68b80addf12558d63a35683bb38a39e0c14804ea8694a9a6bc87dc62cd8da1a8  20261224-133904-tino-distil-cloud-macstart-s1
166be07c67cf14a57c7ca2cae58eb10b1e42623e4ad8126a5359c9210375af2d  20261225-003547-tino-distil-cloud-macstart-s2
```
