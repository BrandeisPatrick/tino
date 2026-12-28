# Handover, December 26, 2026

> **Update, December 28.** Read [START_HERE.md](START_HERE.md) first. The aim is now the best small decision model we can train, and a paper that compares two routes to it: an ordinary LLM turned into a decision model, or an encoder trained directly. The plan is [docs/PHASE3.md](docs/PHASE3.md), approved by Patrick on December 28 and not started; how to build it is in [docs/PHASE3_BUILD.md](docs/PHASE3_BUILD.md). The evidence is in [docs/review/](docs/review/README.md). **Now** in [JOURNAL.md](JOURNAL.md) is current. Where this handover's "Future directions" disagree with the plan, the plan wins. Two readings below have changed: the 1.7B gain on new sources is not settled at equal precision, and about a third of the fallback gain comes from choosing which questions to ask. The branch for this work is `bp/eloquent-brown-ovy4dh`, which starts from `claude/festive-fermat-g3ddqy`.

For whoever takes tino over with only this repository. Nothing is running and no work is half done, apart from what is listed as unfinished below. Read this, then [CLAUDE.md](CLAUDE.md) (working rules, binding) and the **Now** section of [JOURNAL.md](JOURNAL.md).

## What tino is

Small decision models. A model reads a situation and typed questions (choice, score, yes/no) and returns a probability for every option in one forward pass, with no text written. The student is Qwen3-0.6B or 1.7B with a LoRA adapter and a pointer head. The project asks which way of training one works best on a 16 GB Mac.

It is a personal research project by Patrick, the owner of this repository, for people who want fast, cheap decisions on their own computer with a probability they can trust.

Terms used here:

- **Label recipe:** an adapter trained on the correct answers only (`configs/tino-adapter.json`). **Teacher recipe:** half on the correct answers, half on the probabilities of Qwen3-4B, the teacher (`configs/tino-distil.json`).
- **Seed:** the number that fixes a run's randomness. **Collapse:** a run that stops learning and gives every option the same probability (development log-loss 1.478).
- **Calibration error:** the average gap between confidence and accuracy. **bf16 / fp32:** half and full number precision.
- **The Mac:** Patrick's 16 GB Apple M4 Mac mini, running MLX. **The cloud machine:** a temporary Linux machine with 4 CPU cores, 16 GB and no GPU, running PyTorch.
- **decision-v7, transfer-v4, transfer-v9:** the three test sets, explained under Results.

There are 107 recorded runs, smoke tests and stopped runs included. Five trained models and the teacher labels are public on the Hugging Face Hub ([registry](docs/MODELS.md)). All write-ups are in the repository.

## Branches

| Branch | State |
|---|---|
| `claude/festive-fermat-g3ddqy` | **Current. Start here.** Over 120 commits ahead of `main` and none behind; most are automatic log pushes from runs. No pull request. |
| `main` | The public front page, as of December 2. |
| `claude/modest-goldberg-iqs7zf` | 25 commits from December 2, never merged: rebuilt model cards (already live on the Hub), `scripts/publish.py --card-only`, recorded card examples, social images. Merging it into the current branch conflicts only in `JOURNAL.md`. |

What the current branch adds to `main`:

- **PyTorch trainer for Linux** (`scripts/train_torch.py`), its checks (`scripts/check_torch.py`) and a resumable job runner (`scripts/cloud_queue.py`, `scripts/cloud.jobs`).
- **The cloud reruns**: their records in `runs/`, the comparison with the Mac (`scripts/cloud_compare.py`, `docs/cloud_compare.json`) and the collapse probe (`scripts/collapse_probe.sh`, `scripts/collapse_probe.py`).
- **New analysis** of the finished runs: [docs/insights/](docs/insights/README.md), `scripts/insights.py`, `scripts/torch_probes.py`, and a [page](docs/pages/insights/index.html).
- The journal from December 23 on.

## Run and test it

There is no unit-test suite. These checks take its place.

**On Linux (what the last days used):** 4 CPU cores, 16 GB, no GPU.

```bash
uv sync --frozen --group cloud
apt-get install -y libjemalloc2            # the job runner loads it; lowers peak memory
export HF_HUB_DISABLE_XET=1                # plain HTTPS downloads

# read only, seconds to a minute
uv run --no-sync python scripts/cloud_queue.py --list       # every active job should say "done"
uv run --no-sync python scripts/cloud_compare.py            # rewrites docs/cloud_compare.json with the same numbers
uv run --no-sync python scripts/collapse_probe.py

# checks of the trainer, minutes each
uv run --no-sync python scripts/train_torch.py --check      # optimizer, schedule and loss against MLX
uv run --no-sync python scripts/check_torch.py              # one batch's gradients against MLX
uv run --no-sync python scripts/check_torch.py --score      # released models against the Mac's recorded logits

# the whole pipeline on a tiny subset, about 10 minutes; --no-sync keeps it from committing
uv run --no-sync python scripts/train_torch.py --config configs/tino-distil.json --smoke --no-sync --set dtype=bfloat16 eval_token_budget=2048
```

To train: add a line to `scripts/cloud.jobs`, commit, then run `uv run --no-sync python scripts/cloud_queue.py --minutes 95` and repeat until the job is done. Exit code 75 means unfinished, run it again. Exit code 4 means the run collapsed.

- A full 0.6B run takes 4.3 to 5.7 hours of training plus about 15 minutes of scoring.
- **The trainer commits and pushes to the current branch** at every evaluation unless `--no-sync` is given.
- It refuses to start from uncommitted code.
- Run one job at a time.
- Processes stop when an idle cloud machine is shut down. A run then continues from `checkpoints/<id>/state.pt`, if the disk is still there.

**On the Mac (Apple Silicon, MLX):** `uv sync`, then `scripts/train.py` or `scripts/train_gen.py` through the queue described in [CLAUDE.md](CLAUDE.md). Full fine-tunes, the generative arm and 1.7B training have only ever run there.

**Use a model:** `from tino.api import Decider; Decider.load("BrandeisPatrick/tino-distil")`, or a path to a local `publish` folder. This works on Linux too, slowly.

After any run: `uv run --no-sync python scripts/collect_results.py`, then commit. [docs/TRACKING.md](docs/TRACKING.md) says what every file is.

## Results so far

Accuracy on three test sets: decision-v7 (sources seen in training), transfer-v4 (new sources, the main metric) and transfer-v9 (the hardest; it shares questions with transfer-v4, so it is not separate evidence).

| Model, averaged over seeds | Seeds | decision-v7 | transfer-v4 | transfer-v9 |
|---|---|---|---|---|
| Adapter, 0.6B (gold labels) | 3 | 0.811 | 0.637 | 0.557 |
| Half teacher, 0.6B (`tino-distil`) | 3 | 0.810 | 0.624 | 0.549 |
| Adapter, 1.7B | 3 | 0.841 | 0.671 | 0.594 |
| Generative, 0.6B | 2 | 0.791 | 0.621 | 0.555 |
| Qwen3-4B teacher, not fine-tuned | – | 0.775 | 0.745 | 0.672 |

1. **An adapter does as well as a full fine-tune,** in a 43 MB file.
2. **Training on a teacher's probabilities buys honest confidence, not accuracy.** This repeated on the cloud: calibration error on new sources is 0.04 to 0.06 against 0.12 to 0.18, and accuracy is about the same.
3. **Asking the 4B model only when the small one is unsure** adds 4.7 to 10.3 points on new sources. This is the largest gain found and it needs no training. It was found after the runs, so it needs a fresh test.
4. **1.7B gains 3 to 13 points** over 0.6B on suites nobody tuned on.
5. **More questions from the same sources no longer help:** 15 times the data gave +12 points on trained sources and +2 on new ones.
6. **A rule the model never trained on stays broken,** even when the date arithmetic is done for it.
7. **Deciding is about as accurate as writing the answer, or better,** and several times faster.

Details: [RESEARCH.md](RESEARCH.md), [docs/PHASE2.md](docs/PHASE2.md), [docs/insights/](docs/insights/README.md) (findings 3 to 6, and verdicts on H1 to H6).

### The cloud reruns

Six runs finished and one collapsed. Three finished runs have a Mac partner with the same seed and starting weights. They differ from it by +0.2, -0.7 and -0.3 points on the three test sets, with mixed signs, so no gap between the machines is shown. For the label recipe one is not excluded: its cloud runs average 3.1 points lower on transfer-v4. **Train both sides of a new comparison on the same machine.**

## The six finished cloud models: they exist only on one temporary machine

They are in `checkpoints/`, which git ignores, on the cloud machine of the session that made them. **They are not on the Hub, not on the Mac and not in git. They are lost when that machine is released, which archiving its session does.** Patrick has been asked about uploading them to a private repository and has not answered. Do not upload them without a yes, and do not commit them: this repository is public.

If they are gone, no result is lost. Every score, per-question prediction, config and log is in `runs/<id>/`. Only re-scoring or using these exact models needs the weights. Making them again takes about 31 hours of training for all six. Whether that gives the same bytes has not been tested; a resumed run did repeat its log lines exactly.

Path: `checkpoints/<run id>/publish/model.safetensors`. Each file is 42,513,432 bytes, and each `publish` folder is 52 MB with its tokenizer and config. The adapter needs `Qwen/Qwen3-0.6B-Base` at revision `da87bfb6`.

| Run id | Made from | Commit | Test accuracy (v7 / v4 / v9) |
|---|---|---|---|
| `20261223-145614-tino-adapter-cloud` | label recipe, seed 0 | `1253c4d` | 0.810 / 0.623 / 0.542 |
| `20261223-204236-tino-distil-cloud` | teacher recipe, seed 0 | `32c15e4` | 0.817 / 0.609 / 0.536 |
| `20261224-015211-tino-adapter-cloud-ck-s1` | label recipe, seed 1, `ck` | `084d4fd` | 0.818 / 0.592 / 0.520 |
| `20261224-075023-tino-adapter-cloud-macstart-s1` | label recipe, seed 1, `ck`, `macstart` | `65e222f` | 0.824 / 0.622 / 0.551 |
| `20261224-133904-tino-distil-cloud-macstart-s1` | teacher recipe, seed 1, `ck`, `macstart` | `14decc2` | 0.817 / 0.624 / 0.554 |
| `20261225-003547-tino-distil-cloud-macstart-s2` | teacher recipe, seed 2, `ck`, `macstart` | `27f31af` | 0.805 / 0.619 / 0.545 |

- Label recipe: `configs/tino-adapter.json`. Teacher recipe: `configs/tino-distil.json`. All six used `dtype=bfloat16 eval_token_budget=2048`.
- `ck` is `torch_grad_checkpoint=true` (dropout masks redrawn in the backward pass, as MLX does). `macstart` is `mlx_start=true` (the Mac's starting weights for that seed).
- The exact lines are in `scripts/cloud.jobs`. To make a model again, add its line with a **new name** (the runner skips a name that has a finished run) and train as described above; the trainer on this branch gives the same settings the old commits did.

SHA-256 of each `model.safetensors`:

```
90ee366e223b8b05ce112bfa8c01e537f8c234cfaa407978d129797d14ad66c0  20261223-145614-tino-adapter-cloud
8ad1d47b904eddb101b5cd7fb179e5a804eb05bbfd68de77fdec106e11ab9028  20261223-204236-tino-distil-cloud
496e97fcbdd2ce0446fe391ffe371fb2defee2618d375535580348a9f9977897  20261224-015211-tino-adapter-cloud-ck-s1
9022157fc458764510093575dd3f0722b2b7d8046bb69a1ed088628616d33cbe  20261224-075023-tino-adapter-cloud-macstart-s1
68b80addf12558d63a35683bb38a39e0c14804ea8694a9a6bc87dc62cd8da1a8  20261224-133904-tino-distil-cloud-macstart-s1
166be07c67cf14a57c7ca2cae58eb10b1e42623e4ad8126a5359c9210375af2d  20261225-003547-tino-distil-cloud-macstart-s2
```

The same machine also holds the training state of the collapsed run (`20261224-193500-tino-adapter-cloud-macstart-s2/state.collapsed.pt`, 128 MB). It is only useful for studying the collapse.

## Decisions waiting for Patrick

1. **Upload the six cloud models** to a private Hugging Face repository? This has to be settled before the machine is released.
2. **How far should the rerun go?** The two main recipes are done. The Mac's other finished runs would take well over 200 hours here. Suggested: stop, and run new experiments instead.
3. **Merge to `main`?** Neither unmerged branch has been requested there.
4. **The weights of 58 other runs** (15.3 GB, the 1.7B models among them) exist only on the Mac. Upload them?
5. **The final Phase 2 write-up.** On November 5 Patrick said "not now". [docs/insights/](docs/insights/README.md) has the H1 to H6 verdicts to start from.
6. **Which new experiment comes first?** See below.

## Known problems

- **Seed 2 of the label recipe is a fragile start.** 2 of 8 attempts on the cloud failed early, one in each precision. The Mac's one draw learned.
- **Single runs are noisy on new sources.** The Mac trained seed 0 twice, changing only the precision, and the two differ by 4.8 points on transfer-v4. The p values over questions do not include this. Much of it is PAWS, which is only 80 questions.
- **The test sets have been read many times** by now. A new claim needs fresh questions or fresh seeds.
- **Documents that lag behind the results:**
  - RESEARCH.md's "Answers at a glance", LESSONS.md and the article quote two-seed means.
  - RESEARCH.md and LESSONS.md say 1,000 questions is too few to train on; a second full fine-tune seed did train.
  - README counts 86 runs.
  - JOURNAL.md on this branch lists the model cards' wrong usage example as open. It was fixed on `claude/modest-goldberg-iqs7zf`, and the live cards are the new ones.
- **`tino/data.py` cannot read a local JSONL file,** so "train your own" still means the `kev-suites` data.
- **`scripts/think_eval.py` cannot resume.**
- **Repeated log lines.** A run that resumed after a crash can have the same step twice in `train_log.jsonl`. Use the last one.

**Unfinished:** the collapse probe has no fp32 repeats for masks 3002 and 4002. The rule fixed beforehand was already decided without them.

## Decided by Patrick

- December 23: rerun on the cloud machine and work from there.
- December 2: the five models, the teacher labels and the code are public (Apache-2.0).
- November 5: the final Phase 2 write-up waits ("not now").
- Patrick runs every login personally. Commits and pull requests carry no attribution lines.
- December 26: hand the project over, with everything in this repository.

## Future directions

In the order suggested. Mac hours are for three seeds of one 0.6B recipe; on the cloud machine allow about twice that, and as much again for a baseline whose weights are needed, if the six models are gone.

1. **Confirm the 4B helper on the never-seen suites** (no training), then build it into `tino/api.py`. Finding 3 is the largest gain on record and has not been confirmed. The small models' answers on those suites are saved in `runs/20261104-064327-suite-eval-phase2/`; only the 4B model's are missing. About 20 minutes on the Mac. On Linux the teacher prompt has to be ported to PyTorch first; perhaps one to two hours of computing, not tried.
2. **Many kinds of policy instead of eight** (about 8 h, plus writing a generator). Train on many, test on held-out ones. Finding 6 is the reason. One result speaks against it: the training set's 1,680 artificial logic policies come in 60 shapes, and on unseen shapes the 0.6B label recipe is still at chance (47 to 49%). So score the released model on the new test before training anything.
3. **The same number of questions from many more sources** (about 8 h, plus data work). Finding 5 is the reason.
4. **Train on "the fact is missing"** (about 8 h). Remove the deciding sentence from some training records and use an even target. transfer-v9 has 110 such pairs to test on.
5. **A gentler start** (longer warm-up or a lower peak learning rate), tested on the label recipe's seed 2. The first 200 steps are enough to see a collapse: `scripts/collapse_probe.sh`, about 20 minutes each on the cloud.
6. **Parameter efficiency:** a third 1.7B generative seed and a 4B point at the 4,000-question scale. Mac only for now.
7. **Two more bf16 seeds at 0.6B on the Mac** (5.3 h), to settle the 1.7B gain on transfer-v4.

Steps for the first two are in [TAKEOVER_PROMPT.md](TAKEOVER_PROMPT.md). Write the expected result down before each run, as in [docs/PHASE2.md](docs/PHASE2.md). The rule for a claim is in [CLAUDE.md](CLAUDE.md).

## Prompt for the next model

[TAKEOVER_PROMPT.md](TAKEOVER_PROMPT.md): paste everything below its line. It is written for a model that knows nothing but that text and this repository.
