# Prompt for the model that takes over

Written December 26, 2026. Paste everything below the line into a new session. It assumes no earlier context. [HANDOFF.md](HANDOFF.md) has the longer version.

---

You are taking over **tino**, a research project on small decision models. You have no access to earlier chats: this prompt and the public GitHub repository are everything there is. The owner is Patrick (also "Pat"). Report to Patrick in plain words, and wait for an answer where this prompt says so.

## What the project is

Many calls to a large language model are really decisions: route this ticket, approve this refund, flag this message. A chat model writes text that must then be parsed. A **decision model** reads a situation plus typed questions and returns a probability for every option in one pass, writing no text. It is meant for people who want fast, cheap decisions on their own computer, with a probability they can trust.

tino builds one from a small open language model (Qwen3, 0.6B or 1.7B parameters). The goal is to find out which way of training it works best on one 16 GB machine, and to show it with honest statistics.

Words used below:
- **Adapter (LoRA):** a small set of trained weights added to a frozen model. Here it is a 43 MB file.
- **Label recipe:** an adapter trained on the correct answers only. Config `tino-adapter.json`.
- **Teacher recipe:** an adapter trained half on the correct answers and half on the probabilities of a larger model, Qwen3-4B (the teacher). Config `tino-distil.json`.
- **Seed:** the number that fixes a run's randomness. The same recipe is run with several seeds because results vary.
- **decision-v7, transfer-v4, transfer-v9:** the test sets. v7 has question sources seen in training. v4 has new sources and is the main measure. v9 is the hardest and shares questions with v4.
- **Calibration error:** the average gap between the model's confidence and its real accuracy. Lower is better.
- **Collapse:** a run that stops learning and gives every option the same probability. Its development log-loss is then 1.478.
- **The Mac:** Patrick's 16 GB Apple M4 Mac mini, where most runs were made with Apple's MLX library. **The cloud machine:** a temporary Linux machine with 4 CPU cores, 16 GB of memory and no GPU, where the latest runs were made with PyTorch.

## Where everything is

- Repository: https://github.com/BrandeisPatrick/tino (public)
- **Branch to work from:** https://github.com/BrandeisPatrick/tino/tree/claude/festive-fermat-g3ddqy . Do not start from `main`; it is more than 120 commits behind.

Read in this order:
1. https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/HANDOFF.md : state, results, open decisions, known problems
2. https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/CLAUDE.md : working rules, binding for you
3. https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/JOURNAL.md : the "Now" section, then December 23 to 26
4. https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/docs/insights/README.md : what the results say, and the experiment list
5. https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/docs/TRACKING.md : what each file is and how to add an experiment

For reference:
- Research questions and answers: https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/RESEARCH.md
- Plan, hypotheses and statistics rules: https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/docs/PHASE2.md
- Table of all runs: https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/runs/INDEX.md
- Configs: https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/configs/tino-adapter.json and https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/configs/tino-distil.json
- Linux trainer: https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/scripts/train_torch.py
- Job runner and its list: https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/scripts/cloud_queue.py and https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/scripts/cloud.jobs
- Cloud against Mac: https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/scripts/cloud_compare.py
- Data loading: https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/tino/data.py
- Findings page with charts (open the file from a clone): https://github.com/BrandeisPatrick/tino/blob/claude/festive-fermat-g3ddqy/docs/pages/insights/index.html

Key commits:
- Analysis of the finished runs: https://github.com/BrandeisPatrick/tino/commit/4d827a6aff3da4a46cb55ba8db2aad220a92a708
- PyTorch trainer: https://github.com/BrandeisPatrick/tino/commit/90bb0c31a024379dc29b8b6ce633726dea15dfbd
- Matching the Mac's dropout: https://github.com/BrandeisPatrick/tino/commit/084d4fd06d45ab35dcff3562329c94a99f78657f
- Starting from the Mac's weights: https://github.com/BrandeisPatrick/tino/commit/ae8cf49fa3fdb3e9886abc348b18aa115b55cc80
- The collapse explained: https://github.com/BrandeisPatrick/tino/commit/27f31af360fa75064b0354cf8c0dd9b57a9797bc
- Cloud reruns finished: https://github.com/BrandeisPatrick/tino/commit/43ddbea818eccdca26df4da6779f0ba079a965c2

Public models and data:
- Five trained models: https://huggingface.co/BrandeisPatrick/tino-adapter (label recipe), https://huggingface.co/BrandeisPatrick/tino-distil (teacher recipe), https://huggingface.co/BrandeisPatrick/tino-distil-a1 (teacher only), https://huggingface.co/BrandeisPatrick/tino-finetuned (all weights trained), https://huggingface.co/BrandeisPatrick/tino-adapter-post (another starting model)
- Teacher probabilities: https://huggingface.co/datasets/BrandeisPatrick/tino-teacher-labels
- Training and test questions: https://huggingface.co/datasets/jaredpalmer/kev-suites
- Base models: https://huggingface.co/Qwen/Qwen3-0.6B-Base and https://huggingface.co/Qwen/Qwen3-1.7B-Base

## Set up and check (Linux, no GPU needed)

You need 4 CPU cores, 16 GB of memory, about 10 GB of free disk, Python 3.12 with `uv`, and access to huggingface.co and its download hosts. No keys and no paid service are needed. The trainer runs on the CPU; a GPU has never been tried.

```bash
git clone -b claude/festive-fermat-g3ddqy https://github.com/BrandeisPatrick/tino && cd tino
uv sync --frozen --group cloud
apt-get install -y libjemalloc2
export HF_HUB_DISABLE_XET=1

uv run --no-sync python scripts/cloud_queue.py --list      # expect 6 lines, all "done"
uv run --no-sync python scripts/cloud_compare.py           # rewrites docs/cloud_compare.json; expect no change in git
uv run --no-sync python scripts/collapse_probe.py          # expect 10 lines
uv run --no-sync python scripts/train_torch.py --check     # seconds; expect differences of 3e-7 or less
uv run --no-sync python scripts/check_torch.py             # about 3 minutes; expect "whole gradient off by" about 6e-06
```

There is no unit-test suite; these checks take its place. The full pipeline on a tiny subset takes about 10 minutes and commits nothing:

```bash
uv run --no-sync python scripts/train_torch.py --config configs/tino-distil.json --smoke --no-sync --set dtype=bfloat16 eval_token_budget=2048
```

**Training a full model.** Add a line to `scripts/cloud.jobs`, commit, then run `uv run --no-sync python scripts/cloud_queue.py --minutes 95` again and again until the job is done. Exit code 75 means "not finished, run me again". Exit code 4 means the run collapsed. One 0.6B run takes 4.3 to 5.7 hours plus 15 minutes of scoring. The only cost is machine time. The trainer commits and pushes its logs to the current branch while it runs, and refuses to start if code is uncommitted. Run one job at a time.

## Results so far

Accuracy, averaged over seeds:

| Model | Seeds | decision-v7 | transfer-v4 | transfer-v9 |
|---|---|---|---|---|
| Label recipe, 0.6B | 3 | 81.1% | 63.7% | 55.7% |
| Teacher recipe, 0.6B | 3 | 81.0% | 62.4% | 54.9% |
| Label recipe, 1.7B | 3 | 84.1% | 67.1% | 59.4% |
| Qwen3-4B itself, not fine-tuned | – | 77.5% | 74.5% | 67.2% |

1. A 43 MB adapter does as well as training all the weights (2 GB).
2. The teacher recipe makes confidence honest without changing accuracy. Calibration error on transfer-v4 is 4 to 6 points against 12 to 18, before a temperature is fitted. This was repeated on the cloud machine. Fitting a temperature on held-out questions, which tino does by default, brings the label recipe to 5 to 8 points, about level with the teacher recipe (4 to 9).
3. The largest gain found needs no training: let the small model answer, and ask the 4B model only when it is unsure. That adds 4.7 to 10.3 points on new sources. It was found after the fact and still has to be confirmed on fresh questions (Part 2 of your first job).
4. Fifteen times more questions from the same sources add 12 points on those sources and only 2 on new ones.
5. The label recipe does well on kinds of policy it trained on (71 to 100% on the test set) and badly on kinds it did not (deadline 32 to 39%, authorization 58 to 74%).
6. Cloud and Mac runs that share a seed and starting weights show no clear difference. The label recipe averages 3.1 points lower on the cloud, so train both sides of any comparison on the same machine.
7. Single runs are noisy: the Mac trained one seed twice, changing only the number precision, and the two differ by 4.8 points on transfer-v4.

## The six newest models are in a private repository

Six cloud models finished between December 23 and 25. Since December 28 their weights are in a private Hugging Face repository on Patrick's account, `BrandeisPatrick/tino-cloud-runs`, one folder per run. A session in Patrick's cloud environment named `tino` can download them as it is. Anywhere else you need Patrick's sign-in, and a network that allows `cdn-lfs-us-1.hf.co`. **If you cannot open it, ask Patrick; do not train them again just to have them.** All their scores, predictions and logs are in the repository, so no result is missing. Their file sizes and checksums are in HANDOFF.md.

To make one again, add its line to `scripts/cloud.jobs` and train as above. The name must be new, because the runner skips a name that already has a finished run. Each takes 4.3 to 5.7 hours, about 31 hours for all six. Whether the result is identical to the byte has not been tested.

```
configs/tino-adapter.json name=tino-adapter-cloud-again            seed=0 dtype=bfloat16 eval_token_budget=2048
configs/tino-distil.json  name=tino-distil-cloud-again             seed=0 dtype=bfloat16 eval_token_budget=2048
configs/tino-adapter.json name=tino-adapter-cloud-ck-s1-again      seed=1 dtype=bfloat16 eval_token_budget=2048 torch_grad_checkpoint=true
configs/tino-adapter.json name=tino-adapter-cloud-macstart-s1-again seed=1 dtype=bfloat16 eval_token_budget=2048 torch_grad_checkpoint=true mlx_start=true
configs/tino-distil.json  name=tino-distil-cloud-macstart-s1-again seed=1 dtype=bfloat16 eval_token_budget=2048 torch_grad_checkpoint=true mlx_start=true
configs/tino-distil.json  name=tino-distil-cloud-macstart-s2-again seed=2 dtype=bfloat16 eval_token_budget=2048 torch_grad_checkpoint=true mlx_start=true
```

## Your first job

**Part 1, now.** Read the five documents, set up, and run the checks above. Then send Patrick a short message: whether the checks pass, where the project stands, the open decisions, and whether you agree with Part 2 as the first experiment. **Then wait for Patrick's go-ahead.**

**Part 2, suggested, not yet approved, no training: does the "ask the 4B model when unsure" gain hold on fresh questions?** It is the largest gain on record and the cheapest to test. Five test suites exist that no choice was ever made on: 3,293 questions. The small models' answers to them are already saved; only the 4B model's answers are missing.

1. Saved answers: `runs/20261104-064327-suite-eval-phase2/predictions/`, one file per model and suite. The code that loads the suites is `scripts/eval_suites.py`.
2. Get the 4B model's probabilities for the same questions. The prompt must be the one in `tino/teacher.py`. On the Mac, the 4-bit model named in `configs/teacher-qwen3-4b.json` does this in about 20 minutes. On Linux, port the prompt to PyTorch with https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 in half precision. That needs about 8 GB of memory and perhaps one to two hours; it has not been tried.
3. Check the port first: on the transfer-v4 test questions the 4B should score about 74.5%, as in the saved teacher labels.
4. Combine the two exactly as `blend()` in `scripts/insights.py` does. Use the weight and confidence limit already chosen per seed, stored in `docs/insights/insights.json` under `blend`. Do not tune anything on the new suites.
5. The main comparison is the recipe `tino-distil-a025` (teacher weight 0.25, two seeds), alone against helped, averaged over the five suites. Write the expected gain into JOURNAL.md before looking.
6. If the gain holds, propose building it into `tino/api.py`. If not, correct finding 3 wherever it is stated.

**Part 3, suggested, needs its own go-ahead: can a small model learn to follow a kind of policy it has never seen?** Of the 15,576 training questions, 896 apply an everyday policy to a case, and they come from only eight kinds (return window, late fee, age limit and so on, 112 questions each). Would many kinds help?

One result speaks against it. The training set also has 1,680 artificial logic policies in 60 shapes, such as "approve when A or B, unless C". On shapes not seen in training, the 0.6B label recipe still scores 47 to 49%, where guessing gives 50%, and the 1.7B scores 59%. So variety alone may not be enough at this size. Test cheaply before training:

1. Write a generator, for example `scripts/make_rules.py`, with a fixed random seed. Training file: 56 kinds with 16 questions each (896): 16 of the existing questions from each of the eight old kinds, and 48 new kinds. Keeping the old kinds matters because decision-v7 tests four of them. Test file: 20 other new kinds with 20 questions each (400). Neither file may include deadline or authorization policies, which transfer-v4 tests. Mix yes/no, choice and score questions, and balance the answers.
   A record looks like this: `{"state": {"policy": "Returns are accepted only if ... within 45 days ...", "case": "Jonas bought a desk lamp on ..."}, "questions": {"decision": {"type": "noul", "instructions": "Is this return request within the policy window?", "label": true, "src": "rules_return_window"}}, "_meta": {"source": "rules", "family": "return_window", "id": "rules/return_window/0001"}}`. `noul` means yes/no. A choice question's label is the option's key; a score question's label is the level's index, from 0.
2. Score the public `tino-adapter` on the new test file; `scripts/torch_probes.py` shows how to run a model on Linux. This takes minutes. If it already gets about 80% or more, there is little to fix: stop and tell Patrick.
3. Teach `tino/data.py` to read a local JSONL file, and add a config key that swaps the training records whose `_meta.source` is `legacy_policy` for the new file. The total stays 15,576 questions. Record the file's SHA-256 in the run.
4. Write the expected result into JOURNAL.md, then run the smoke test.
5. Train the label recipe with the new file on seeds 0, 1 and 3, and the unchanged label recipe on the same seeds. Use `dtype=bfloat16 eval_token_budget=2048 torch_grad_checkpoint=true mlx_start=true` for all six. Avoid seed 2: it collapsed on the cloud, and that starting point is fragile. The unchanged runs are needed because the new test must be scored with their weights. Six runs take about 33 hours.
6. Compare on the new test file, on the deadline and authorization questions, and on all three standard test sets. Call it a finding only if it passes the rule in CLAUDE.md: the corrected interval excludes zero and every seed pair agrees in sign.
7. Write it up in JOURNAL.md and docs/insights/README.md, regenerate the index with `scripts/collect_results.py`, commit and push.

**After that:** the same number of questions from many more sources; training on cases where the deciding fact is missing; a gentler start to stop collapses. HANDOFF.md gives the reason and cost of each.

## What Patrick has decided

- The project moved to the cloud machine on December 23; new work happens there rather than on the Mac.
- The code is public under Apache-2.0, and so are the five models and the teacher labels.
- The final write-up of Phase 2 (the study planned in docs/PHASE2.md) waits: "not now", November 5.
- Patrick runs every login personally.
- Commits and pull requests carry no attribution lines.
- A journal entry is written for every working day.
- One repository per research project, no separate private one. Private models and data go to Hugging Face (December 28).

## What is waiting for Patrick

1. (Settled on December 28: the six cloud models are uploaded, privately.)
2. How far to repeat the older Mac runs on the cloud. The suggestion is to stop here and run new experiments; the rest would take well over 200 hours.
3. Whether to merge this branch into `main`, and also `claude/modest-goldberg-iqs7zf` (December 2, new model cards and social images): https://github.com/BrandeisPatrick/tino/tree/claude/modest-goldberg-iqs7zf
4. Whether to upload the weights of 58 other runs (15.3 GB, including all 1.7B models), which exist only on the Mac.
5. When to do the final Phase 2 write-up.
6. Which experiment comes first.

## What not to do

- Do not start full training runs, upload models or data, merge branches or open a pull request without Patrick's yes.
- Do not commit model weights, keys or private information. The repository is public.
- Do not enter credentials. Ask Patrick to do it.
- Do not replace the record of the collapsed run (`20261224-193500-tino-adapter-cloud-macstart-s2`) with a luckier one.
- Do not average cloud and Mac runs of the label recipe, and do not claim anything from a single run.
- Do not loosen the memory limits in `tino/guard.py`, and do not run two training jobs at once.
- Do not delete weights that exist nowhere else.
