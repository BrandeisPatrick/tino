<div align="center">

![tino: train your own decision model on a Mac mini](./images/banner.svg)

</div>

<div align="center">

[![GitHub Repo stars](https://img.shields.io/github/stars/BrandeisPatrick/tino?style=social)](https://github.com/BrandeisPatrick/tino/stargazers)
[![GitHub Code License](https://img.shields.io/github/license/BrandeisPatrick/tino)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/BrandeisPatrick/tino)](https://github.com/BrandeisPatrick/tino/commits/main)
[![GitHub pull request](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/BrandeisPatrick/tino/pulls)
[![Models](https://img.shields.io/badge/🤗-tino%20models-blue)](https://huggingface.co/BrandeisPatrick)

</div>

<div align="center">
  <h3>"Decide, don't generate."</h3>
</div>

<div align="center">

English | [中文](./README_zh.md)

</div>

* tino trains a **decision model** on one Mac in about **3 hours**, using **4 GB** of memory. The result is a **43 MB** adapter that answers a question in **50 to 85 ms**. No cloud GPU is needed.
* A decision model takes a state and typed questions (choice, score, yes/no) and returns a calibrated probability for every option in one forward pass. It writes no text, so there is nothing to parse.
* The whole pipeline is here: checksummed data loading, LoRA and full fine-tuning, distillation from a larger LLM, calibration, evaluation, and a memory guard that keeps the Mac usable while it trains. The library is about 1,000 lines of Python on [MLX](https://github.com/ml-explore/mlx).
* Five trained models and the teacher labels are public on Hugging Face. All 86 runs behind the numbers are in this repository, including the ones that failed.
* tino is also a research record: four questions, hypotheses written before the runs, paired significance tests, and nine lessons.

> Note: every number here was measured on an Apple M4 with 16 GB of unified memory, the chip and memory of the base Mac mini. "3 hours" is two epochs of the `tino-adapter` recipe on Qwen3-0.6B. Time per question is from batched evaluation: 52 ms on the new-source test set, 85 ms on the longer trained-source questions.

---

<div align="center">

![How a decision model works](./images/how-it-works.svg)

</div>

---

# 📌 Introduction

Many calls to a large language model are decisions: route this ticket, approve this refund, flag this message. A chat model answers them by writing text that you then parse. A decision model reads the options and returns their probabilities directly, which is faster and gives you a number to set a threshold on.

tino builds one from a small open decoder, [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-Base), following the design of [Jev](https://openrouter.ai/blog/insights/what-is-jev/) and its open reimplementation [Kev](https://github.com/jaredpalmer/kev). It then asks which way of training works best on a 16 GB Mac.

#### 🎉 This project includes

- The library [`tino/`](tino/): input format, model and pointer head, data loading, metrics, distillation loss, memory guard and an inference API.
- Three recipes in [`configs/`](configs/): a LoRA adapter, a full fine-tune, and distillation from an LLM teacher.
- A generative counterpart of the same model that writes its answer ([`scripts/train_gen.py`](scripts/train_gen.py)), to compare deciding with writing.
- A job queue and a memory guard built for one 16 GB machine.
- Every run's config, logs and results in [`runs/`](runs/INDEX.md), with per-question predictions for the trained models.
- The write-ups: [RESEARCH.md](RESEARCH.md), [LESSONS.md](LESSONS.md) and the [article draft](paper/article.md).

#### 📝 Changelog

<details>
<summary> <b>2026-12-02</b> </summary>

- The five models and the teacher labels are public on Hugging Face.
- Apache-2.0 license, new README in English and Chinese.

</details>

<details>
<summary> <b>2026-11-05</b> </summary>

- Phase 2 finished: third seeds, 1.7B models, teachers at 1.7B and 8B.
- The generative counterpart at 0.6B and 1.7B.

</details>

<details>
<summary> <b>2026-10-28</b> </summary>

- Repository made public, article draft with nine figures.
- Five models trained between October 22 and 25, with the nine lessons.

</details>

#### 🎉 Released models

| Model | Recipe | File | Trained sources | New sources |
|---|---|---|---|---|
| [`tino-distil`](https://huggingface.co/BrandeisPatrick/tino-distil) ⭐ | LoRA, loss half on gold labels, half on a Qwen3-4B teacher | 43 MB | 0.808 | 0.636 |
| [`tino-adapter`](https://huggingface.co/BrandeisPatrick/tino-adapter) | LoRA, gold labels | 43 MB | 0.810 | 0.613 |
| [`tino-finetuned`](https://huggingface.co/BrandeisPatrick/tino-finetuned) | full fine-tune | 2.1 GB | 0.810 | 0.618 |
| [`tino-adapter-post`](https://huggingface.co/BrandeisPatrick/tino-adapter-post) | LoRA on post-trained Qwen3-0.6B | 43 MB | 0.810 | 0.615 |
| [`tino-distil-a1`](https://huggingface.co/BrandeisPatrick/tino-distil-a1) | LoRA, teacher labels only | 43 MB | 0.750 | 0.671 |

Test accuracy of the released weights (seed 0). Seeds differ by up to 5 points on new sources, so read the table together with the seed plot under Evaluation. For reference, Kev-0.6B reports 0.808 and 0.642 on its model card. ⭐ `tino-distil` is the default pick: its raw probabilities are already calibrated. Exact Hub revisions are in [docs/MODELS.md](docs/MODELS.md).

# 📌 Quick Start

<details>
<summary>Hardware and software used (for reference)</summary>

* Apple M4, 16 GB unified memory. Training needs an Apple silicon Mac.
* macOS 27
* Python 3.12, [uv](https://docs.astral.sh/uv/)
* mlx 0.32.3, mlx-lm 0.32.0

</details>

## Step 0

```bash
git clone https://github.com/BrandeisPatrick/tino && cd tino
uv sync
```

## Ⅰ 🚀 Use a released model

```python
from tino.api import Decider

d = Decider.load("BrandeisPatrick/tino-distil")
print(d.decide({
    "state": "Customer message: I was charged twice for the same order. "
             "Please reverse one of the charges today.",
    "questions": {
        "topic": {"type": "choice", "instructions": "What is this message about?",
                  "criteria": {"billing": None, "shipping": None, "account": None, "technical": None}},
        "urgent": {"type": "noul", "instructions": "Does the customer ask for action today?"},
        "mood": {"type": "score", "instructions": "How satisfied is the customer?",
                 "criteria": ["very dissatisfied", "dissatisfied", "neutral", "satisfied", "very satisfied"]},
    },
}))
```

Save it as `demo.py` and run `uv run python demo.py`. The first call downloads the base model (1.2 GB) and the adapter (about 50 MB). The real output, reformatted:

```python
{'answers': {
    'topic': {'type': 'choice', 'choice': 'billing', 'confidence': 0.5829,
              'probabilities': {'billing': 0.6871, 'shipping': 0.0601, 'account': 0.0491, 'technical': 0.2036}},
    'urgent': {'type': 'noul', 'noul': 0.9503},
    'mood': {'type': 'score', 'score': 1.1692, 'confidence': 0.4563,
             'legend': {'0': 'very dissatisfied', '1': 'dissatisfied', '2': 'neutral',
                        '3': 'satisfied', '4': 'very satisfied'},
             'probabilities': {'0': 0.2416, '1': 0.4865, '2': 0.1742, '3': 0.0566, '4': 0.0412}}},
 'state_truncated': False}
```

| Question type | You give | You get back |
|---|---|---|
| `choice` | named options, each with an optional description | the top option, a probability per option, a confidence |
| `noul` (Jev's name for yes/no) | a yes/no question | the probability of yes |
| `score` | an ordered list of levels | the expected level, a probability per level, a confidence |

## Ⅱ 🛠️ Train your own

### 1' Smoke test

```bash
uv run python scripts/train.py --config configs/tino-adapter.json --smoke --no-sync
```

This runs the whole pipeline on 240 questions in about ten minutes. The data and the base model download on first use.

### 2' Train

```bash
caffeinate -i nice -n 10 uv run python scripts/train.py --config configs/tino-adapter.json --no-sync
```

| Recipe | Config | Time | Peak memory | File |
|---|---|---|---|---|
| LoRA adapter, gold labels | `configs/tino-adapter.json` | 3.2 h | 4.05 GB | 43 MB |
| Distilled adapter ⭐ | `configs/tino-distil.json` | 3.3 h | 4.04 GB | 43 MB |
| Full fine-tune | `configs/tino-finetuned.json` | 3.0 h | 6.90 GB | 2.1 GB |

Time and memory are means over three seeds each.

<details>
<summary>Notes: tracking, overrides, a 1.7B model</summary>

* Without `--no-sync`, each run commits its record under `runs/` and pushes it at every evaluation. That is how this repository tracks its own runs; in your clone, keep the flag.
* Training refuses to start from uncommitted code, so a run can always be traced to a commit. `--allow-dirty` skips the check.
* Any top-level config key can be overridden: `--set seed=1 epochs=1`. Nested values take JSON.
* The same recipe on Qwen3-1.7B takes 5.9 hours and 4.90 GB:

```bash
uv run python scripts/train.py --config configs/tino-adapter.json --no-sync --set name=tino-adapter-1.7b \
  base_model=Qwen/Qwen3-1.7B-Base base_revision=ea980cb0a6c2ae4b936e82123acc929f1cec04c1 \
  dtype=bfloat16 eval_token_budget=2048
```

* For several jobs, put one command per line in `queue/pending.txt` and run `caffeinate -i nice -n 10 bash scripts/queue_run.sh`. One job runs at a time.

</details>

### 3' Use your model

```python
d = Decider.load("checkpoints/<run-id>/publish")
```

# 📌 Data

Training and evaluation use [`jaredpalmer/kev-suites`](https://huggingface.co/datasets/jaredpalmer/kev-suites), pinned to one revision. Every file is checked against its manifest checksum on load.

| Suite | What it holds | Questions |
|---|---|---|
| `decision-v7` | ten public datasets plus generated policy and rule records ("trained sources") | 15,576 train, 1,468 development, 1,148 calibration, 1,440 test |
| `transfer-v4` | sources never trained on ("new sources") | 764 development, 764 test |
| `transfer-v9` | `transfer-v4` plus MMLU-Pro, buried evidence and unknowable records ("hardest") | 1,264 test |

One record is a state and its questions:

```json
{"state": "Order placed 9 days ago, delivered 2 days later. Returns accepted within 14 days of delivery.",
 "questions": {"returnable": {"type": "noul", "instructions": "Can this order still be returned?", "label": true}}}
```

<details>
<summary>Teacher labels and your own data</summary>

* **Teacher labels.** Distillation reads [`BrandeisPatrick/tino-teacher-labels`](https://huggingface.co/datasets/BrandeisPatrick/tino-teacher-labels): the option log-probabilities of 4-bit Qwen3 teachers (1.7B, 4B, 8B). Questions with more than 26 options have none and keep their gold labels: 1,000 of the 15,576 training questions. To label with another teacher, copy `configs/teacher-qwen3-4b.json`, point `labels_repo` at a dataset under your own Hugging Face account, and run `scripts/label_teacher.py`. Then set `labels_repo` and `labels_revision` in your distillation config.
* **Your own data.** The loader in [`tino/data.py`](tino/data.py) reads `kev-suites` only. Training on your own questions needs a small change there to read your JSONL files in the record format above. A built-in option is not written yet.

</details>

# 📌 Model

The backbone reads one row per question:

```text
<STATE> state  <Q> question  (<OPT> option </OPT>) × K  <DECIDE>
```

A pointer head scores the hidden state at each `</OPT>` against the one at `<DECIDE>`. A softmax over those K scores gives the probabilities, so the model handles any number of options. The delimiters reuse rarely used Qwen special tokens, so no embedding rows are added. A temperature fitted on a calibration split corrects what mis-calibration remains.

| | tino 0.6B | tino 1.7B |
|---|---|---|
| Base | `Qwen/Qwen3-0.6B-Base` | `Qwen/Qwen3-1.7B-Base` |
| Layers, hidden size | 28, 1,024 | 28, 2,048 |
| Trained weights, LoRA rank 16 plus head | 10.6M | 18.5M |
| Trained weights, full fine-tune | 441M | not run |
| Pointer head width | 256 | 256 |

# 📌 Experiments

## Ⅰ Training cost

![Training cost of each recipe](./images/cost.svg)

Every recipe fits in 16 GB with room to spare. The adapter's own peak is 4 GB of MLX memory.

## Ⅱ One training run

![Loss, development accuracy and free memory during one run](./images/training.svg)

Two epochs take 2,881 steps. In this run free memory never fell under 58%. Other apps can push it lower, which is what the guard is for.

<details>
<summary>Recipe details</summary>

| | |
|---|---|
| Adapter | LoRA rank 16, scale 2.0, dropout 0.05, on all seven attention and MLP projections of every layer |
| Optimizer | AdamW, peak learning rate 1e-4 (LoRA) and 2e-4 (head), 5% warmup, cosine decay to 10% |
| Batches | grouped by length, at most 2,048 padded tokens per step |
| Selection | best development accuracy, checked four times per epoch |
| Distillation | loss = α · KL(teacher ‖ student) + (1 − α) · cross-entropy on gold labels, α = 0.5 |
| Full fine-tune | every transformer layer with Adafactor, embeddings frozen |

</details>

# 📌 Evaluation

## Ⅰ Accuracy

![Test accuracy of every recipe, one dot per seed](./images/accuracy.svg)

* On trained sources, the full fine-tune, the adapter and the half-teacher adapter all land at about 0.81.
* On new sources the same recipe moves by up to 5 points between seeds, more than any gap between the 0.6B recipes.
* Size helps everywhere: the 1.7B adapter beats the 0.6B one by 3 to 4 points on every test set.

## Ⅱ Calibration

<div align="center">
<img src="./images/calibration.svg" alt="Reliability diagram: distilled model against gold-label adapter" width="460">
</div>

A model trained on gold labels alone is over-confident. Mixing a teacher's probabilities into the training target fixes that at the same in-domain accuracy: raw calibration error on new sources falls from 0.128 to 0.045.

## Ⅲ Deciding against writing

![Accuracy against seconds per question for decision and generative models](./images/speed.svg)

The same backbone, data and adapter were also trained to write the answer. At 0.6B, deciding in one pass is 2.0 points more accurate and 3.4 times faster. At 1.7B, one of the two generative seeds diverged in training; none of the three decision seeds did.

## Ⅳ Nine lessons

1. Full fine-tuning and adapters reach the same accuracy. Choose on cost.
2. The random seed moves accuracy more than the training method does.
3. On unfamiliar questions, model size sets the ceiling, not the recipe.
4. Distillation transfers calibration, not knowledge.
5. More weight on the teacher trades in-domain accuracy for a little transfer.
6. With 4,000 questions, 6 of 21 LoRA runs failed. A failed run is easy to spot: its log-loss sits at the value for guessing.
7. Reasoning before answering adds 3 to 4 points and takes about 100 times longer.
8. Every model is weak on score questions.
9. On 16 GB, memory bugs decided what could run, not hyperparameters.

Each lesson and the table behind it is in [LESSONS.md](LESSONS.md). The research questions and significance tests are in [RESEARCH.md](RESEARCH.md).

# 📌 Others

## 🛡️ Machine safety

[`tino/guard.py`](tino/guard.py) checks memory before every step and caps MLX at 10 GB. It pauses the run under 25% free memory. It stops the run cleanly, keeping the best checkpoint, under 12% free, on 6 GB of swap growth, or after 30 minutes paused.

## 🗂️ Repository map

<details>
<summary>Where everything lives</summary>

| Path | What it holds |
|---|---|
| [HANDOFF.md](HANDOFF.md) | Taking part or taking over? Where the project is, the next step and what is still open. Rules in [AGENTS.md](AGENTS.md) |
| [plan/](plan/goal.md), [checkpoints/](checkpoints/README.md) | The current goal and design, and the research questions in order |
| [RESEARCH.md](RESEARCH.md) | The research questions, the protocol, every experiment and the answers |
| [LESSONS.md](LESSONS.md) | The nine lessons, each with its table |
| [docs/PHASE2.md](docs/PHASE2.md) | The Phase 2 plan and the hypotheses written before the runs |
| [paper/article.md](paper/article.md) | The article draft and its figures |
| [log/](log/README.md) | The journal, one entry per working day, and the decisions |
| [runs/INDEX.md](runs/INDEX.md) | Every run: kind, how it ended, key numbers, where its weights are |
| [docs/MODELS.md](docs/MODELS.md) | Published models and datasets with Hub revisions |
| [docs/TRACKING.md](docs/TRACKING.md) | How the repository is organized and how to add an experiment |
| [docs/ENGINEERING.md](docs/ENGINEERING.md) | What broke, the symptom, the fix and the commit |
| [images/](images/) | The figures on this page, rebuilt from the run records by `scripts/readme_figures.py` |
| `configs/`, `scripts/`, `tino/` | Recipes, training and evaluation scripts, and the library |

</details>

## ⚠️ Limits

* These are 0.6B models. Accuracy on questions unlike the training data is much lower than on trained sources.
* They do not do date arithmetic. Asked whether an order placed 40 days ago was still inside a 14-day return window, `tino-distil` answered yes at 0.87. On the 40 held-out deadline questions it picked the middle of three levels every time and got 0.25.
* Score questions reach about 50% exact-level accuracy on trained sources and less on new ones.
* The training data is English.
* The 1.7B weights are not on the Hub yet.

# 📌 Acknowledgments

* [Kev](https://github.com/jaredpalmer/kev) (Apache-2.0): the input layout, delimiter tokens, rendering rules and pointer head, reimplemented here for MLX, and the `kev-suites` data.
* [Jev](https://openrouter.ai/blog/insights/what-is-jev/) by TypeSafe: the decision-model idea and the answer shapes.
* [Qwen3](https://github.com/QwenLM/Qwen3), [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm).
* [MiniMind](https://github.com/jingyaogong/minimind): the layout of this page.

# 🎓 Citation

```bibtex
@misc{li2026tino,
  title        = {Small decoders as decision models: full fine-tuning, adapters and
                  distillation from an autoregressive teacher on a 16 GB laptop},
  author       = {Li, Patrick},
  year         = {2026},
  month        = oct,
  howpublished = {\url{https://github.com/BrandeisPatrick/tino}},
  note         = {Draft v0.1}
}
```

# ⚖️ License

This repository is licensed under the [Apache-2.0 License](LICENSE).
