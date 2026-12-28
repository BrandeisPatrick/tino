# Handoff

The present state of tino, for anyone who takes over with only this repository. Kept current; brought up to date December 28, 2026. The rules are in [AGENTS.md](AGENTS.md).

> **Nothing may be started.** On December 28 Patrick, the owner, approved the plan ("Approve, don't start"), then the checkpoints and three plan changes ("Approve with A, B, C"). Neither is a start. Starting any step needs a new word from Patrick, the free first step included.
>
> **The approvals are provisional.** Later that day Patrick wrote: "My decisions abt research remain questionable let's review again tmr". Treat the plan, the checkpoints and the changes A, B and C as unconfirmed until Patrick has reviewed them again. A word to start needs that confirmation first.

## Where we are

Tino is about **decision models**: small models that read a situation and typed questions, and give a probability for every option in one pass, writing no text. We want to train the best small one we can, and write a paper that shows how. In one line: is it better to turn an ordinary LLM (a decoder) into one, or to train an encoder directly?

```mermaid
flowchart LR
    P["Plan<br/>APPROVED"] --> S1["1. Code, data,<br/>4 practice runs<br/>NOT STARTED"]
    S1 --> S2["2. Pilot<br/>64 runs"]
    S2 --> S3["3. Two routes<br/>128 runs"]
    S3 --> S4["4. Our recipe,<br/>locked test<br/>94 runs"]
    S4 --> S5["5. Bigger size<br/>6 runs"]
    S5 --> S6["6. Side study<br/>80 runs"]
```

| Part | State |
|---|---|
| Phases 1 and 2: 107 recorded runs, smoke tests and stopped runs included | Done |
| Evidence review: 119 papers, 89 data sets | First pass done, one AI reader per paper: [docs/review/](docs/review/README.md) |
| Goal and design | Approved provisionally, locked: [plan/GOAL.md](plan/GOAL.md), and version 2 of [plan/DESIGN.md](plan/DESIGN.md) |
| Nine research checkpoints | Approved provisionally, locked, not started: [checkpoints/](checkpoints/README.md). Two reviewers want fixes first: [plan/proposals.md](plan/proposals.md) |
| Phase 3 code, data, runs, paper text | Not started. Nothing exists yet |

What the finished runs say, in short. Numbers and tests are in [RESEARCH.md](RESEARCH.md), [docs/insights/](docs/insights/README.md) and the recheck in [docs/review/tino_recheck.md](docs/review/tino_recheck.md).

- An adapter (43 MB) does about as well as tuning the whole model (2.1 GB) at full data size.
- Learning from a bigger model's probabilities fixes overconfidence, not accuracy. One fitted temperature does most of the same.
- Asking a 4B model when unsure helps. About a third of that gain comes from choosing which questions to ask.
- A bigger model is better on the sources it was trained on. On new sources that is not settled.
- No recipe has clearly beaten the plain adapter on new sources. Luck between runs is large, up to 5 points.

## Next step

| If | Do |
|---|---|
| Patrick has not said to start (**today**) | Launch nothing. Reading, checking and fixing documents is fine |
| Patrick approves a change to a locked page | Follow the drift rules in [AGENTS.md](AGENTS.md): record the words, lock the page, or write a new version |
| Patrick says to start step 1 | Do task A of [work/build.md](work/build.md), then the others in order. Each has a check to pass |
| You find a paper with the same comparison | Stop and tell Patrick |

Work on the branch `bp/eloquent-brown-ovy4dh`, or on the branch your own instructions name, started from it. `main` still shows the state of December 2, with the old front page, until Patrick says to put this branch on it. It can be moved forward without a conflict.

## Waiting for Patrick

1. **Whether this branch goes on `main`,** so that visitors see the current plan. On December 28 Patrick asked for all research repositories to be public, clean, in one format and with the skill included; that is done here, on this branch.
2. **The second review of the decisions of December 28:** the plan, the nine checkpoints, the changes A, B and C, and with them the twelve fixes below.
3. The word to start step 1. Every later step and any spending needs its own yes.
4. The twelve fixes in [plan/proposals.md](plan/proposals.md). They change pass rules and one sentence of the goal. None is in force.
5. A private upload of the six cloud models (see What still runs).
6. A PDF of preprint 202612.0605, which our machines cannot open.
7. In step 1: one question sentence each for LEDGAR, HelpSteer2, HelpSteer3 and CFPB, in Patrick's own words.
8. Before submission: an account on the conference's submission site. Approval can take two weeks.

Older, not urgent: whether to upload the weights of 58 other runs (15.3 GB, all 1.7B models among them), which exist only on the Mac; whether to merge `claude/modest-goldberg-iqs7zf` (new model cards, December 2); the final Phase 2 write-up ("not now", November 5).

An answer to one is not an answer to the others.

## What not to do

- Don't start, rent, pay, upload, open a pull request or merge without Patrick's word for exactly that.
- Don't edit a locked page or an old log entry, and don't open the locked test early.
- Don't train on anything Claude wrote, or on `kev-suites` question wording.
- Don't rerun a failed run to replace its record. The collapsed run `20261224-193500-tino-adapter-cloud-macstart-s2` stays.
- Don't touch scheduled tasks or machines of other sessions.

The full rules, with the limits for the Mac, are in [AGENTS.md](AGENTS.md).

## Traps

**Data**
- `huggingface.co/api/.../refs/convert/parquet` gives 404 from the cloud machine. The same files load by the commit in [plan/sources.json](plan/sources.json). `datasets-server.huggingface.co` is blocked there.
- TabFact and QuAC are long: about 92% of their questions fit 1,024 Qwen tokens. In HelpSteer3 only about 40% fit. The 17 other sources counted so far are at 97% or more. Not counted yet: CFPB, DICES, Amazon ESCI, Civil Comments, and the usual short ones.
- The public test splits of CommonsenseQA and MedMCQA have no answers.
- `transfer-v9` contains all of `transfer-v4`, and both have been read many times. Do not use them for a new claim.

**Runs**
- **The cloud machine's processor changes between days, and with it the speed.** With `amx_bf16` in `lscpu`, half precision (bf16) was about twice as fast as full precision (fp32). Without it, about five times slower. Look before choosing `dtype`, and keep one precision for both sides of a comparison.
- Seed 2 of the old label recipe collapsed in 2 of 8 tries. Watch the first evaluation: a log-loss equal to guessing means collapse.
- One seed trained twice, changing only the precision, differed by 4.8 points on `transfer-v4`.
- `scripts/train_torch.py` commits and pushes to the current branch at every evaluation unless `--no-sync` is given. A resumed run can have the same step twice in `train_log.jsonl`; use the last one.
- `scripts/think_eval.py` cannot resume.

**Repository**
- `checkpoints/` holds the research pages and, ignored by git, the model weights of runs. Never clear it as a whole.
- Cloud clones are shallow. Run `git fetch --unshallow` before trusting the history part of `scripts/check_repo.py`.
- [RESEARCH.md](RESEARCH.md), [LESSONS.md](LESSONS.md) and the old [article](paper/article.md) quote two-seed means and call 1,000 questions too few to train on; a second full fine-tune did train. [The released-models page](docs/RELEASED_MODELS.md) counts 86 runs.
- Run records from December name `JOURNAL.md`. It is now [log/journal.md](log/journal.md).

## What still runs

- **Nothing of Phase 3.** No training, no rental.
- **A cloud machine of an earlier session** holds the only copy of six finished models. That session's scheduled task "Keep tino's cloud machine active" wakes it every three hours until **December 29, 2026, 9:23 pm New York time**. After that they may be lost. Their scores and predictions are safe in `runs/`. List and checksums: [work/README.md](work/README.md).

## Access, by name only

| Name | For | Who signs in |
|---|---|---|
| GitHub `BrandeisPatrick/tino` | This repository, public | Patrick; a cloud session pushes to its own branch |
| Hugging Face `BrandeisPatrick` | Released models and teacher labels, public. Reading needs no key | Patrick, for every upload |
| Weights & Biases | Optional training curves on the Mac | Patrick |
| The Mac (M4, 16 GB) | Older runs and their weights | Patrick |
| Rented GPU | Steps 2 to 6. None is rented | Patrick |
| Patrick's manuscripts repository | A separate paper on calibration, made from the finished runs. A case study, not this plan | Patrick |

No key, password or token is in this repository, and none may be added.

## Where everything is

[plan/](plan/GOAL.md) goal, design, sources, locks · [checkpoints/](checkpoints/README.md) one page per question · [log/](log/README.md) journal, decisions, runs · [work/](work/README.md) code and data: where they are, how to run and build · [paper/](paper/README.md) texts · [docs/](docs/TRACKING.md) earlier phases, evidence, and a map of every file.
