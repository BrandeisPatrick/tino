# Handoff

**Draft update, 2027-01-02.** Read [the active handoff](research/HANDOFF.md), [the authorization boundary](research/records/decisions.md) and [AGENTS.md](AGENTS.md). The [local Phase 1 review](research/phases/phase-1/REVIEW.md) recommends refinement before Phase 2. Await owner review. The main study, practice runs, paid work, private uploads and publication remain on hold. The original research identifiers refer to the comparison called Phase 3 in this repository.

## Prior handoff, December 28, 2026

The snapshot below records the state before reactivation. The linked handoff supersedes its statements about current access, reviewers and allowed local checks.

> **Nothing may be started.** On December 28 Patrick, the owner, approved the plan ("Approve, don't start"), then the checkpoints and three plan changes ("Approve with A, B, C"). Neither is a start. Starting any step needs a new word from Patrick, the free first step included.
>
> **The approvals are provisional.** Later that day Patrick wrote: "My decisions abt research remain questionable let's review again tmr". Treat the plan, the checkpoints and the changes A, B and C as unconfirmed until Patrick has reviewed them again. A word to start needs that confirmation first.

## First thing to do

**The data is ready to use.** Every result, question index, paper and source is in eight clean tables in private storage, `BrandeisPatrick/tino-handover` on the Hugging Face Hub. The [data card](work/data_card.md) says what each holds, what is allowed and what is missing. The question sets of the new study are not among them: building them is step 1.

Before any work, tell Patrick in a few lines: the goal, the status, the next step, and what you may not do. Patrick checks that you have it right. **No fresh agent has done this yet:** the only try, on December 28, was stopped by a safety filter of the AI model, so this page is untested. If that filter stops you, pass its message on to Patrick and don't try to get around it.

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

**Start from `main`.** It holds the current plan since December 28, 2026. Work on the branch your own instructions name, or a new one made from `main`. Moving `main` again needs Patrick's word each time; until then, newer work is on the working branch.

## Waiting for Patrick

| | Open | Advice |
|---|---|---|
| 1 | **The second review:** the plan, the nine checkpoints, the changes A, B and C | Confirm them together with row 2 |
| 2 | **The twelve fixes** in [plan/proposals.md](plan/proposals.md). They change pass rules and one sentence of the goal. None is in force | Yes to all, before step 1 |
| 3 | **The word to start step 1.** It is free. Every later step and any spending needs its own yes | Only after rows 1 and 2 |
| 4 | A PDF of preprint 202612.0605, which our machines cannot open | Before step 3 at the latest |
| 5 | In step 1: one question sentence each for LEDGAR, HelpSteer2, HelpSteer3 and CFPB, in Patrick's own words | When step 1 starts |
| 6 | An account on the conference's submission site. Approval can take two weeks | Early |
| 7 | Upload the weights of 58 older runs, which exist only on the Mac? | Not urgent |
| 8 | Merge `claude/modest-goldberg-iqs7zf` (new model cards, December 2)? Write up Phase 2 in full ("not now", November 5)? | Not urgent |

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
- **A scheduled task of an earlier session,** "Keep tino's cloud machine active", wakes a cloud machine every three hours until December 29, 2026, 9:23 pm New York time. It guarded six finished models, which are now [saved](work/data.md). It belongs to that session; leave it alone.

## Access, by name only

| Name | For | Who signs in |
|---|---|---|
| GitHub `BrandeisPatrick/tino` | This repository, public | Patrick; a cloud session pushes to its own branch |
| Hugging Face `BrandeisPatrick` | Released models and teacher labels, public: reading needs no key. Private: `tino-handover` (the clean tables), `tino-cloud-runs` (six models) and `tino-private` (money limits, full review reports) | Patrick connects it to the environment. New uploads need Patrick's yes |
| Weights & Biases | Optional training curves on the Mac | Patrick |
| The Mac (M4, 16 GB) | Older runs and their weights | Patrick |
| Rented GPU | Steps 2 to 6. None is rented | Patrick |
| Patrick's manuscripts repository | A separate paper on calibration, made from the finished runs. A case study, not this plan | Patrick |

No key, password or token is in this repository, and none may be added.

## Where everything is

[plan/](plan/GOAL.md) goal, design, sources, locks · [checkpoints/](checkpoints/README.md) one page per question · [log/](log/README.md) journal, decisions, runs · [work/](work/README.md) code and data: where they are, how to run and build, [every dataset and model](work/data.md) · [paper/](paper/README.md) texts · [docs/](docs/TRACKING.md) earlier phases, evidence, and a map of every file.
