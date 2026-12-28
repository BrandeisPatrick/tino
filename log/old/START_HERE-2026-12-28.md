# Start here

> **Out of date since later on December 28, 2026.** The current page is [HANDOFF.md](../../HANDOFF.md).

For anyone, person or AI agent, who picks up **tino** with no earlier context. Written December 28, 2026.

> **Approved, not started.** On December 28, 2026, Patrick, the owner, approved the plan below as a whole, in these words: "Approve, don't start". **So launch nothing yet:** no training (practice runs included), no building of step 1, no rented computer, no paid service, no upload of models, no pull request and no merge. The start needs a new word from Patrick.

## What we are doing

Many calls to a large language model are really decisions: route this ticket, approve this refund. A **decision model** reads a situation and typed questions, and gives a probability for every option in one pass. It writes no text.

**The goal: train the best small decision model we can, and write a paper that shows how.** The paper compares two routes:

```mermaid
flowchart LR
    D["Route 1: a decoder<br/>an ordinary LLM, built to write"] --> H["Same questions<br/>Same training choices"]
    E["Route 2: an encoder<br/>built to read"] --> H
    H --> C["Compare: right answers,<br/>confidence, consistency"]
    C --> R["Our own recipe,<br/>from what wins"]
    R --> L["Locked test,<br/>opened once"]
    H -.-> S["Side study: does training on<br/>one category carry over?<br/>And next to ordinary LLMs?"]
```

## Where it stands

| | State on December 28, 2026 |
|---|---|
| Phase 1 and 2: 107 recorded runs of Qwen3-0.6B and 1.7B | **Done.** Results in [HANDOFF.md](HANDOFF-2026-12-26.md) |
| Evidence review: 119 papers, 89 data sets, closest studies | **Done, first pass.** One AI reader per paper, no second reader. [docs/review/](../../docs/review/README.md) |
| Recheck of every headline number, and the five setup checks | **Done, all pass.** [docs/review/tino_recheck.md](../../docs/review/tino_recheck.md) |
| Phase 3 plan, second version | **Approved December 28, not started.** [docs/PHASE3.md](../../plan/design.md), and in short [GOAL.md](../../plan/goal.md) |
| Phase 3 code, data, runs, results | **Not started.** Nothing exists yet |

What the finished runs say, in short:

- A bigger model is better on the sources it was trained on. On new sources that is not settled.
- An adapter (43 MB) does about as well as tuning the whole model (2.1 GB) at full data size.
- Learning from a bigger model's probabilities fixes overconfidence, not accuracy. One fitted temperature does most of the same.
- Asking a 4B model when unsure helps. About a third of that gain comes from choosing which questions to ask.
- No training recipe has clearly beaten the plain adapter on new sources. Luck between runs is large, up to 5 points.

## What is decided, and what waits for Patrick

| | State |
|---|---|
| The plan in [docs/PHASE3.md](../../plan/design.md) | **Approved** December 28, as a whole |
| Replacing the training questions' wording, which came from an AI coding assistant, with templates written by people | **Approved** December 28, as part of the plan |
| Starting step 1: code, data and four practice runs on the cloud machine | **Waiting.** "Don't start" |
| Each later step, and any spending | **Waiting.** One yes per step |
| Uploading the six cloud models to a private place | **Waiting.** They exist only on another session's temporary machine, whose keep-alive ends on **December 29, 9:23 pm New York time**. Their scores and predictions are already in this repository |
| One question sentence each for LEDGAR, HelpSteer2, HelpSteer3 and CFPB, in Patrick's own words | **Needed** in step 1 |

An answer to one is not an answer to the others. When Patrick answers, write it here and in **Now** in [JOURNAL.md](../journal.md), with the date.

## The steps, and what each needs

```mermaid
flowchart LR
    P["Plan<br/>APPROVED"] --> S1["1. Code, data,<br/>4 practice runs<br/>NOT STARTED"]
    S1 --> S2["2. Speed test<br/>and pilot<br/>64 runs"]
    S2 --> S3["3. Two routes<br/>128 runs"]
    S3 --> S4["4. Our recipe,<br/>locked test<br/>94 runs"]
    S4 --> S5["5. Bigger sizes<br/>6 runs"]
    S5 --> S6["6. Side study<br/>80 runs"]
```

Every arrow is a stop, the first one included: show the results, then wait for Patrick's yes. Steps 2 to 6 need a rented GPU, which is a separate yes with its own spending cap. The cost estimate is with Patrick and is not kept in this public repository.

## If you are picking this up

1. Read, in this order: this page, [CLAUDE.md](../../CLAUDE.md) (binding rules), **Now** in [JOURNAL.md](../journal.md), [docs/PHASE3.md](../../plan/design.md) (what and why), [docs/PHASE3_BUILD.md](../../work/build.md) (how, step by step, with checks).
2. Work on the branch `bp/eloquent-brown-ovy4dh`, or on the branch your own instructions name, started from it. `main` is far behind.
3. Look at **What is decided, and what waits for Patrick**. Then:

| If | Do |
|---|---|
| Patrick has not said to start (the state today) | Launch nothing. Reading, checking and fixing the documents is fine |
| Patrick says to start | Start with task A of step 1 in [docs/PHASE3_BUILD.md](../../work/build.md). Do the tasks in order; each has a check to pass |
| Patrick changes the plan | Change [docs/PHASE3.md](../../plan/design.md) first, with a journal entry, then the build guide |
| You find a paper that does the same comparison | Stop and tell Patrick |

4. At the end of the day: a [JOURNAL.md](../journal.md) entry, **Now** and this page's status table brought up to date, commit, push.

## Rules that are easy to break

- **Nothing Claude wrote may train a model:** no questions, options, labels or rewordings. Templates written by people are cut by code and never reworded.
- **The locked test is opened once**, in step 4. Before that nobody scores a model on it, except the one check of guess levels that the build guide describes.
- **The claim rules were fixed before any run.** Do not change them after seeing results.
- One training job at a time per machine. Never loosen the memory limits in `tino/guard.py`.
- Never average Mac and cloud runs of one recipe. Never claim anything from a single run.
- Keep failed and null results.
- Patrick enters every login and key. Commits and pull requests carry no attribution lines.
- This repository is public. Keep costs, private pages, email addresses and review notes out of it.

## Where everything is

| You want | File |
|---|---|
| The approved goal, on one page | [GOAL.md](../../plan/goal.md) |
| The design, the rules, the data, the 18 methods | [docs/PHASE3.md](../../plan/design.md) |
| Build tasks, run lists, checks, open details, traps | [docs/PHASE3_BUILD.md](../../work/build.md) |
| Every data source and model, pinned to a version | [docs/phase3_sources.json](../../plan/sources.json) |
| How likely the design is to find a real gap | [scripts/phase3_power.py](../../scripts/phase3_power.py) |
| The papers behind the design | [docs/review/](../../docs/review/README.md) |
| What happened each day | [JOURNAL.md](../journal.md) |
| Earlier results, how to run the current code, the six cloud models | [HANDOFF.md](HANDOFF-2026-12-26.md), written December 26 |
| Every run | [runs/INDEX.md](../../runs/INDEX.md) |
| What every other file is | [docs/TRACKING.md](../../docs/TRACKING.md) |

A separate paper on calibration, made from the finished runs, is kept in a separate repository of Patrick's. It is one case study and not this plan.
