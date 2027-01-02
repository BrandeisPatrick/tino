# Tino: how to train small decision models

A **decision model** reads a situation and typed questions, and gives a probability for every option in one pass. It writes no text, so there is nothing to parse.

**Looking for the released models?** Quick start, training on a Mac, results and citation are in [docs/RELEASED_MODELS.md](docs/RELEASED_MODELS.md). The weights are on [Hugging Face](https://huggingface.co/BrandeisPatrick).

English | [中文](README_zh.md)

## Question

Which makes the better small decision model: an ordinary LLM (a decoder) turned into one, or an encoder trained directly? And how good a one can we build? The full goal is in [plan/GOAL.md](plan/GOAL.md).

## Status

**The matched study is still on hold.** [Phase 1 readiness work](research/README.md) covers design, offline tooling and local checks on this draft branch. No model run is authorized. The nine original gates remain provisional. The [twelve fixes](plan/proposals.md) are proposals.

Finished before this plan: 107 recorded runs, failed ones included, and five released models. What they show is in [RESEARCH.md](RESEARCH.md) and [LESSONS.md](LESSONS.md). The present state is always in [HANDOFF.md](HANDOFF.md).

## Plan in short

- **A fair race:** an encoder and a decoder from the same family (Ettin, 400M), with the same data and the same training choices.
- **A stronger decoder beside it:** Qwen3-0.6B. It saw more text, so it does not judge the race.
- **Three things scored:** right answers, honest confidence, and the same answer when the options change order.
- **Then our own recipe:** the winners combined, tested once on data kept locked until then.
- **Six steps,** each with its own yes: build, pilot, main study, our recipe, a bigger size, a side study.

Settings, data and rules are in [plan/DESIGN.md](plan/DESIGN.md).

## Checkpoints

Nine questions that can change or end the paper. None has started. Each page has a prediction and a pass rule, written before any run.

1. [Is the question still open?](checkpoints/01-question-open.md)
2. [Can our test tell a good model from a bad one?](checkpoints/02-test-sharp.md)
3. [Is the race fair?](checkpoints/03-race-fair.md)
4. [Is luck small enough to see a winner?](checkpoints/04-luck-small.md)
5. [Which route wins?](checkpoints/05-route.md)
6. [Does the winner stay the winner?](checkpoints/06-winner-holds.md)
7. [Does our recipe beat the plain one?](checkpoints/07-our-recipe.md)
8. [How far does it carry?](checkpoints/08-carry.md)
9. [Would a stranger reach the same claims?](checkpoints/09-stranger.md)

## How to continue

1. Read [HANDOFF.md](HANDOFF.md): where we are, the next step, and what may not be started.
2. Read [AGENTS.md](AGENTS.md): the rules, for people and AI agents.
3. Read [plan/GOAL.md](plan/GOAL.md) and the page of the next checkpoint.
4. Run `python3 scripts/check_repo.py` before every commit. It flags an edited locked page, a changed log and a broken link.

## Layout

| Path | Holds |
|---|---|
| [HANDOFF.md](HANDOFF.md), [AGENTS.md](AGENTS.md) | The present state; the rules |
| [plan/](plan/GOAL.md) | [Goal](plan/GOAL.md), [design](plan/DESIGN.md), [data sources](plan/sources.json), [proposed changes](plan/proposals.md), locks and [old versions](plan/old/README.md) |
| [checkpoints/](checkpoints/README.md) | One page per question |
| [log/](log/README.md) | [Journal](log/journal.md), [runs](log/runs.md), [decisions](log/decisions.md); only added to |
| [work/](work/README.md) | Code and data: where they are, how to run and build |
| [paper/](paper/README.md) | Texts and figures |
| [.claude/skills/research/](.claude/skills/research/SKILL.md) | The research skill this project follows |
| [docs/](docs/TRACKING.md) | The released models, earlier phases, the evidence review, and a map of every file |
| `tino/`, `scripts/`, `configs/`, [`runs/`](runs/INDEX.md), `images/` | The library, scripts, recipes, every finished run, and figures |

Licence: [Apache-2.0](LICENSE).
