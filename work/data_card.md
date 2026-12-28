---
pretty_name: Tino hand-over data
license: other
configs:
- config_name: questions
  data_files: data/questions.parquet
  default: true
- config_name: predictions
  data_files: data/predictions.parquet
- config_name: runs
  data_files: data/runs.parquet
- config_name: scores
  data_files: data/scores.parquet
- config_name: papers
  data_files: data/papers.parquet
- config_name: closest_studies
  data_files: data/closest_studies.parquet
- config_name: data_sources
  data_files: data/data_sources.parquet
- config_name: models
  data_files: data/models.parquet
---

# Tino hand-over data

Everything the Tino project has so far, in eight tidy tables, for the person or agent who takes over. Tino studies **decision models**: small models that read a situation and a typed question, and give a probability for every option. Start with `HANDOFF.md` in the public repository `BrandeisPatrick/tino`; this data set only spares you the digging.

**Private. Keep it so.** It is built by `scripts/build_handover.py` from that repository. It starts no new study: no model was trained or run for it.

## Tables

| Table | One row is | Rows | Use it to |
|---|---|---|---|
| `questions` | A question of `kev-suites`, the set behind all finished runs | 27,185 | Find a question, its source, licence, right answer and copies |
| `predictions` | One model's answer to one question | 403,869 | Compare models question by question without rerunning them |
| `runs` | A run, failed and stopped ones included | 107 | See the settings, the outcome and where the weights are |
| `scores` | A run's result on one test | 515 | Read accuracy, Brier and calibration error |
| `papers` | A paper of the evidence review | 119 | See what is known, and how the paper was checked |
| `closest_studies` | A study near our question | 10 | Check what is new about ours |
| `data_sources` | A public data set we looked at | 91 | Pick data: 44 are in the plan, with pinned versions, licence and traps |
| `models` | A model the plan names or Tino made | 28 | Find the pinned version, licence and checksum |

```python
import pandas as pd  # after signing in to an account that can read this data set
q, p = (pd.read_parquet(f"hf://datasets/BrandeisPatrick/tino-handover/data/{t}.parquet") for t in ("questions", "predictions"))
p = p[~p.repeat]                      # each question once
p.merge(q[["question_id", "licence_class", "share_correct"]], on="question_id")
```

## Columns that need a word

- `question_id` is suite/split/record/question and joins `questions` with `predictions`. `scored_in`, `training_run` and `run_id` join with `runs.id`.
- `gold` and `predicted` are positions in the list of options, from 0. Yes/no questions: 0 is no, 1 is yes.
- `logits` are the saved scores before the temperature; `p_gold` and `brier` come from them. Divide by `runs.temperature` first to get calibrated ones.
- `same_as` names the first question with the same text; `copy` says whether the options are in the same order. `repeat` marks answers to such copies.
- `tied`: two options share the top score after rounding, so the answer is a coin flip. Mostly collapsed runs.
- `written`, `written_correct`: only for the models that write their answer. Their recorded scores use these.
- `share_correct`: how many of the finished, full-size, not collapsed runs got the question right.
- `licence_class` and `allowed_use` were read by an AI from what each data set states. **Not legal advice.**

## Licence and allowed use

The tables hold our own numbers and notes, and no question texts. The texts are loaded from their pinned public source, named in `questions.file`.

| Class | Allowed here |
|---|---|
| free | Use and share, with credit |
| share-alike | Use; shared rows keep the same licence |
| non-commercial | Research tests only, never training |
| unclear, none stated | Research use here; do not hand out rows |

Of the 44 planned sources, 4 state no usable licence and 9 are unclear.

## Watch for

- **The old tests are used up.** `transfer-v4` and `transfer-v9` have been scored many times. They give hints, not new claims.
- **Copies inside the tests.** 60 of the 764 questions of the `transfer-v4` test are copies, 35 of them with the options in another order. `transfer-v9` contains all of `transfer-v4`. Counting copies as separate questions makes results look surer than they are.
- **30 question pairs in `transfer-v9`, and 30 in `transfer-r3`, have two different right answers on purpose:** the deciding fact was removed (`unknowable_…`). `copy_answer_differs` marks them.
- **Never average Mac and cloud runs** of one recipe (`runs.machine`).
- Patrick noted that Scienthoon has wrong labels in its source. Do not build on its scores.
- Nothing Claude wrote may train a model. The notes in `papers`, `closest_studies` and `data_sources` were written by AI agents, so they are for reading only.

## Checks passed

- Every prediction points at one question, and its right answer agrees with the source file: 403,869 of 403,869.
- Accuracy was computed again for 425 pairs of run and test: 394 match the record as they are, 31 once ties or written answers are counted as the run did, none differ.
- No situation from the old training set appears word for word in a scored question.

## What is missing

1. **The question sets for the new study.** They are step 1 of the plan, which has not started. `data_sources` is the list they will be built from.
2. **Four question sentences** only Patrick may write: LEDGAR, HelpSteer2, HelpSteer3, CFPB.
3. **The question texts themselves**, left out because many state no licence that allows a copy.
4. **Calibration scores of the older models.** Never saved, so their temperatures cannot be fitted again without the weights.
5. **Weights of 57 older runs.** Only on Patrick's Mac (`runs.weights`).
6. **A second reader for the papers.** One AI read each. One claim could not be checked and one was not supported. Newer papers are only in `docs/review/newest_work.md`.
7. Answers of the short test runs (`smoke`). They mean nothing and stay in the repository.

Teacher probabilities have their own public data set, `BrandeisPatrick/tino-teacher-labels`.
