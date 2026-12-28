# Phase 3: two routes to a small decision model

**Version 2, December 28, 2026. Approved by Patrick, not started.** Patrick approved version 1 as a whole ("Approve, don't start"), and later that day the nine [checkpoints](../checkpoints/README.md) and three changes ("Approve with A, B, C"). Nothing here has run, and nothing runs before Patrick says to start. [Version 1](old/design-v1.md) is kept.

| Change | What is new in version 2 |
|---|---|
| A | The main study runs one repeat at a time, with a look at the run-to-run spread after two |
| B | When the locked test is opened, the ten full-size Ettin runs are scored on it too, shown and not claimed |
| C | The bigger size is 1.7B only, with the starting recipe beside ours. Nothing is trained at 4B |

Two independent AI critics backed version 1; they did not see the changes. An earlier draft, a transfer study, is in git history; it is now the side study. The evidence is in [docs/review/](../docs/review/README.md). How to build it, task by task, is in [work/build.md](../work/build.md). New to the project? Start at [HANDOFF.md](../HANDOFF.md).

## Question

What makes the better small decision model: an ordinary LLM (a decoder) turned into one, or an encoder trained directly? And how good a one can we build?

## Scores

| Score | How | Use |
|---|---|---|
| Right answers | Accuracy on new sources, every source counting the same, next to guessing | Claimed |
| Confidence | Brier after one temperature, fitted on the run's own training sources; the score before and calibration error beside it | Claimed |
| Consistency | Share of questions right in every option order tried; changed answers and rewording beside it. A gap counts only if both point the same way | Claimed |
| Stability | Spread between runs, agreement between runs, collapses | Shown |
| Cost | Time and memory per answer on one card | Shown |

## Main study: 32 recipes, four runs each

| Part | Setting |
|---|---|
| Matched pair | `ettin-encoder-400m` and `ettin-decoder-400m`, 8 recipes each. The route is judged on this pair only |
| Stronger decoder | Qwen3-0.6B-Base, 16 recipes. It saw more text, so it does not judge the route |
| Tuning | Adapter (rank 16) or the full model |
| Targets | Correct answers, or a quarter of the loss from Qwen3-4B probabilities |
| Data | The usual 10 sources or a varied 22, with the same 4,200 questions |
| Answering | Decision head on all; answer letters as well on Qwen3 |
| Input | State, question, at most 20 options, at most 1,024 tokens; questions that don't fit every model are not used |

### Rules fixed before any run

- **A gap:** the 95% interval, corrected over 15 tests (five comparisons, three scores), is clear of zero; all four repeats agree in sign; the direction holds without any one source, and for exam and other sources apart.
- **No difference that matters:** the 90% interval lies within 2 points, or 0.02 Brier. Never claimed where both sides only guess.
- **Anything else is inconclusive.**
- An open test source counts only if a pilot model beats the commonest answer by 5 points, on questions kept out of the score. A locked source that fails is flagged, and a win must hold with and without it.
- Answers are balanced where a source has enough. Elsewhere the natural mix stays and balanced accuracy is used.
- A collapsed run scores more than 20 points below the middle run of the same model on the same data at home. The claimed result leaves these out, a second result keeps them in, and they are counted under stability. If putting them back changes the direction or the verdict, nothing is claimed.
- The main study starts only after 12 pilot runs without a collapse at the chosen start and learning rates.
- Learning rates: three per model, tuning and answering pair, picked on average home development accuracy.
- Mac and cloud runs are never averaged. Patrick writes the question, the predictions and the conclusions, and the AI's part is disclosed.

### Exact settings

| Part | Setting |
|---|---|
| The five comparisons | Encoder or decoder (Ettin, 32 runs against 32). Head or letters (Qwen3, 32 against 32). Adapter or full, labels or quarter teacher, 10 or 22 sources (all three models, 64 against 64, each model counting the same) |
| Shown, not claimed | Whether the best choice differs between routes; adapter together with teacher probabilities |
| Runs | Every run draws its own questions. Encoder and decoder runs are paired by draw |
| Order of the main study (A) | One repeat at a time: all 32 recipes once, then all again, four times. After two repeats, look only at how much runs of the same recipe vary, with the route names hidden. No average and no gap is looked at. The spread goes to Patrick |
| Option order | Drawn at random for each question in training |
| Shared documents | Where several questions share a document, the intervals resample whole documents |
| Decision head | One vector per option and one for the question; their product gives the scores. The same head for both routes |
| Answer letters | Each option gets a letter; the score is the model's own next-word probability for it. One pass, nothing written. The encoder's version of this, filling in a blank, is not tested, so the encoder may do better than shown |
| Teacher | Qwen3-4B, not tuned on our data, relabelled for the new wording. Probabilities, never text |
| Learning rates | Three for each of the eight model, tuning and answering pairs, on both data sets: 48 pilot runs. Teacher recipes use the same rate, stated as a limit |
| Collapse | Three starts on Qwen3, four runs each: the current one, a longer warm-up, the head trained first. 12 pilot runs without a collapse still allow a true rate of up to 22% |
| Reading position | The last token of each option, or the average of its tokens. Four pilot runs on the Ettin pair, then one rule for both |
| Consistency | On both tests, 2,500 questions in two other option orders, or one other when there are two options. Options are never sorted here, except in one extra row for the starting recipe. Rewording is shown only, on ARC, SciQ, PAWS and WANLI |
| Temperature | One per run, fitted on development questions from its own training sources |
| Guess levels | Every source is shown next to guessing and to always giving the commonest answer. Locked sources are checked with the starting recipe on 100 set-aside questions each |
| 10 or 22 sources | Reported apart for tests whose kind of question was trained on and tests where it was not. Called variety only if both move |
| Same input twice | A one-pass model should give the same answer every time. Checked in step 1, alone and in a batch |
| Overlap | Exact and 13-word matches between training and tests are removed. The published models' training lists are checked against the locked test |
| Untrained models | Read four ways: by option text, by option text corrected for length and commonness, by letters, and with a few solved examples. The best on home development questions counts |
| Published opponents | Kev-0.6B, GLiDE-0.8B, Valen-0.8B and Crivo-400M, each in its own input format, with its own temperature and with one refitted as ours is |
| Large models (C) | Nothing is trained at 4B. The untrained 32B runs in a compressed form, without its thinking mode |

In simulation a true 3-point gap is found at least 85% of the time at Tino's run-to-run spread of 1.72 points, and at least 67% at 2.5, if the gap is similar on every source. This is recomputed after the pilot with [`scripts/phase3_power.py`](../scripts/phase3_power.py).

## Data

Every source is pinned to a version, with its stated licence and what to watch for, in [sources.json](sources.json).

- **Usual 10:** AG News, TREC, SST-5, IMDB, Yelp, Amazon reviews, BANKING77, BoolQ, DBpedia, MultiNLI.
- **Varied 22:** the last four above, with SNLI, TabFact, SQuAD 2.0, QuAC, Circa, CosmosQA, Social IQa, MASSIVE, Amazon ESCI, CFPB complaints, Civil Comments, GoEmotions, Measuring Hate Speech, HelpSteer2, HelpSteer3, LEDGAR, UNFAIR-ToS, RuleTaker.
- **Open test, 8 × 625:** CLINC150, HateXplain, ARC, CommonsenseQA, MMLU, SciQ, PAWS, TweetEval offensive.
- **Locked test, 8 × 625, opened once:** WANLI, CaseHOLD, MedMCQA, PubMedQA, StrategyQA, DICES, Schema-Guided Dialogue, Moral Stories. GPT-3 wrote WANLI from MultiNLI examples, so it counts as a trained kind of question.
- `kev-suites` question wording was generated with an AI coding assistant whose model is not named, and six of its ten sources state no usable licence. The wording is rebuilt from templates written by people; Patrick approved this with the plan.
- Left out: procedural-typed-decisions (written with Claude), assay-synthetic, VitaminC, DynaSent, Aegis 2.0. Reasons in [data_provenance.md](../docs/review/data_provenance.md). Nothing Claude wrote may train a model.

## The 18 proposed methods

| Verdict | Methods |
|---|---|
| Keep in the main study | Plain adapter; full fine-tune; quarter teacher |
| Become the three fixes | Human vote shares (confidence); missing-fact training with a "not enough information" option (right answers); agreement across option orders, done by reading options side by side (consistency) |
| Settled in the pilot | Reading each option's own words; training the head first |
| After training | Averaging late weights; training for when to ask; solved examples in the prompt |
| Dropped | Instruction-tuned start; teacher only; teacher phased in; order-aware loss; cosine head; pull towards the untrained model |

## Our recipe

1. Combine the winners of each route, setting by setting, by average effect on the open test. A tie goes to the cheaper way.
2. Try the three fixes. Keep one if it wins at least 6 of 8 paired runs on its score and costs the others less than a point. Side-by-side reading must beat simply sorting the options.
3. Try the encoder recipe on ModernBERT-large, and on DeBERTa-v3-large if it reads past its listed 512 tokens.
4. Train at 15,576 questions: in each route, three runs of the best recipe and three of the runner-up with the other kind of tuning, then seven more of the better one; ten of the starting recipe; five of each Ettin model. Repeat the matched pair at 150M in 16 short runs.
5. Name our recipe on the open test, then open the locked test once: against the starting recipe and the best published model of our size, on three scores, and asking when unsure against random asking. Seven tests. At the same opening, score the ten full-size Ettin runs too, five encoders and five decoders. Their result is shown, not claimed, and adds no test (B).
6. Then Qwen3-1.7B: three runs of our LLM recipe and three of the starting recipe (C). Nothing is chosen from them.

If our recipe does not win, the paper reports the comparison and says the plain recipe is enough.

Why some runs are repeated at full size: in Tino's 4,000-question runs full tuning led the adapter by 2.0 points on new sources and 3.0 at home. At full size that became -0.9 and +0.1. Two short seeds, so a warning and not proof.

## What is a hard question

One the small model gets wrong and a bigger model gets right. The sign used is the small model's own confidence after one temperature. The fair rival is random asking at the same rate within each source. The numbers from Tino's saved answers are in [tino_recheck.md](../docs/review/tino_recheck.md).

## Side study: does one category carry over?

Train on online comments, text evidence, customer service, or an equal mix. Test on all three, and on law, exams and rules, which nothing here trains on. Compared: Qwen3-0.6B with a decision head, the same model writing its answer, the Ettin pair, and untrained Qwen3 at 0.6B, 4B and 32B. 4,200 questions per set, five runs each, 80 runs. Three claims on two scores: the trained decision model against the same model untrained; decision head against written answers; encoder against decoder away from home.

| Trained on | Comments | Evidence | Service | Law | Exams | Rules |
|---|---|---|---|---|---|---|
| Comments | home | away | away | new | new | new |
| Evidence | away | home | away | new | new | new |
| Service | away | away | home | new | new | new |
| Equal mix | home | home | home | new | new | new |

## Order

1. Build and check on the cloud machine.
2. Speed test and pilot on a rented GPU, 64 short runs.
3. The main study, 128 short runs, one repeat at a time.
4. Our recipe, 48 short and 46 full runs, and the locked test.
5. The bigger size, 1.7B, 6 full runs.
6. The side study, 80 short runs. It is cut first if runs are slow, then step 5.

Each step ends with results and Patrick's yes.

## Stop

- The speed test projects more than the approved cap.
- No starting setting avoids collapse.
- Someone publishes the same comparison first. Search again before step 3 and before submission.
