# Journal

What we are doing, why, and what comes next, one entry per working day. **New entries go at the end; nothing above them is edited.** The present state is in [HANDOFF.md](../HANDOFF.md). Earlier days (October 21–29) are told in [docs/TIMELINE.md](../docs/TIMELINE.md). Per-run facts are in [runs/INDEX.md](../runs/INDEX.md). Results and their significance tests are in [RESEARCH.md](../RESEARCH.md) and [docs/PHASE2.md](../docs/PHASE2.md).

## Now, as it stood on December 28 (frozen, not current)

- **New here? Read [START_HERE.md](old/START_HERE-2026-12-28.md).** Patrick asked on December 28 for a record any agent can pick up, and said not to launch.
- **The next phase is approved and not started; nothing is running.** On December 28 Patrick wrote "Approve, don't start". The plan is [docs/PHASE3.md](../plan/design.md), second version, with a [build guide](../work/build.md): compare two routes to a small decision model (an ordinary LLM turned into one, or an encoder trained directly), then build and test our own recipe. Training in one domain and testing in others is now the side study. No step starts without Patrick's yes.
- **The evidence review has a first pass** in [docs/review/](../docs/review/README.md): 119 papers checked against their sources, 89 data sets, the ten closest studies, and a recheck of Tino's own numbers.
- **All five setup checks now pass here**, the full-gradient check included, and the manuscript's audit passes with its fourteen remote files.
- **Two corrections to how earlier results should be read:**
  - The 1.7B adapter's lead on new sources is not settled. The 1.7B runs used half precision and the 0.6B runs full. Against the one 0.6B run in half precision the lead is +2.5 points on decision-v7 (clear of zero), and +1.0 on transfer-v4 and +1.9 on transfer-v9 (neither clear of zero). That control is a single run.
  - In the fallback replay, asking the 4B model on a random 64% of questions already gives 69.5%. Asking when unsure gives 72.4%, and the small model alone 63.8%. So about a third of the gain comes from choosing which questions to ask.
- **Decided with it:** the `kev-suites` wording, which was generated with an AI coding assistant, is replaced by templates written by people.
- **Nine research checkpoints are proposed, not approved** (end of the December 27–28 entry). The approved plan is unchanged.
- **Waiting for Patrick:** the word to start step 1, and a private upload of the six cloud models. Their machine's keep-alive ends on December 29, 9:23 pm New York time.

### As of December 26

- **The core set is rerun on the cloud machine; nothing is running.** On December 23 Patrick asked to rerun everything on the cloud computer and work from there. `scripts/train_torch.py` is the PyTorch version of `scripts/train.py`; `scripts/cloud_queue.py` runs the jobs in [`scripts/cloud.jobs`](../scripts/cloud.jobs) in legs of about 95 minutes, because the machine is temporary. Seven runs of the two main 0.6B recipes were made: six finished and one collapsed. [`scripts/cloud_compare.py`](../scripts/cloud_compare.py) compares them with the Mac's ([numbers](../docs/cloud_compare.json)); the account is under December 25 below.
  - **The main result repeats:** training on the 4B teacher's probabilities fixes overconfidence and does not change accuracy, on every cloud run as on every Mac run.
  - **No gap between the machines is shown, but one is not excluded for the label recipe.** The three matched pairs differ by +0.2, -0.7 and -0.3 points on average, with mixed signs. Over all runs the label recipe is 3.1 points lower here on transfer-v4 and 2.4 on transfer-v9; the teacher recipe is 0.7 and 0.4 lower.
  - **So train both sides of any new comparison on the same machine,** and do not average cloud and Mac runs of the label recipe.
  - **Seed 2 of the label recipe collapsed here.** That start is fragile in either precision (2 of 8 attempts failed). The trainer now ends a collapsed run at its first evaluation.
- **The project is being handed over to another model** (December 26). [HANDOFF.md](old/HANDOFF-2026-12-26.md) is the place to start. Training is paused.
- **Waiting for Patrick:** whether to rerun more of the 62 Mac runs (suggested: no, go on to new experiments), and whether to upload the cloud models. The six finished ones (52 MB each) are only in `checkpoints/` on the cloud machine's temporary disk. Until December 29 a scheduled check wakes that machine every three hours (December 26 below); this lowers the risk of losing them but does not remove it.
- **On the Mac nothing is running.** The Phase 2 queue and the generative arm finished on November 5; the queue's log is archived in [docs/queue/](../docs/queue/).
- **The project is public.** Since December 2 the five released models and the teacher-labels dataset are public on the Hugging Face Hub, at the same revisions as before. The repository carries an Apache-2.0 [LICENSE](../LICENSE). The README is rewritten as "train your own decision model on a Mac mini", in English ([README.md](../README.md)) and Chinese ([README_zh.md](../README_zh.md)), with figures built from the run records by `scripts/readme_figures.py`. Keep the two READMEs in step.
- **New analysis, December 23:** [docs/insights/](../docs/insights/README.md) holds what the finished runs say beyond the planned tests, a verdict on H1–H6, two new inference probes, and a priced list of next experiments. It is exploratory. The final write-up below can start from it.
- **Next, when Patrick asks:**
  1. The final Phase 2 write-up (on November 5 he said "not now"). It resolves H1–H6 in docs/PHASE2.md, using the never-seen-suite evaluation of 23 models ([run](../runs/20261104-064327-suite-eval-phase2)) for H6. It also updates LESSONS.md, the figures (`scripts/figures.py`), the article (`scripts/build_article.py`) and the published pages. LESSONS.md and the article still quote two-seed means; the README figures use all three seeds.
  2. Open items from going public, none started:
     - (Fixed on December 2 on the unmerged branch `claude/modest-goldberg-iqs7zf`, and live on the Hub.) The usage example on the five model cards (a refund on a 40-day-old order under a 30-day policy) is answered wrong by `tino-distil`: "refund" at 0.83. The README uses a support-ticket example the model answers sensibly. Changing the cards means editing `scripts/publish.py` and re-uploading each card.
     - "Train your own" still means the `kev-suites` data: `tino/data.py` has no option for a local JSONL file.
     - The 1.7B weights are only on the Mac.
     - The GitHub "About" text still describes the old framing.
     - The model cards, the article and LESSONS.md say the runs were on an "Apple M4 laptop". The README headline says "Mac mini" and states the fact as: an Apple M4 with 16 GB, the chip and memory of the base Mac mini.
  3. Optional, for the parameter-efficiency question: a 4B point at the 4,000-question scale, and a third 1.7B generative seed.
  4. Optional engineering: make `scripts/think_eval.py` resumable. An abort lost 3.6 hours on October 31.
- **Weights.** Only the five released models are on the Hugging Face Hub (see [docs/MODELS.md](../docs/MODELS.md)). The other 58 runs' weights (15.3 GB) sit in `checkpoints/` on the Mac only; whether to upload them is still Patrick's decision. Every run's per-question predictions are in git, so every reported number and the final write-up can be rebuilt without them. Re-scoring a model on new data, or using it, needs its weights.
- **Teacher labels** for the 1.7B, 4B and 8B teachers are on the Hub (`BrandeisPatrick/tino-teacher-labels`, public, with a dataset card; revisions in each teacher run's `final.json`). `configs/tino-distil.json` now pins the 4B labels revision, so it runs as it stands.
- **Cloud sessions.** A personal cloud environment named `tino` holds a Hugging Face token as a network secret for `huggingface.co` (Patrick entered it) and allows the download host `us.aws.cdn.hf.co`. The machine has 4 Xeon cores, 16 GB and no GPU. Set-up: `uv sync --frozen --group cloud`, `apt-get install -y libjemalloc2`. Processes did not survive the last idle period and the disk is not permanent; run records are pushed at every evaluation, and an unfinished run continues from `checkpoints/<id>/state.pt` as long as the disk lasts. Full fine-tunes, the generative arm and the 1.7B models are not ported or tried there. `scripts/collect_results.py` now works there too.

## October 30

- Tier 1 continued: third seeds of the full-data recipes, students from the unsoftened teacher, and the teacher-weight curve.
- At 13:18 a chat in the OpenAgent app loaded an 8B model through Ollama during `tino-distil-raw`. Free memory fell to 13%, and the guard paused the run for 271 seconds; no steps were lost ([engineering log](../docs/ENGINEERING.md)). OpenAgent's model was switched to qwen3:1.7b. Later Patrick shut OpenAgent down ("local testing is done"), and Ollama was stopped.
- Patrick asked whether we could run more or go faster. Only one MLX job fits at a time on 16 GB. He chose to keep the full plan rather than trim it.
- Patrick raised a new question: are decision models more parameter-efficient than generative ones, because they need not spend capacity on producing language? It was recorded in RESEARCH.md and not scheduled ("we deal with this later").

## October 31

- The second seeds of the teacher-weight curve and of the post-trained start finished.
- Patrick: "let's finish what's missing." The missing piece was a fine-tuned generative counterpart of the decision model at the same sizes. That is the generative arm: [`tino/generative.py`](../tino/generative.py) and [`scripts/train_gen.py`](../scripts/train_gen.py). It uses the same input rows, batches and adapter recipe as the decision model, and the model writes its answer. Accuracy is read from the written answer, with option scores used for calibration.
- A mistake: the CPU checks for the new code ran beside the thinking evaluation. Swap grew 8.3 GB, and the guard aborted that evaluation at question 475 of 800, losing about 3.6 hours. The rule since then: heavy checks run only with `queue/hold` set, at a job boundary.
- The first GPU smoke run ran out of memory generating 16 answers at once. Answers are now generated one question at a time, each with its own cache.
- Patrick: "full speed, plus analysis and reflections." The generative arm moved ahead of the remaining ablation seeds. The interim three-seed analysis went into docs/PHASE2.md, with paired tests in [`scripts/seed_compare.py`](../scripts/seed_compare.py).

## November 1

- Thinking before answering, against answering directly, on 800 development questions: 0.786 against 0.749, +3.8 points (interval +1.0 to +6.5). Thinking took 34 seconds per question against 0.31.
- Both generative smoke runs passed. The two 0.6B generative runs scored 0.791, 0.621 and 0.555 (in domain, new sources, transfer-v9), against 0.811, 0.637 and 0.557 for the decision adapter.
- The second seeds of the 4,000-question ablations ran. Teacher labels were made with Qwen3-1.7B and Qwen3-8B, which scored 0.560 and 0.736 on new sources.

## November 2

- Tier 2: students trained from the 1.7B and 8B teachers.
- The disk was down to 3.4 GB free. Patrick: "remember to cleanup for unused resource actively." The duplicate `best` copy of every finished run was removed (16.3 GB), along with test leftovers. With his OK, five cached 4-bit teacher models were removed too (16.1 GB). The standing routine now: after each finished run, regenerate the index, and remove `best` once its weights are byte-identical to `publish`.
- The bf16 control (a 0.6B adapter with the 1.7B runs' precision) started.

## November 3

- 1.7B adapter, three seeds: 0.841, 0.671 and 0.594, against 0.811, 0.637 and 0.557 at 0.6B. All three gains are claims. The 5-point gain predicted on new sources (H2) did not appear.
- The first 1.7B distillation seed.

## November 4

- The second 1.7B distillation seed. Distillation leaves accuracy unchanged against the 1.7B adapter. Its raw calibration error is lower (0.040 against 0.061), but the difference disappears once a temperature is fitted, the same pattern as at 0.6B.
- The never-seen-suite evaluation of all 23 Phase 2 models ran from 06:43 to 10:24. Its analysis is part of the final write-up.
- The two 1.7B generative runs started, at 10:26 and 19:00.

## November 5

- The queue finished at 03:46. Paired tests were added for size, for distillation at 1.7B, and for decision against generative ([`docs/seed_compare.json`](../docs/seed_compare.json)). The results are in RESEARCH.md, at the end of the parameter-efficiency section. A 0.6B decision model is as accurate as the 1.7B generative one, and it answers about nine times faster. The decision model's lead did not shrink with size, so the idea that writing language costs capacity is not confirmed. One 1.7B generative seed diverged during training.
- Patrick deferred the final write-up ("not now").
- Patrick asked whether everything is recorded, so that this chat could be closed and the local copy deleted. Git was fully pushed. The gaps were:
  - the day-by-day record after October 29;
  - a stale schedule in docs/PHASE2.md;
  - working rules that existed only in the assistant's memory for this folder;
  - the queue logs;
  - 15.3 GB of weights that exist only on the Mac.
- The first four gaps are closed by this journal (Patrick: "we should have a journal.md record what we are doing"), by [`CLAUDE.md`](../CLAUDE.md) with the working rules, and by [docs/queue/](../docs/queue/).

## December 2

- Patrick asked to make the models public and to rewrite the README in the style of MiniMind's, as "train your decision model in a Mac mini", in Chinese and English, with graphs and concise wording. The work ran in a cloud session, not on the Mac.
- **Public.** The five model repos were private and the session had no Hugging Face login. Patrick entered a token in a secure form, and the repos were switched to public after their cards and config files were checked. He then chose to make the teacher-labels dataset public too (it holds indices, labels and log-probabilities, no question text; a dataset card was added first) and to license the repository under Apache-2.0, as the model cards already said.
- **Checked from the public Hub.** `Decider.load("BrandeisPatrick/tino-distil")` loads and answers in the cloud session. The README's example output is that real output.
- **Two findings while writing.**
  - The released model does not do date arithmetic. It answered "returnable" at 0.87 for an order placed 40 days ago under a 14-day window, and it gets the model cards' own refund example wrong. The README says so under Limits, and its figures use a support-ticket example with the model's real probabilities.
  - RESEARCH.md said the 0.6B decision model answers "about nine times faster" than the 1.7B generative one. That compared times from two different test sets. On one test set the ratio is 5.6 (decision-v7) to 7.9 (transfer-v4). A dated correction is in RESEARCH.md, and the README quotes same-size, same-test-set ratios.
- **README.** Seven figures in [images/](../images/), every number in `images/stats.json`. The figures, the Chinese version and an independent check of every number, command and link against the run records were done by subagents. The check caught a false sentence ("no decision run diverged": six small-data LoRA runs collapsed), a smoke command that would have committed into a reader's clone, and two timings from different test sets shown as one; all were fixed. At 4,000 questions, 6 of 21 LoRA runs have now failed across both phases (LESSONS.md says 5 of 15, the Phase 1 count). Wording about the machine: the runs were measured on an Apple M4 with 16 GB, the chip and memory of the base Mac mini.
- `docs/MODELS.md` and the generator text in `scripts/collect_results.py` were changed by hand to say "public"; the generator itself was not run (see **Now**).
- Patrick: "Push merge to main." The work branch (`claude/modest-goldberg-iqs7zf`, four commits plus this note) was fast-forwarded into `main`, so the new README is the repository's front page.

## December 23

- Patrick asked for a summary of what we have, future directions, whether this machine can run more experiments, and what insights the results hold. The work ran in a cloud session. No training was run and nothing on the Mac was touched.
- **Re-read the saved predictions** ([`scripts/insights.py`](../scripts/insights.py), [write-up](../docs/insights/README.md), [page](../docs/pages/insights/index.html)). The main findings:
  - A small model that asks the zero-shot 4B only when unsure gains 4.7 to 10.3 points on new sources. Three of five recipes keep their in-domain accuracy.
  - 1.7B beats 0.6B by 3 to 13 points on the five never-seen suites, against 3.4 on transfer-v4.
  - Going from 1,000 to 15,576 questions adds 11.9 points in domain and 2.0 on new sources.
  - With the deciding fact removed, the 1.7B adapter is still over 80% confident on half the questions; its distilled twin on 18%.
- **Two new inference probes** on `tino-adapter` and `tino-distil`. Adding the day count to date questions lifts the trained return-window rule clearly for `tino-adapter` only, and hardly moves the untrained deadline rule. Averaging four option orders does not help.
- **A correction to carry into the write-up.** RESEARCH.md and LESSONS.md say 1,000 questions is below the data floor. The second full fine-tune seed at that size did train (0.673 / 0.572 on development).
- **H1–H6** have verdicts in the write-up: H2 and most of H3 refuted; H1, H4 and H5 partly hold; H6 mixed.
- Next: Patrick picks from the experiment list. First suggestion: many rule templates instead of eight.

### Later: the rerun moves to the cloud machine

- Patrick asked to rerun everything on the cloud computer. The 62 finished training runs took 163 hours on the Mac; one at a time here they would take well over 200.
- **Wrote the trainer** ([`scripts/train_torch.py`](../scripts/train_torch.py)). `--check` compares it with MLX: learning-rate schedule, AdamW over 60 steps and the distillation loss gradient all agree to within 3e-7. MLX's AdamW has no bias correction and its first step has a learning rate of 0; PyTorch's own optimizer would have differed on both.
- **Checks passed:** a run stopped at step 4 and resumed matches an uninterrupted one bit for bit at step 8; a reloaded checkpoint scores exactly what was recorded; `tino-distil` through the new model code gives the Mac's logits to within 0.11 in bf16 (2 of 153 answers differ). The smoke run shows the Mac smoke runs' pattern.
- **Speed.** PyTorch's dropout took a third of each step, so masks come from NumPy's generator. About 5 to 6 seconds per step, so an estimated 5 hours for a full 0.6B run against 2.6 on the Mac.
- The random draws differ from MLX's, so a cloud run is another seed of its recipe, not a copy. The backbone is bf16 throughout (fp32 is over three times slower here), so compare with the Mac's bf16 run first.
- **First jobs:** label-trained and half-teacher adapters, three seeds each. No weights are uploaded: whether unreleased weights go to the Hub is still Patrick's decision, and until then the cloud runs' weights exist only on this temporary disk.
- **The first leg lost an hour to a fault of the set-up.** It reached step 292 in 95 minutes instead of about 900. jemalloc was told to keep freed memory, the process grew to 12.6 GB, free memory touched 24.9%, and the guard twice paused for its full 30 minutes, waiting for memory that only this process could free. The limits are unchanged; the trainer now hands its freed memory back when free memory falls under 35% (8.0 to 2.2 GB in 0.02 s in a test). The pauses are recorded in the run's `restarts.jsonl` and do not affect its results.
- **The first cloud run finished**, with 4.5 hours of training against the Mac's 2.6. Test 0.810 / 0.623 / 0.542.
  - Against the Mac's bf16 run it is 0.6, 3.8 (p = 0.017) and 3.2 points (p = 0.007) lower. That run is the Mac's best of four on both new-source sets; it beats the Mac's own fp32 seed 0 by 4.8 points (p = 0.002) and 2.6 points (p = 0.025). So a gap of this size is what two runs of this recipe can show, and not evidence of a fault.
  - Against all four Mac runs, it is inside their range on decision-v7 and transfer-v4, and 0.6 points under the lowest on transfer-v9 (which shares questions with transfer-v4, so it is not separate evidence). It differs from each of them on as many questions as they differ from each other.
  - The largest single gap is PAWS (80 questions): 0.49, against 0.61 to 0.74 on the Mac. Watch it in seeds 1 and 2.
  - The duplicate `best` copy was removed after a byte check against `publish`.
- The second job, `tino-distil-cloud`, started at 20:42.

## December 24

- **The second cloud run finished** ([`tino-distil-cloud`](../runs/20261223-204236-tino-distil-cloud), seed 0, 4.3 hours of training). Test 0.817 / 0.609 / 0.536, fitted temperature 0.82, against 0.801–0.820 / 0.610–0.636 / 0.544–0.555 and 0.82–0.95 for the Mac's three seeds.
  - The calibration result repeats here: raw calibration error on new sources is 0.053 for the distilled model and 0.183 for the label-trained one of the same seed. Accuracy does not differ clearly between the two (+0.7, -1.4 and -0.6 points, all p > 0.2), as on the Mac.
- **Both cloud runs sit at the bottom of the Mac's range on new sources**, and both are below every Mac seed on transfer-v9 (by 0.6 and 0.8 points). In domain they are inside the range. If cloud and Mac runs were interchangeable, the lowest place on transfer-v9 twice would happen about one time in twenty, so this needs watching rather than explaining.
- The cloud's label-trained model is also more overconfident on new sources than any Mac seed: raw calibration error 0.183 on transfer-v4 and 0.227 on transfer-v9, against 0.111–0.152 and 0.155–0.190.
- **So the trainer was checked again, and it differs from the Mac's in one way: dropout.** On the Mac every layer is recomputed in the backward pass (`grad_checkpoint`), and MLX draws new dropout masks for the recomputation. The gradients therefore use other masks than the loss: with a dropout rate of 0.5 the two masks agree on 50% of units, which is chance, and on 100% without checkpointing. All the Mac's adapter runs trained this way. The two cloud runs used standard dropout, the same masks in both. The December 23 entry's list of what was matched missed this. Whether it matters for the results is not known; at a rate of 0.05 the effect may well be small.
- **Everything else agrees** ([`scripts/check_torch.py`](../scripts/check_torch.py)):
  - The same training batch with dropout off gives the same loss, and a gradient that differs by about 1 part in 100,000 (fp32, 395 tensors).
  - The released `tino-adapter` and `tino-distil`, scored on all 764 transfer-v4 questions with the cloud code in bf16, get 0.6113 and 0.6348 against the Mac's 0.6126 and 0.6361. So scoring does not explain the gap.
  - Training loss, gradient norms and weight norms of the two finished runs are close to the Mac's.
- **From seed 1 on, the cloud runs redraw the masks as the Mac did** (`torch_grad_checkpoint=true`, names with `-ck`). It costs about 30% of the speed, so an estimated 6 to 6.5 hours per run. The first try at seed 1 was stopped two minutes in for this and is recorded as aborted. The smoke run of the new setting passed. The two seed-0 runs stay as they are; repeating them in the Mac's way is only worth it if the `-ck` seeds come out different.
- Two PyTorch jobs at once on the four cores slow each other to a crawl. One at a time, checks included.
- The third job, `tino-adapter-cloud-ck-s1`, started at 01:52.
- **The third run finished at 07:29, worse on new sources instead of better** ([`tino-adapter-cloud-ck-s1`](../runs/20261224-015211-tino-adapter-cloud-ck-s1), label recipe, seed 1, masks redrawn as on the Mac, 5.3 hours): test 0.818 / 0.592 / 0.520. The Mac's run of the same seed has 0.818 / 0.651 / 0.568. So the dropout difference does not explain the gap.
- **The gap is mostly PAWS** (do two sentences mean the same?). Accuracy there is 0.49, 0.48 and 0.44 in the three cloud runs, against 0.61 to 0.74 in the Mac's four label runs. Ranking quality (AUC, 0.5 is chance) is 0.55, 0.46 and 0.45.
- The fourth run, `tino-distil-cloud-ck-s1`, was stopped 25 minutes in to look for a fault in the trainer with the cores free. It is recorded as aborted.
- **More of the trainer was compared with MLX or with a reference, and all of it agrees:**
  - Half precision: bf16 gradients differ from fp32 by 2.4% in PyTorch and 3.0% in MLX.
  - Five real training batches of 133 to 882 tokens (`scripts/check_torch.py --long`): PyTorch's fast attention matches the plain one to 6 parts in a million, and checkpointing changes nothing. The bf16 gradients differ from fp32 by 2.2 to 3.5% with the third cloud run's weights, and by 2.7 to 4.7% with the released `tino-adapter`, except for 11% on one batch of two 760-token questions. The Mac's label runs trained in fp32 apart from one bf16 run, which scored as well as they did, so bf16 is not a likely cause; if the test below comes out low, an fp32 run is the next thing to try.
  - From their starting weights, the LoRA matrices moved equally far in the cloud and Mac runs, for every kind of layer. The Mac's starting weights can be drawn again here: MLX's generator gives the same numbers on both machines.
- **A wrong turn worth remembering.** 25 of the Mac's 26 full-data runs at 0.6B rank PAWS at 0.64 or better, which looked like proof of a fault. But those 26 runs use only three seeds, so three sets of starting weights. By seed, the mean AUC is 0.74 (12 runs), 0.74 (11 runs) and 0.55 (3 runs), and the cloud's two sets average 0.51 and 0.45. Five draws cannot separate a fault from luck. It also means that scores on new sources depend on the seed's start, and that adding recipes at the same three seeds does not add independent evidence about it.
- **The test that can: seed 1 again, from the Mac's starting weights** (`mlx_start=true`, names with `-macstart`). The question order depends on the seed alone, so this run differs from the Mac's only in dropout masks and rounding. After 20 steps its loss is 1.632 and its gradient norm 15.3, against 1.625 and 15.1 on the Mac, and 1.703 and 8.6 from PyTorch's start.
  - Expected, written before the result: if the start is the reason, PAWS AUC of about 0.7 and transfer-v9 of about 0.54 or more. If it is a fault in the trainer, about 0.5 and 0.53 or less.
- The rest of the queue starts from the Mac's weights too, which makes each run a seed-matched partner of a Mac run.
- **The test finished at 18:39** ([`tino-adapter-cloud-macstart-s1`](../runs/20261224-075023-tino-adapter-cloud-macstart-s1), 5.6 hours): test 0.824 / 0.622 / 0.551, PAWS AUC 0.67 and accuracy 0.54.

  | Seed 1, label recipe | decision-v7 | transfer-v4 | transfer-v9 | PAWS AUC |
  |---|---|---|---|---|
  | Mac | 0.818 | 0.651 | 0.568 | 0.76 |
  | Cloud, Mac's starting weights | 0.824 | 0.622 | 0.551 | 0.67 |
  | Cloud, PyTorch's starting weights | 0.818 | 0.592 | 0.520 | 0.45 |

  - **By the prediction written beforehand it lands on the "start" side**, not the "fault" side. It is 3.1 points above the earlier cloud seed 1 on transfer-v9 (interval +0.9 to +5.1) and not separable from the Mac's seed 1 (-2.9 points on transfer-v4, p = 0.09; -1.7 on transfer-v9, p = 0.17).
  - **But the prediction was too simple.** The Mac's own two runs of seed 0, which share the starting weights and the question order and differ in precision (fp32 and bf16), are 4.8 points apart on transfer-v4 and 2.6 on transfer-v9. So a tiny change anywhere moves these scores by that much, and one pair of runs cannot show that the start in particular is the reason.
  - **The cloud is still lower on average.** Over its four finished runs against the Mac's seven of the same two recipes, comparing within recipe: +0.6 points in domain, -2.6 on transfer-v4 (exact permutation p = 0.05) and -2.0 on transfer-v9 (p = 0.02). This comparison was chosen after seeing the scores and treats runs that share a seed as independent, so it is a lean. No fault has been found that would cause it. The known differences left are bf16 on this machine against fp32 on the Mac, and standard dropout in the first two cloud runs.
  - **What decides it:** the three runs left in the queue, each a partner of a Mac run with the same start and question order. With this one that makes four pairs. If all four are lower on new sources, the gap is real by the project's rule, and an fp32 run here is the next step. If the signs are mixed, it is noise between runs. Until then cloud and Mac runs are not pooled.
- The fifth job, `tino-distil-cloud-macstart-s1`, started at 18:39.

## December 25

- **The second matched pair is level** ([`tino-distil-cloud-macstart-s1`](../runs/20261224-133904-tino-distil-cloud-macstart-s1), 5.7 hours, finished 00:35):

  | Cloud minus Mac, same seed and starting weights | decision-v7 | transfer-v4 | transfer-v9 |
  |---|---|---|---|
  | Label recipe, seed 1 | +0.6 | -2.9 | -1.7 |
  | Teacher recipe, seed 1 | -0.3 | -0.1 | +0.6 |
  | Average of the two (interval) | +0.1 (-0.8 to +1.1) | -1.5 (-3.8 to +0.7) | -0.6 (-2.3 to +1.0) |

  - Its PAWS AUC is 0.71 on both machines, against 0.46 for the first cloud run of this recipe, which PyTorch started.
  - By the rule set on December 24, the signs are already mixed on transfer-v9, so the gap there is noise between runs as far as these pairs can tell. On transfer-v4 both are negative, one of them by a single question.
  - The average over all five cloud runs, compared within recipe, is now -2.1 points on transfer-v4 and -1.6 on transfer-v9 (p = 0.07 for both), down from -2.6 and -2.0. What pulls it down is mainly the three runs that PyTorch started.
- **The third matched run collapsed** ([`tino-adapter-cloud-macstart-s2`](../runs/20261224-193500-tino-adapter-cloud-macstart-s2), label recipe, seed 2, started at 00:35). Up to step 60 it follows the Mac's seed 2 closely (loss 1.571, 1.713 and 1.430 against 1.569, 1.719 and 1.426). Then the Mac's run starts to learn and this one does not: at step 520 its accuracy is 0.30 against 0.71. Its first development evaluation has log-loss 1.4785, the uniform value and the known mark of a collapse.
  - It is the first collapse at the full data size: the Mac had none in 32 decision runs, although at 4,000 questions about 1 sane run in 6 collapsed.
  - The run was stopped at step 522 with its state kept, and it counts as a collapse of the cloud setting. It is not to be replaced quietly by a luckier one.
  - The Mac's three attempts at this seed (two were aborted by the memory guard) have the same numbers up to step 200, so they are one draw, not three.
- **Is it chance or this trainer?** The run differs from the Mac's in dropout masks and in precision (bf16 here, fp32 there). A probe repeats its first 200 steps, by which a collapse is plain to see (accuracy over steps 100 to 200: 0.34, against 0.58 to 0.66 in all other full-data runs):
  1. fp32 with the same masks, so that only the precision changes;
  2. bf16 with four other sets of masks (`mask_seed`), so that only the masks change.
  - Reading, written before any of them ran: if fp32 learns and most of the bf16 repeats collapse, bf16 on this machine makes training fragile, and the cloud should train in fp32 or with a gentler start. If the bf16 repeats mostly learn, a collapse from this start is a matter of luck in the masks. If fp32 collapses and so do most of the bf16 repeats, the fault is in the trainer.
- **Result of the probe: precision and luck both have a part.** Mean training accuracy over steps 100 to 200, all from the same starting weights and question order:

  | Masks | bf16 | fp32 |
  |---|---|---|
  | seed 2, as in the collapsed run | 0.342 | 0.587 |
  | 1002 | 0.528 | 0.420 |
  | 2002 | 0.538 | 0.611 |
  | 3002 | 0.564 | not run |
  | 4002 | 0.626 | not run |
  | the Mac's own (fp32) | | 0.589 |

  - With the collapsed run's masks, fp32 learns and stays near the Mac's run (loss within 0.03 up to step 60, then within 0.17). So the trainer reproduces the Mac's seed 2 in the Mac's precision, and these masks alone do not cause a collapse.
  - All four bf16 repeats learn too, so bf16 does not always fail from this start. But three of the four are slower than every full-data run in the project (0.58 to 0.66).
  - The readings written beforehand did not foresee this mix. The open question is whether bf16 slows early learning in general or only met one bad set of masks.
- **Next: fp32 with the other four sets of masks** (about 42 minutes each), which gives five pairs that differ only in precision. Rule, written before they run: if fp32 is ahead in all five pairs, the cloud trains in fp32 from now on, at about twice the time per run (10 hours instead of 5.6), and the five finished bf16 runs are kept as bf16 runs. If the pairs disagree, bf16 stays, with a check for a collapse at the first evaluation. The last queued run waits for this.
- **Decided at 05:24: bf16 stays.** With masks 1002 it was the fp32 repeat that failed: it learned to 0.58 by step 100 and fell to 0.26 at step 200 with a loss of 1.68, while its bf16 partner went on learning. So the pairs disagree, and the last two fp32 repeats were not run (one was stopped before its first log line).
  - From this one start, 2 of 8 short or full attempts failed early on the cloud: one of five in bf16 and one of three in fp32. (The fp32 failure is read from its training loss up to step 200, not from a development evaluation.) The Mac's one draw from the same start learned.
  - **So the collapse belongs to the start and the recipe, not to the cloud.** Seed 2 of the label recipe is fragile, and small differences in dropout or rounding decide whether it survives. The finding "no collapses at full data" (H1: 0 of 32 on the Mac) holds for what ran there, but the risk is not zero.
  - A gentler start (a longer warm-up or a lower peak learning rate) might remove the risk. Not tested.
- **Changes:** the trainer now ends a run at the first evaluation whose log-loss is that of guessing (`collapsed()` in `scripts/train_torch.py`, exit code 4), which stops the queue after about an hour instead of six. The collapsed job is commented out in `scripts/cloud.jobs`, so the queue does not repeat it.
- **What this does to the comparison with the Mac:** two matched pairs have final scores and disagree in sign on transfer-v9; the third pair's cloud run collapsed. `tino-distil-cloud-macstart-s2` is the last.
- **The last matched pair is level too** ([`tino-distil-cloud-macstart-s2`](../runs/20261225-003547-tino-distil-cloud-macstart-s2), teacher recipe, seed 2, 5.2 hours of training, finished 11:06): 0.805 / 0.619 / 0.545, against 0.801 / 0.610 / 0.543 on the Mac. The cloud machine restarted at about 10:41; the run went on from its save at step 2,750 and logged the same numbers again for steps 2,760 and 2,780.

  | Cloud minus Mac, same seed and starting weights | decision-v7 | transfer-v4 | transfer-v9 |
  |---|---|---|---|
  | Label recipe, seed 1 | +0.6 | -2.9 | -1.7 |
  | Teacher recipe, seed 1 | -0.3 | -0.1 | +0.6 |
  | Teacher recipe, seed 2 | +0.4 | +0.9 | +0.2 |
  | Average (interval) | +0.2 (-0.6 to +1.1) | -0.7 (-2.3 to +0.9) | -0.3 (-1.5 to +0.8) |
  | Label recipe, seed 2 | collapsed | collapsed | collapsed |

- **Verdict on the machines.** By the rule of December 24, the signs are mixed, so the matched pairs show no gap. Two reservations keep this from being "the machines are the same":
  - The rule asked for four pairs and one of them collapsed, so only one label pair has scores, and it is the one where the cloud is lower.
  - Over all finished runs, within recipe, the cloud is 1.9 points lower on transfer-v4 and 1.4 on transfer-v9 (exact permutation over runs, p = 0.07 and 0.05). Nearly all of it is the label recipe: -3.1 and -2.4, against -0.7 and -0.4 for the teacher recipe. Two of the three label runs behind that started from PyTorch's weights rather than the Mac's.
  - What it means in practice is in **Now**: compare recipes within one machine.
- **The main result of the project repeats on the cloud.** Teacher recipe against label recipe, three runs each:

  | | Mac | Cloud |
  |---|---|---|
  | Accuracy, teacher minus label: decision-v7 / transfer-v4 / transfer-v9 | -0.2 / -1.9 / -1.2 | -0.4 / +0.5 / +0.7 |
  | Raw calibration error on transfer-v4, label runs | 0.111 to 0.152 | 0.124 to 0.183 |
  | Raw calibration error on transfer-v4, teacher runs | 0.040 to 0.049 | 0.042 to 0.063 |
  | Fitted temperature, label runs | 1.88 to 2.01 | 1.67 to 2.05 |
  | Fitted temperature, teacher runs | 0.82 to 0.95 | 0.76 to 0.90 |

  - None of the six accuracy differences is shown (all p > 0.05). The calibration ranges do not overlap on any of the three test sets, on either machine. The Mac's label column has four runs, one of them in bf16.
- **What the core set leaves:** a cloud baseline for new experiments, three finished runs per recipe. Two of the label runs share seed 1's question order.
- **Next:** wait for Patrick's two answers (**Now**).

## December 26

- Patrick asked to keep the cloud machine a little active for a few days, so the six finished models stay on its disk. A scheduled task named "Keep tino's cloud machine active" wakes the session every three hours until 9:23 pm New York time on December 29. It only checks that the six files are there. No training was started and nothing was uploaded.
- The machine had shut down after the last run and came back with its disk intact. All six models were opened and are readable.
- **Next:** unchanged. The upload to a private Hugging Face repository is the safe way to keep the models, and it waits for Patrick's yes.
- Later that day Patrick asked, for all projects, to commit what we have and the future directions, because another model will read the repositories and take over. The request includes a prompt per project and archiving the sessions.
  - [HANDOFF.md](old/HANDOFF-2026-12-26.md) is the handover, with the prompt at its end.
  - The scripts of the collapse probe moved from the temporary machine into `scripts/`. `scripts/cloud_compare.py` now also computes the 4.8-point difference between the Mac's two runs of seed 0.
  - Patrick then asked for the prompt to be fully specific, since the next model starts with zero context. It is [TAKEOVER_PROMPT.md](old/TAKEOVER_PROMPT-2026-12-26.md).
  - **A correction that changes the suggested order.** docs/insights said the training set has only eight rule templates. It has eight kinds of everyday policy and also 1,680 artificial logic policies in 60 shapes, and on unseen shapes the 0.6B label recipe is at chance. That weakens the case for the many-templates experiment, so the first suggestion is now to confirm the 4B helper on the never-seen suites, which needs no training.
  - Found on the way: the branch `claude/modest-goldberg-iqs7zf` (December 2, 25 commits) was never merged. It holds the new model cards, which are live on the Hub.
  - **Archiving the cloud session releases its machine, and the six models with it.** The upload has to be decided first.

## December 27 and 28

- Patrick handed the project to a new session with a new aim: a comparative academic review of how to train better decision models, with experiments of our own. The night's task was a plan only, checked by two independent critics, for a decision at 10:00 on December 28. Patrick's added wishes: try many methods on the cloud first, then sizes on a rented GPU; use more than Tino's own data; and make training in one domain and testing in others a key part, for decision heads and ordinary language models, encoders and decoders.
- **Checked the earlier literature search.** Of 119 recorded claims, 61 were right and 56 needed a correction, mostly of scope. One was unsupported (the RouteLLM figures) and one page could not be opened. Of the 104 papers that train a model, 41 repeat it three times or more.
- **Checked 89 data sets.** Three proposed sources held Claude or Anthropic material, against the earlier page. The varied set falls from 27 sources to about 22.
- **Searched for competing work** up to December 27. No study found has one domain against an equal mix, together with probabilities scored elsewhere, in full. Five come close: Finance (2611.03755), LLM-as-Jev (2610.02076), SecJev (2610.03073), an emotion study in five languages (2611.27721) and a 2025 study of stated confidence (2510.05126).
- **Rechecked Tino.** Every headline number was recomputed and stands. The cloud machine that night had a processor without bf16 instructions, on which bf16 is about five times slower than fp32, so the 175 hours in the earlier proposal would take about 27 days here.
- **Dropped or changed on the critics' advice:** one paper became two; learning rates are no longer picked on the mix; the untrained model is read four ways; the claim rule gained "inconclusive"; test sources must have room to move; and the base-against-instruct test was dropped, because a published three-seed study already shows a tie at 4B and 9B.
- **One finding was not followed as given:** a critic wanted 70.6% as the random baseline for the fallback replay. That figure is for replacing the small model's answer, and the replay mixes the two models' probabilities. The matching baseline is 69.5%. The critic accepted this.
- **Patrick reshaped the plan during the night.** The goal is the best decision model. There are two routes, turning a decoder into a decision model and training an encoder directly. The 18 methods should shrink to those that are needed. Data and scores should be named: right answers, confidence, stability, and consistency ("how deterministic it is"). Transfer, with LLMs beside decision models, becomes a side study. Patrick also asked what a difficult question is, as a test for when to hand over.
- **The second version** has 32 crossed recipes in four runs each, a verdict on each of the 18 methods, an open and a locked test, and three fixes for our own recipe.
- **A check on saved answers, no training:** with a hard question defined as one the small model gets wrong and the 4B gets right, 19.8% of transfer-v4 is hard for the label recipe, and both are wrong on 16.6%. Passing on the 30% it is least sure of gives 69.7%, against 67.8% for random asking within the same sources and 63.7% alone. Details in [docs/review/tino_recheck.md](../docs/review/tino_recheck.md).
- **Two new independent critics** read the second version twice. Both first said "not yet" and backed it in the end. On their advice: the matched pair is also compared at full size and at 150M; consistency is scored as right in every option order, so a model that always gives the same answer cannot win; sources where models only guess do not count; ContractNLI gave way to WANLI because its texts are too long; and the locked test is opened before the bigger sizes. No finding was rejected. The encoder's blank-filling variant is stated as a limit and not tested.
- **More close studies found:** UltraBERT-JEV (2611.17867), MADE (2604.15203), TypedBench (2610.11392), Confidence-Routed Cascades (2612.24715), Position Bias in Decision-Model Judges (2612.34397) and preprint 202612.0605. Two of them compare an encoder with a decoder on the same data, so the open gap is narrower than first written.
- Nothing was trained, rented, uploaded or published.
- **Patrick asked for the record, not a start.** The words came through another session, for all research projects: "don't launch update the repo with this plan and instructions with clear designs that any agent pick up knows what we are doing and current progress". They do not approve this plan. Added:
  - [START_HERE.md](old/START_HERE-2026-12-28.md): the aim, the design in one picture, what is done, what waits, and what to do next.
  - [docs/PHASE3_BUILD.md](../work/build.md): the build tasks with a check for each, the run lists, the details still open, and traps.
  - [docs/phase3_sources.json](../plan/sources.json): 44 data sources and 17 models, each pinned to a version that was reachable today.
  - [docs/PHASE3.md](../plan/design.md) now holds the exact settings too, and [`scripts/phase3_power.py`](../scripts/phase3_power.py) reproduces its chances of finding a gap.
- **Found while writing it:** Ettin's encoder keeps its three attention parts in one layer and the decoder in three, so the same adapter rank gives them 7.2 and 8.1 million weights. The trainer sends no attention mask, which an encoder needs. TabFact and QuAC are longer than the rest: about 92% of their questions fit 1,024 tokens.
- **Not done:** a test with a fresh agent reading only this repository. The attempt was stopped by an automatic safety filter before it reported anything.
- **Patrick approved the plan as a whole: "Approve, don't start".** The answer came through another session, to a summary of the plan that included the new question wording. So the plan and the wording are settled, and no step may begin, the free first one included. The answer does not cover the six cloud models. The goal is written down in [GOAL.md](../plan/goal.md).
- **Checkpoints proposed.** Patrick asked for "real research checkpoints like real lab", "defined cased by case". Nine questions, each with a prediction, test, pass rule and what means go on, change or stop, shown to Patrick on a private page. **None is approved; [docs/PHASE3.md](../plan/design.md) still rules.**
  1. Is the question still open? (reading) 2. Can our test tell a good model from a bad one? (step 1) 3. Is the race fair? (step 1) 4. Is luck small enough to see a winner? (step 2) 5. Which route wins? (step 3) 6. Does the winner stay the winner with more data and at another size? (step 4) 7. Does our recipe beat the plain one? (step 4 and the locked test) 8. How far does it carry? (steps 5 and 6) 9. Would a stranger reach the same claims? (before submission)
  - Weak spots found on the way, from saved answers and simulation, no model run: the pilot never repeats the same run on the Ettin pair, which judges the route; the locked test never checks the route; the bigger sizes have no plain recipe beside ours; "6 of 8" keeps at least one of three useless fixes 37% of the time.
  - Three changes proposed to Patrick, none made: look at the run-to-run spread after two of the four repeats of step 3, with the route hidden; score the ten full Ettin models when the locked test is opened, shown and not claimed; at 1.7B train the plain recipe beside ours, in place of 4B.
  - Not independently reviewed.
- **Next:** wait for Patrick's word to start. Step 1 then begins with task A of the build guide.

## December 28, later: one layout for all research repositories

- **Patrick approved a shared framework for all research repositories and asked to set this one up that way**, on the working branch, and to add this paper's own checkpoints, marked "proposed". The message came through another session, with Patrick's approval. It starts nothing.
- **Where things went.** Nothing was deleted and no history was rewritten. Old entries of this journal keep their words; only the targets of their links changed.

  | Before | Now |
  |---|---|
  | `START_HERE.md`, `HANDOFF.md`, `TAKEOVER_PROMPT.md` | One [HANDOFF.md](../HANDOFF.md). The three old pages are in [log/old/](old/) |
  | `GOAL.md`, `docs/PHASE3.md`, `docs/phase3_sources.json` | [plan/goal.md](../plan/goal.md), [plan/design.md](../plan/design.md), [plan/sources.json](../plan/sources.json). Same content; only links and their labels changed |
  | `docs/PHASE3_BUILD.md` | [work/build.md](../work/build.md). Its traps moved to HANDOFF.md |
  | `JOURNAL.md` | This file |
  | The rules in `CLAUDE.md` | [AGENTS.md](../AGENTS.md), with the drift rules. `CLAUDE.md` loads it and HANDOFF.md |
  | How to run, and the six cloud models | [work/README.md](../work/README.md) |

- **Left where they are:** `tino/`, `scripts/`, `configs/`, `runs/`, `docs/`, RESEARCH.md, LESSONS.md and the old article, because scripts, run records and links depend on the paths.
- **New:** nine [checkpoint pages](../checkpoints/README.md), all proposed; [decisions](decisions.md) and [runs by checkpoint](runs.md); and `scripts/check_repo.py`, which flags an edited locked page, an edited log, private details and broken links. GitHub runs it on every push.
- **Watch out:** `checkpoints/` was, and still is, also the folder for model weights. Git now ignores everything in it except the pages.
- **Next:** unchanged. Wait for Patrick: the start of step 1, the nine checkpoints, the three proposed plan changes, and the upload of the six cloud models before December 29, 9:23 pm New York time.
- **Later the same day Patrick approved the nine checkpoints and the plan changes A, B and C:** "Approve with A, B, C". The answer came through another session, to a question that listed all nine and the three changes and said "Nothing starts either way". So:
  - [plan/design.md](../plan/design.md) and [plan/sources.json](../plan/sources.json) are at version 2; version 1 of both is in [plan/old/](../plan/old/README.md). The goal did not change.
  - All nine pages say "approved, not started" and are locked from Question to Pass rule.
  - Two fresh reviewers check the pages before anything runs. A fix that changes a question, a pass rule, the data or the budget goes to Patrick first.
- **Two fresh reviewers read version 2 and the nine pages.** Each saw only the goal, the design, the pages and the evidence, not the other's report. Both: "ready after the critical fixes". Main points: success and "no loss" have no number; the most likely outcome of the locked test has no row; luck is judged where it is measured badly; two checks that agree in direction would be claimed although luck does that one time in four; and gaps that differ between sources can name a winner where there is none on average. Their simulations were repeated here and agree.
  - One number of ours was wrong: two more repeats raise the chance on page 4 to 65–80%, not 68–88%.
  - Twelve proposed fixes, with the exact wording, are in [plan/proposals.md](../plan/proposals.md). No locked page was changed. `scripts/phase3_checkpoint_sims.py` prints the chances quoted.
- **Next:** Patrick's answer on the twelve fixes. The start of step 1 is still a separate word.
- **Patrick wants to review the research decisions again:** "My decisions abt research remain questionable let's review again tmr". The words came through another session. So the approvals of December 28 are provisional; they are marked so in [HANDOFF.md](../HANDOFF.md) and [decisions.md](decisions.md). Nothing was undone and nothing starts.
- **Next:** that review, together with the twelve fixes.
- **Afternoon check.** Patrick is reviewing all research projects and wrote, again through another session: "Again, we don't push forward. We clearly draft our plans in the repo, and we push them." So nothing starts. Checked: goal, design, nine checkpoint pages, handoff and logs are all pushed on the working branch, the automatic check passes on the full history, and nothing of it is on `main` except the old README. The approvals are still provisional and the twelve fixes still open.
- **One clean format for all research repositories.** Patrick, through another session: "All public and delete old notes keep repo clean and organized have consistent organized format and skill included".
  - Deleted from the current files: `log/old/` (three replaced entry pages) and `docs/pages/` (page snapshots from October and December). Both stay in git history, last in commit 5ac6a05.
  - The front page is now about the research, in the same sections as the other projects. The released models have [their own page](../docs/RELEASED_MODELS.md), in English and [Chinese](../docs/RELEASED_MODELS_zh.md).
  - `plan/goal.md` and `plan/design.md` are now [GOAL.md](../plan/GOAL.md) and [DESIGN.md](../plan/DESIGN.md). In locked pages only these file names changed. `scripts/check_repo.py` counts the old and new names as the same, so the checksums of the approval still hold.
  - The research skill is in [.claude/skills/research/](../.claude/skills/research/SKILL.md), as it is in Patrick's own skills today.
  - Kept: the logs, version 1 of the plan, the finished runs, and the write-ups of Phases 1 and 2, because the results rest on them.
- **Next:** Patrick's word on moving `main`, and the second review. Nothing has started.
- **Prepared for handoff.** Patrick hands all research projects to other agents for review, wants one repository per project, and private files on Hugging Face.
  - [HANDOFF.md](../HANDOFF.md) now opens with the first thing a new agent does, and gives advice with every open decision. [work/data.md](../work/data.md) lists every dataset, model and result file with place, size and checksum.
  - **The six cloud models are safe.** The session that held them put them in private storage, `BrandeisPatrick/tino-cloud-runs`. Checked here: all six checksums match.
  - The money limits and the full review reports were only on a temporary machine. They are now in private storage, `BrandeisPatrick/tino-private`.
  - **Not done:** a test with a fresh agent. The only try, in the morning, was stopped by a safety filter. The new agent's first task is that test.
- **Next:** Patrick's review with the new agent. Nothing has started.
- **`main` moved forward to the current version** at Patrick's word, from the state of December 2. No history was rewritten and nothing was merged by force. A new agent now starts from `main`.
- **Next:** Patrick's review with the new agent.
- **A curated data set for whoever takes over.** Patrick asked for it on Hugging Face. [`scripts/build_handover.py`](../scripts/build_handover.py) turns the finished runs, the evidence review and the plan's source list into eight tables, `BrandeisPatrick/tino-handover`, private. The [card](../work/data_card.md) has licences, allowed use and gaps. No model was run.
  - 425 recorded scores were computed again from the saved answers: 394 match as they are, 31 once ties or written answers are counted as the run did, none differ.
  - **Found:** 60 of the 764 questions of the `transfer-v4` test are copies, 35 of them with the options in another order. Tests that treat them as separate questions look a little surer than they are. Nothing was changed because of it.
  - The run records show 57 finished runs whose weights are only on the Mac. Older notes say 58; the difference was not traced.
- **`main` now points to the hand-over data set** and holds its card, its builder and these notes, at Patrick's word. No history was rewritten.

## 2027-01-02 — feasibility work

Resumed on a draft from cb093a9. [Phase plan](../research/phases/phase-1/PLAN.md), [attempt ledger](../research/records/runs.jsonl) and [handoff](../research/HANDOFF.md) track the bounded checks separately from model runs. The original locked pages stay in place.

The [implementation check](../research/phases/phase-1/checkpoints/02-implementation.md) matched the public revision metadata and exposed unequal adapter counts. The revised fixtures exercise independent Q/K/V updates and bound labels. Training remains blocked. Next is the synthetic scoring check.

The [scoring check](../research/phases/phase-1/checkpoints/03-evaluation.md) reproduced the hand calculation and retained a stress failure in the historical fitting method. A fixed label can score well across orders. Independent feasibility checks are next. No live metric or manuscript changed.

Checked the [workload](../research/components/analysis.md), template metadata and [smallest paired diagnostic](../research/components/training.md). Held evaluation remains sealed. Kept a malformed interval as a rejection control. All 45 final local checks at this stage pass, while the recorded stress discrepancy persists. Next is independent review of the limited decision.

The [local review](../research/phases/phase-1/REVIEW.md) is complete. Added independent input integrity checks. All 47 tests pass. The [legacy fit failure](../research/components/metrics.md) is retained. Wait for owner review before the original originality gate. No formal study checkpoint, locked criterion, main branch or manuscript changed.
