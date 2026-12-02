# Journal

What we are doing, why, and what comes next, one entry per working day. **Now** is kept current, and new entries go at the end. Earlier days (October 21–29) are told in [docs/TIMELINE.md](docs/TIMELINE.md). Per-run facts are in [runs/INDEX.md](runs/INDEX.md). Results and their significance tests are in [RESEARCH.md](RESEARCH.md) and [docs/PHASE2.md](docs/PHASE2.md).

## Now (December 2)

- **Nothing is running.** The Phase 2 queue and the generative arm finished on November 5 at 03:46. Every job exited cleanly, the queue runner has stopped, and `queue/pending.txt` is empty. The queue's own log is archived in [docs/queue/](docs/queue/).
- **The project is public.** Since December 2 the five released models and the teacher-labels dataset are public on the Hugging Face Hub, at the same revisions as before. The repository carries an Apache-2.0 [LICENSE](LICENSE). The README is rewritten as "train your own decision model on a Mac mini", in English ([README.md](README.md)) and Chinese ([README_zh.md](README_zh.md)), with figures built from the run records by `scripts/readme_figures.py`. Keep the two READMEs in step.
- **Next, when Patrick asks:**
  1. The final Phase 2 write-up (on November 5 he said "not now"). It resolves H1–H6 in docs/PHASE2.md, using the never-seen-suite evaluation of 23 models ([run](runs/20261104-064327-suite-eval-phase2)) for H6. It also updates LESSONS.md, the figures (`scripts/figures.py`), the article (`scripts/build_article.py`) and the published pages. LESSONS.md and the article still quote two-seed means; the README figures use all three seeds.
  2. Open items from going public, none started:
     - "Train your own" still means the `kev-suites` data: `tino/data.py` has no option for a local JSONL file.
     - The 1.7B weights are only on the Mac.
     - The GitHub "About" text still describes the old framing.
     - The machine is a Mac mini (Patrick, December 2: "I did it in my mac mini"). The README and the model cards now say so. The article's title and citation, LESSONS.md (lesson 9), docs/TRACKING.md and the docstring in `tino/guard.py` still say "laptop", written by earlier sessions. The run records hold the chip and memory only; adding `sysctl -n hw.model` to the provenance in `tino/track.py` would record the machine itself.
     - A LinkedIn announcement is drafted (English and Chinese) with four square images in `images/social/`; Patrick posts it himself. `images/social.png` (1280x640) is for the repository's social preview, set in the GitHub settings.
  3. Optional, for the parameter-efficiency question: a 4B point at the 4,000-question scale, and a third 1.7B generative seed.
  4. Optional engineering: make `scripts/think_eval.py` resumable. An abort lost 3.6 hours on October 31.
- **Weights.** Only the five released models are on the Hugging Face Hub (see [docs/MODELS.md](docs/MODELS.md)). The other 58 runs' weights (15.3 GB) sit in `checkpoints/` on the Mac only; whether to upload them is still Patrick's decision. Every run's per-question predictions are in git, so every reported number and the final write-up can be rebuilt without them. Re-scoring a model on new data, or using it, needs its weights.
- **Teacher labels** for the 1.7B, 4B and 8B teachers are on the Hub (`BrandeisPatrick/tino-teacher-labels`, public, with a dataset card; revisions in each teacher run's `final.json`). `configs/tino-distil.json` now pins the 4B labels revision, so it runs as it stands.
- **Cloud sessions.** A personal cloud environment named `tino` holds a Hugging Face token as a network secret for `huggingface.co` (Patrick entered it) and allows the download host `us.aws.cdn.hf.co`. Inference runs there on Linux after `uv sync --frozen` plus `uv pip install mlx-cpu==0.32.3`; training does not, because the memory guard reads macOS counters. `scripts/collect_results.py` reads local checkpoint sizes and local time, so run it on the Mac only.

## October 30

- Tier 1 continued: third seeds of the full-data recipes, students from the unsoftened teacher, and the teacher-weight curve.
- At 13:18 a chat in the OpenAgent app loaded an 8B model through Ollama during `tino-distil-raw`. Free memory fell to 13%, and the guard paused the run for 271 seconds; no steps were lost ([engineering log](docs/ENGINEERING.md)). OpenAgent's model was switched to qwen3:1.7b. Later Patrick shut OpenAgent down ("local testing is done"), and Ollama was stopped.
- Patrick asked whether we could run more or go faster. Only one MLX job fits at a time on 16 GB. He chose to keep the full plan rather than trim it.
- Patrick raised a new question: are decision models more parameter-efficient than generative ones, because they need not spend capacity on producing language? It was recorded in RESEARCH.md and not scheduled ("we deal with this later").

## October 31

- The second seeds of the teacher-weight curve and of the post-trained start finished.
- Patrick: "let's finish what's missing." The missing piece was a fine-tuned generative counterpart of the decision model at the same sizes. That is the generative arm: [`tino/generative.py`](tino/generative.py) and [`scripts/train_gen.py`](scripts/train_gen.py). It uses the same input rows, batches and adapter recipe as the decision model, and the model writes its answer. Accuracy is read from the written answer, with option scores used for calibration.
- A mistake: the CPU checks for the new code ran beside the thinking evaluation. Swap grew 8.3 GB, and the guard aborted that evaluation at question 475 of 800, losing about 3.6 hours. The rule since then: heavy checks run only with `queue/hold` set, at a job boundary.
- The first GPU smoke run ran out of memory generating 16 answers at once. Answers are now generated one question at a time, each with its own cache.
- Patrick: "full speed, plus analysis and reflections." The generative arm moved ahead of the remaining ablation seeds. The interim three-seed analysis went into docs/PHASE2.md, with paired tests in [`scripts/seed_compare.py`](scripts/seed_compare.py).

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

- The queue finished at 03:46. Paired tests were added for size, for distillation at 1.7B, and for decision against generative ([`docs/seed_compare.json`](docs/seed_compare.json)). The results are in RESEARCH.md, at the end of the parameter-efficiency section. A 0.6B decision model is as accurate as the 1.7B generative one, and it answers about nine times faster. The decision model's lead did not shrink with size, so the idea that writing language costs capacity is not confirmed. One 1.7B generative seed diverged during training.
- Patrick deferred the final write-up ("not now").
- Patrick asked whether everything is recorded, so that this chat could be closed and the local copy deleted. Git was fully pushed. The gaps were:
  - the day-by-day record after October 29;
  - a stale schedule in docs/PHASE2.md;
  - working rules that existed only in the assistant's memory for this folder;
  - the queue logs;
  - 15.3 GB of weights that exist only on the Mac.
- The first four gaps are closed by this journal (Patrick: "we should have a journal.md record what we are doing"), by [`CLAUDE.md`](CLAUDE.md) with the working rules, and by [docs/queue/](docs/queue/).

## December 2

- Patrick asked to make the models public and to rewrite the README in the style of MiniMind's, as "train your decision model in a Mac mini", in Chinese and English, with graphs and concise wording. The work ran in a cloud session, not on the Mac.
- **Public.** The five model repos were private and the session had no Hugging Face login. Patrick entered a token in a secure form, and the repos were switched to public after their cards and config files were checked. He then chose to make the teacher-labels dataset public too (it holds indices, labels and log-probabilities, no question text; a dataset card was added first) and to license the repository under Apache-2.0, as the model cards already said.
- **Checked from the public Hub.** `Decider.load("BrandeisPatrick/tino-distil")` loads and answers in the cloud session. The README's example output is that real output.
- **Two findings while writing.**
  - The released model does not do date arithmetic. It answered "returnable" at 0.87 for an order placed 40 days ago under a 14-day window, and it gets the model cards' own refund example wrong. The README says so under Limits, and its figures use a support-ticket example with the model's real probabilities.
  - RESEARCH.md said the 0.6B decision model answers "about nine times faster" than the 1.7B generative one. That compared times from two different test sets. On one test set the ratio is 5.6 (decision-v7) to 7.9 (transfer-v4). A dated correction is in RESEARCH.md, and the README quotes same-size, same-test-set ratios.
- **README.** Seven figures in [images/](images/), every number in `images/stats.json`. The figures, the Chinese version and an independent check of every number, command and link against the run records were done by subagents. The check caught a false sentence ("no decision run diverged": six small-data LoRA runs collapsed), a smoke command that would have committed into a reader's clone, and two timings from different test sets shown as one; all were fixed. At 4,000 questions, 6 of 21 LoRA runs have now failed across both phases (LESSONS.md says 5 of 15, the Phase 1 count). Wording about the machine: the runs were measured on an Apple M4 with 16 GB, the chip and memory of the base Mac mini.
- `docs/MODELS.md` and the generator text in `scripts/collect_results.py` were changed by hand to say "public"; the generator itself was not run (see **Now**).
- Patrick: "Push merge to main." The work branch (`claude/modest-goldberg-iqs7zf`, four commits plus this note) was fast-forwarded into `main`, so the new README is the repository's front page.
- Patrick: "I want model card replaced (anything you recommended)." All five cards were rebuilt from the run records and uploaded with `scripts/publish.py --card-only`, which changes `README.md` on the Hub alone. Each run's `checkpoint.json` keeps its pinned weights revision and gains a `card_revision`; the weights at each repo's head are the same file as at the pinned revision.
  - Each card now shows the support-ticket example with that model's own output, recorded in [`docs/card_examples.json`](docs/card_examples.json) by loading every model from the Hub at its pinned revision. All five answer it sensibly, and all five fail the date check (0.68 to 0.92 "returnable" for a 40-day-old order under a 14-day window), which each card states under Limits.
  - Also new on the cards: the family table, the seed range of the recipe, score-question accuracy, a link to the README, and the hardware as recorded.
  - An independent check of the generated cards before upload found two errors inherited from the old cards and both are fixed: `tino-distil-a1` described itself as trained on "a mix of gold labels" with a gold weight of 0.0, and "confident error" was defined as an error rate among confident answers when the code computes the share of all answers that are confident and wrong.
- Patrick: "Let's create a LinkedIn post", then "max 4 images". Draft text in English and Chinese, and four 1200x1200 images built by `scripts/readme_figures.py`: the cover, seed spread, calibration, and deciding against writing. Their numbers are the README's.
- The commits after the merge above (card template, recorded examples, card revisions, social images) are on the work branch until Patrick asks for them on `main`.
- Patrick gave the post his own wording ("hi guys, I am patrick, I have been training LLM since 2022 ... I did it in my mac mini"). The post was rewritten in that voice. That sentence also settles the machine: a Mac mini. The cards, which had said "laptop" after the old cards, were uploaded again with "Trained with MLX on a Mac mini (Apple M4, 16 GB of unified memory)", and the README note now says the same.
- Patrick picked the README's training figure for the post ("I like this photo"). The four images are now the cover, one training run on a Mac mini, seed spread, and deciding against writing; the calibration image stays in `images/social/` as `extra-calibration.png`.
- Patrick: "Less text and second image only need top 3 plots." The four images were simplified: the training image shows only loss, accuracy and free memory (no guard lines), the cover lost its description and captions, and the two graphs carry one-line takeaways.
- Patrick found "the seed moves accuracy more than the method" too negative for the post. Image 3 is now "A 43 MB adapter matches full fine-tuning" (0.811 against 0.816 on trained sources, 0.637 against 0.612 on new ones, a file about 50 times smaller). The seeds image stays as `extra-seeds.png`. The post's three findings are now the adapter, calibration from distillation, and deciding against writing; the line about date arithmetic was dropped from the post and stays in the README and the model cards.
- Patrick asked for a size comparison on image 3. `03-adapter.png` is now two bars, the 43 MB adapter against the 2.1 GB full fine-tune, with the accuracy stated in one line and checked by the script on both test sets. A spare, `extra-model-size.png`, compares the 0.6B and 1.7B adapters on the three test sets in case he meant model size.
- Patrick: "One graph ... a box comparison showing size differ." `03-adapter.png` is now two squares with areas proportional to file size (43 MB against 2.1 GB). The model-size spare was removed.
- Patrick asked for a performance bar above the boxes ("different size but same performance"). `03-adapter.png` now shows accuracy on new sources (0.637 against 0.612) as two bars, with the file-size squares below.
- Patrick: "Beautify it." `03-adapter.png` was laid out again in the cover's tile style: an accuracy panel with track bars and a file-size panel with the two squares grouped in the centre. Numbers unchanged.
- Patrick: "Beautify all four graphs. Maybe one can show four types we did distil etc." All four now share the cover's tile style. Image 3 is `03-types.png`, "Four ways to train a decision model": accuracy on new sources for the full fine-tune, adapter, distilled and teacher-only recipes, and their file sizes as squares to scale. It makes no claim that the four are equally accurate, since teacher-only is about 5 points lower on trained sources. Image 4 is now bars for accuracy and seconds per question at 0.6B. The two-type image is kept as `extra-adapter.png`.
