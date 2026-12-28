# Phase 2: making the four answers hold up

Phase 1 (October 22–25) answered RQ1–RQ4 with 27 training runs at one student size, one teacher, two seeds where it mattered, and Kev's own test suites. This plan lists what a reviewer would still ask for, states the hypotheses before the runs, and prices every block in hours on the 16 GB M4 so the scope can be chosen deliberately. One job runs at a time, under the memory guard, with every run tracked as before.

## What Phase 1 cannot yet claim

| Gap | Why it matters | Fix |
|---|---|---|
| One or two seeds per cell | Out-of-domain accuracy moves up to 4.6 points between seeds; most ablation cells are one seed | Three seeds per full-data recipe, two per ablation cell, means ± SD and pooled paired tests |
| One student size, one teacher | Nothing says whether the ordering of recipes, or calibration transfer, survives a bigger student or teacher | Students at 0.6B and 1.7B (4B optional); teachers at 1.7B, 4B and 8B |
| Test suites chosen by the reference model's author | transfer-v4 and transfer-v9 are Kev's suites; a method tuned on Kev's development splits may look better on them than elsewhere | Five suites from the same dataset revision that none of our models or ablations ever saw: SemIf, Scienthoon, the binding diagnostic, the public-pool trio (ARC, OpenBookQA, CommonsenseQA) and transfer-r3 |
| Reference numbers from other code | Kev-0.6B's 0.808 / 0.642 come from Kev's harness and splits | Load Kev-0.6B's published adapter and head into this harness and score it on the same splits |
| Thinking compared on 200 questions | ±6-point interval cannot separate +3 from zero | 800 development questions (±3.4) |
| Many paired tests, no correction | Fourteen comparisons in Figure 3 of the article; one of them at p = 0.02 | Holm correction within each question's family; a claim needs the corrected interval to exclude zero and the sign to agree across seeds |
| Precision tied to fp32 | Larger students need a bf16 backbone; a size comparison across precisions is confounded | A 0.6B adapter trained with the same bf16 backbone as the 1.7B runs |

## Rules fixed before any run

- Primary metric stays transfer-v4 test accuracy. Secondary: decision-v7 test, transfer-v9 test, Brier, raw and calibrated ECE, the fitted temperature, and the five new suites.
- Selection on development splits only. Test splits and the new suites are read once per released model, after selection. Ablations report development splits.
- Every full-data recipe gets three seeds; every retained ablation cell two. Seeds change data order, LoRA initialisation and dropout.
- Comparisons are paired on the same questions, pooled over seeds: percentile bootstrap intervals and the exact McNemar test, Holm-corrected within each research question. A difference is claimed when the corrected interval excludes zero and every seed agrees in sign; otherwise it is reported as a lean.
- Nothing is tuned on the new suites. All released and new models are scored on them from their published weights, in one pass, at the end.
- Hypotheses H1–H6 below are recorded now; the write-up reports each as confirmed, refuted or undecided.

## Hypotheses

- **H1 (RQ1, stability).** With lr ≤ 1e-4 and fixed alpha, no full-data run collapses (0 of ≥ 15), and at 4,000 questions sane configurations collapse at most 1 time in 6 over the added seeds. Attention-only adapters do not beat all-projection adapters on transfer-v4 once each has three seeds.
- **H2 (RQ2, method).** At 0.6B the adapter and the full fine-tune stay within ±2 points on trained sources and the adapter's out-of-domain lean stays inside [−1, +4] points after Holm correction: a tie. At 1.7B the adapter gains at least 5 points on transfer-v4 over the 0.6B adapter (Kev's ladder: 0.620 at 0.6B, 0.790 at 4B, 0.796 at 8B on its development split).
- **H3 (RQ3, thinking).** On 800 development questions, reasoning first stays within ±4 points of direct answering overall, gains on rule-following sources, and loses on QNLI; the post-trained start stays indistinguishable from the base start with a second seed.
- **H4 (RQ4, calibration transfer).** Every distilled student, from every teacher size, needs a temperature in [0.8, 1.1]; students trained on an *unsoftened* teacher (temperature 1 instead of the fitted 9.0) come out over-confident (temperature ≥ 1.5), which would show that the fitted softening, not the teacher per se, carries the calibration.
- **H5 (RQ4, teacher size).** Teacher-only students improve on transfer-v4 monotonically with teacher size (1.7B < 4B < 8B) and the in-domain cost of teacher-only training shrinks with the 8B teacher but does not vanish; half-teacher students match gold-label accuracy for every teacher.
- **H6 (new tests).** The ordering of recipes on the public-pool trio matches transfer-v4; distilled students have lower raw ECE than gold-label students on every new suite; on SemIf perturbation pairs, no recipe keeps both siblings correct more than 60% of the time.

## Experiment matrix

Hours are wall-clock on the M4 from measured Phase 1 rates (0.6B adapter or distil run: 3.2 h; full fine-tune: 3.1 h; 4,000-question ablation: 0.9 h; 4B teacher labelling: 2.6 h; thinking model: 31.6 s per question). Rates for 1.7B come from the smoke run recorded below.

### Tier 1: seeds, statistics, new tests (about 50 h)

| ID | Runs | Hours | Answers |
|---|---|---|---|
| S1 | Third seed of tino-finetuned, tino-adapter, tino-distil, tino-distil-a1 | 4 × 3.2 = 13 | RQ2, RQ4: three-seed means and corrected tests |
| S2 | Second seed of tino-adapter-post | 3.2 | RQ3b with two seeds |
| S3 | Teacher weight 0.25 and 0.75 at full data, two seeds each | 4 × 3.2 = 13 | RQ4: the full α curve |
| S4 | Half-teacher student with the teacher unsoftened (T = 1), two seeds | 2 × 3.2 = 6.5 | H4: what carries calibration |
| S5 | Second seed for the eight informative 4k cells (full fine-tune, rank 4, rank 64 fixed alpha, lr 5e-5, Brier, α 0.25, α 1.0, 1k full fine-tune) | 8 × 0.9 = 7 | RQ1: every cell at two seeds |
| T1 | Thinking vs direct on 600 more development questions | 5.5 | RQ3a at ±3.4 points |
| N1 | Score every released and new model on the five new suites, plus two probes: option-order permutation consistency and a state-removed control | < 1 | H6; how much of each answer comes from the state |
| B1 | Kev-0.6B in this harness (convert its adapter and head; verify against its card: 0.801 development, 0.620 transfer-v4 development) | engineering, < 0.5 h compute | A same-code reference row in every table |

### Tier 2: teacher size (about 28 h)

| ID | Runs | Hours | Answers |
|---|---|---|---|
| K1 | Label all splits with Qwen3-1.7B (4-bit, non-thinking) and Qwen3-8B (4-bit) | 1.5 + 6 | Teacher accuracy ladder, soft labels at three sizes |
| K2 | Half-teacher students from the 1.7B and the 8B teacher, two seeds each | 4 × 3.2 = 13 | H5 |
| K3 | Teacher-only students from the 8B teacher, two seeds | 2 × 3.2 = 6.5 | H5: does a better teacher close the in-domain gap |

### Tier 3: student size (about 43 h without M3 and M4)

| ID | Runs | Hours | Answers |
|---|---|---|---|
| M0 | 0.6B adapter with the bf16 backbone, one seed | 3.2 | The precision control for every 1.7B comparison |
| M1 | 1.7B adapter, three seeds | 3 × 8 = 24 | H2: the size step for the adapter |
| M2 | 1.7B half-teacher student (4B teacher), two seeds | 2 × 8 = 16 | Does calibration transfer survive a bigger student |
| M3 | 1.7B full fine-tune in bf16 with Adafactor, if it fits under the guard, one or two seeds | engineering + about 12 per seed | H2 at the second size |
| M4 | 4B adapter on a locally quantized 4-bit base, 4,000 questions, one seed (optional) | about 6 | A third point on the size curve, ablation scale only |

### Out of scope on this machine

Distilling from the thinking teacher at full data (about 60 h of generation), 8B students, and more than one seed at 4B.

## Order of work

1. Tier 1 in one queue (S1–S5, T1), about two days, while B1 and N1 are built and run between jobs.
2. Tier 2 labelling and students, about one day.
3. Tier 3 once M0 and the smoke run confirm memory and time; M3 and M4 only if the hours fit.
4. Re-score everything on the new suites, update `RESEARCH.md`, regenerate figures, add a scaling figure (student size × teacher size) and the new-suite table to the article as v0.2.

## How it runs

Everything above except M3 and M4 is queued, in this order, in `queue/pending.txt` by `scripts/queue_run.sh` (one job at a time, low priority, under the guard): the Tier 1 jobs in `scripts/phase2_tier1.jobs`, then `scripts/phase2_tier23.jobs`. The first suite evaluation (`configs/suite-eval.json`: the Phase 1 models and the Kev port) runs right after the first Tier 1 job; the last job scores every Phase 2 model on the same suites (`configs/suite-eval-phase2.json`). Lines can be added to the pending file while the queue runs. Before each job the runner waits until the Mac has memory to spare (the guard's free-memory level at or above 35% for three checks a minute apart, and no Ollama model loaded), so a crowded machine delays the queue instead of aborting job after job. Creating `queue/hold` pauses the queue at the next job boundary (another session's timing-sensitive work, for example); removing it continues. The Kev port is `scripts/kev_port.py`; the suite evaluation and probes are `scripts/eval_suites.py`.

## 1.7B smoke run, measured October 29

Adapter recipe on `Qwen/Qwen3-1.7B-Base` (revision `ea980cb0`), bf16 backbone, 240 questions, 25 steps, under the guard: run [`20261029-170321`](../runs/20261029-170321-tino-adapter-1.7b-smoke). 18.5M trainable parameters; 4.9 GB peak MLX memory against 4.0 GB for the 0.6B adapter; 206 tokens per second against 470 for the 0.6B at the same step, so 2.3 times slower. Training completed. The guard then stopped the run during the final evaluation because system swap had grown 3.1 GB: the Mac already had 6 GB swapped out before the run started, and evaluation batches use a 4,096-token budget. Two consequences for Tier 3: evaluation at 1.7B uses the training budget of 2,048 tokens, and memory-heavy applications are closed for the long runs. Estimate: about 8 h per full-data 1.7B run (7.4 h of training plus slower evaluations).

## Total

Tier 1 about 50 h, Tier 2 about 28 h, Tier 3 about 43 h without M3 and M4: about five days of continuous compute, one job at a time, with the laptop usable but slower throughout. Tier 1 alone is about two days; Tiers 1 and 2 about three.

## Progress

### October 29, evening

- **Queue.** Started 20:59 with the Tier 1 jobs. The first, `tino-adapter-s2`, was stopped by the guard at step 680 of 2,881 when system swap grew past the 3 GB rule while the machine was busy with other work (run [`20261029-205913`](../runs/20261029-205913-tino-adapter-s2); [engineering log](ENGINEERING.md)). The rule is now 6 GB in every config, and the job restarted at 23:07 as run `20261029-230744`, which was stopped again at 23:26 with free memory at 9%: another session had loaded an 8B model in Ollama (7.4 GB, wired). The pending jobs were held aside so the queue would not abort them one after another, the model was unloaded, and the sessions on the machine agreed by message to stay off models over 2 GB while the queue runs; `tino-distil-s2` (run `20261029-232613`) continued alone, and the 33 remaining jobs resume behind the runner's new memory pre-check.
- **B1 and the Kev port, done.** Run [`20261029-214858-suite-eval`](../runs/20261029-214858-suite-eval) scored the nine Phase 1 models and Kev-0.6B on the never-seen suites and the two probes (79 minutes, 0.04 s per question). The port is validated: on the two development splits Kev's card reports, it scores 0.809 on decision-v4 (card 0.801) and 0.631 on transfer-v4 (card 0.620), within a point of both, with a fitted temperature of 1.74.

Accuracy on suites no run was selected on (raw, one pass each):

| Model | SemIf (252) | Scienthoon (873) | Binding (560) | Public trio (348) | transfer-r3 (1,260) |
|---|---|---|---|---|---|
| tino-finetuned | 0.623 | 0.450 | 0.562 | 0.500 | 0.642 |
| tino-finetuned-s1 | 0.615 | 0.424 | 0.573 | 0.514 | 0.620 |
| tino-adapter | 0.591 | 0.564 | 0.639 | 0.532 | 0.644 |
| tino-adapter-s1 | 0.587 | 0.477 | 0.636 | 0.540 | 0.675 |
| tino-adapter-post | 0.667 | 0.507 | 0.677 | 0.489 | 0.643 |
| tino-distil | 0.639 | 0.494 | 0.677 | 0.543 | 0.653 |
| tino-distil-s1 | 0.619 | 0.481 | 0.662 | 0.540 | 0.664 |
| tino-distil-a1 | 0.690 | 0.515 | 0.648 | 0.543 | 0.658 |
| tino-distil-a1-s1 | 0.635 | 0.532 | 0.646 | 0.489 | 0.642 |
| kev-0.6b | 0.599 | 0.392 | 0.652 | 0.537 | 0.636 |

First reading, before any test (two seeds per recipe, so differences under about 4 points are noise, as in Phase 1):

- The full fine-tune is the weakest recipe on the binding diagnostic (0.56–0.57 against 0.64–0.68 for every adapter-based model) and on transfer-r3 (0.62–0.64 against 0.64–0.68): the same direction as its Phase 1 out-of-domain gap.
- The distilled students sit at or above the gold-label models on every suite except Scienthoon, and their raw calibration is better on every suite (ECE 0.04–0.20 against 0.11–0.35 for the gold-label models), as H6 predicts.
- Scienthoon splits by question type: the queue choice is answered at 0.71–0.87 by the tino models and 0.53 by Kev; the priority score sits at 0.16–0.31 for every model; the anger question at 0.40–0.56.
- Kev-0.6B lands with the tino adapters on binding, the public trio and transfer-r3, and below them on SemIf and Scienthoon.
- SemIf's own protocol (family-balanced accuracy, the `semif` entry of each model): 0.60–0.72 on the 144 authored rows, where SemIf reports 0.813 for Qwen3.5-4B's direct logits, and 0.54–0.71 on the 108 perturbed rows (reference 0.723). On the 36 perturbation bases, the share where all three perturbations (option reversal, criterion wrapper, irrelevant context) are answered right is 0.39–0.61; `tino-adapter-post` reaches 0.61, so H6's 60% line is not settled on 36 bases. The base is right but a perturbation wrong on 3–17% of bases.
- Option-order probe: reversing the options leaves the answer unchanged on 0.59–0.97 of choice questions, by model and suite. `tino-distil` (0.84 on transfer-v4, 0.91 on SemIf, 0.88 on binding) and Kev-0.6B (0.85, 0.83, 0.91) are the steadiest; the teacher-only students the least (0.68–0.80 on the same suites); the public trio is the least stable for everyone (0.63–0.78).
- State-removal probe: with the state blanked, accuracy drops by 15–27 points on transfer-v4 development, 5–19 on binding and 27–40 on SemIf. Every model reads the state.
- One defect surfaced and was fixed: the SemIf perturbation groups came out empty because perturbed rows point at their base through `_meta.parent_id`, not the group id. `scripts/eval_suites.py` now follows `parent_id` and reports SemIf's family-balanced accuracy; `--rescore` recomputed this run from its saved predictions, so no model was re-run.

### October 31: three seeds, the teacher-weight curve, and reflections

Twenty full-data runs are finished: three seeds of the four main recipes, the teacher-weight curve at 0.25 and 0.75 (two seeds each), the unsoftened-teacher control (two seeds) and a second seed of the post-trained start. None collapsed. Comparisons come from [`scripts/seed_compare.py`](../scripts/seed_compare.py), numbers in [`seed_compare.json`](seed_compare.json): each question's correctness averaged over a recipe's seeds, a paired sign-flip permutation test, a bootstrap 95% interval, Holm's correction within each research question. Following the rule above, a difference is a claim only when the corrected test passes and every seed-matched pair agrees in sign; otherwise it is a lean. The final write-up repeats this with all seeds once the queue ends.

Test accuracy, mean ± standard deviation over seeds; calibration on new sources (transfer-v4 test):

| Recipe | Seeds | Trained sources | New sources | Hardest (v9) | ECE raw | ECE after scaling | Temperature |
|---|---|---|---|---|---|---|---|
| Full fine-tune | 3 | 0.816 ± 0.005 | 0.612 ± 0.005 | 0.534 ± 0.010 | 0.166 | 0.049 | 2.52 |
| Adapter (teacher weight 0) | 3 | 0.811 ± 0.007 | 0.637 ± 0.021 | 0.557 ± 0.010 | 0.128 | 0.046 | 1.95 |
| Teacher weight 0.25 | 2 | **0.826** ± 0.008 | 0.638 ± 0.018 | 0.553 ± 0.002 | 0.055 | 0.055 | 0.95 |
| Teacher weight 0.5 | 3 | 0.810 ± 0.010 | 0.624 ± 0.013 | 0.549 ± 0.006 | **0.045** | 0.052 | 0.87 |
| Teacher weight 0.75 | 2 | 0.786 ± 0.004 | 0.619 ± 0.002 | 0.543 ± 0.001 | 0.048 | 0.053 | 0.80 |
| Teacher only | 3 | 0.760 ± 0.009 | 0.640 ± 0.028 | 0.552 ± 0.021 | 0.068 | 0.058 | 0.89 |
| Teacher 0.5, unsoftened (T = 1) | 2 | 0.797 ± 0.008 | 0.628 ± 0.025 | 0.549 ± 0.018 | 0.093 | 0.050 | 1.42 |
| Adapter, post-trained start | 2 | 0.813 ± 0.003 | 0.613 ± 0.004 | 0.534 ± 0.003 | 0.162 | 0.080 | 1.92 |

**What the seeds now support**

- **The adapter transfers better than the full fine-tune** (RQ2). +2.3 points on transfer-v9 (interval +0.9 to +3.6, Holm p 0.006, every seed agrees): a claim. +2.5 on transfer-v4 is a lean, because seed 0 disagrees (−0.5). In domain they tie (−0.5). H2 predicted a tie inside [−1, +4]: the edge is inside that band but no longer zero.
- **Teacher weight buys in-domain accuracy only at 0.25, and nothing out of domain** (RQ4). In domain, accuracy rises from 0.811 at weight 0 to 0.826 at 0.25 (+1.6, a claim on two seeds), then falls: 0.810, 0.786, 0.760. Teacher-only costs 5.1 points (claim) and 0.75 costs 2.5 (claim). On new sources no weight differs from gold labels: every gap is within ±1.7 points and none is significant. Phase 1's out-of-domain edge for teacher-only was seed luck: its seeds score 0.671, 0.626 and 0.622.
- **Calibration is what distillation buys.** Distilled students' raw ECE on new sources is 0.045–0.068 against 0.128–0.166 for gold-label models, and their temperatures are 0.78–0.95 against 1.9–2.5, on every seed. After temperature scaling every recipe lands at 0.046–0.058 except the post-trained start (0.080).
- **The softening carries most of it** (H4). Students of the unsoftened teacher come out over-confident (temperature 1.37–1.47, raw ECE 0.093, twice the softened students' 0.045) and gain no accuracy (−1.3 in domain, a claim within RQ4 that does not survive correction across all tests). H4 predicted a temperature of at least 1.5 and a [0.8, 1.1] band for softened students: the direction holds, both thresholds miss slightly (1.42; one softened student at 0.78).
- **The post-trained start transfers worse** (H3, second half). Equal in domain, −2.3 on transfer-v9 (claim, interval −4.0 to −0.6) and −2.4 on transfer-v4 (lean), and the worst calibrated after scaling. H3 expected no difference.
- **No collapses** in 20 full-data runs (H1, full-data half). The ablation half waits for S5.
- **Best model so far: teacher weight 0.25.** 0.826 / 0.638 / 0.553 with raw ECE 0.055: it clears the in-domain bar and misses the new-source bar (0.642) by 0.4 points and the ECE bar (0.05) by 0.005, on two seeds.
- **Direct answering by the 4B instruct model** on the T1 subset: 0.798 on trained sources and 0.700 on new sources at 0.31 s per question, raw ECE 0.19 and 0.28. The thinking half is running.

**Reading across.** Out-of-domain accuracy barely moves with the training signal: every 0.6B recipe sits at 0.61–0.64 on new sources, with seed spread up to 2.8 points, while the 4B teacher scores 0.70. What moves it is how much of the pretrained network a method changes or starts from: the full fine-tune and the post-trained start both lose about 2.3 points on the hardest suite. That is a hypothesis, not a result. It bears on the parameter-efficiency question in RESEARCH.md: at a fixed size, limiting what changes helps transfer; Tier 3 and the generative arm test whether size does.

**Reflections**

- **Single seeds misled twice.** Both Phase 1 conclusions that rested on one seed moved by 4–5 points. Third seeds turned the adapter's out-of-domain lean into a claim on the hardest suite and the teacher-only edge into nothing. The three-seed rule was the most valuable decision in Phase 2.
- **Effects with a mechanism replicated; small accuracy gaps did not.** The temperature split between distilled and gold-label models held on every seed from the first run. Out-of-domain accuracy gaps under 3 points flipped sign between seeds more often than not.
- **The machine was the main risk, not the code.** Four memory incidents in two days: an 8B Ollama model (two aborts), a one-word OpenAgent chat (a 4.5-minute pause), and CPU checks of mine beside the thinking evaluation (an abort that cost 3.6 hours). The guard turned each into a pause or a clean abort with its record kept, and the Mac never froze. On unified memory, the CPU and the GPU share one pool: "it runs on the CPU" does not mean "it is safe beside a job".
- **Long jobs should save as they go.** Training pushes its record at every evaluation and lost at most one interval to an abort; the thinking evaluation saves only after each model and lost everything at question 475.
- **Tiny-model tests catch logic, not scale.** The generative arm passed every CPU check, then ran out of GPU memory on its first real development check (fp32 caches for 16 long prompts). Memory has to be estimated at full size; the GPU smoke run is the test that counts.
- **The queue design held.** One job at a time, a memory pre-check, a hold file and a guard in every job let several sessions share a 16 GB Mac for two days without losing a training run.

**Thinking against direct answering (T1, finished November 1, 00:27).** Qwen3-4B on 800 development questions, paired question by question ([run](../runs/20261031-165141-think-eval-800)):

| Subset | Questions | Thinking | Direct | Difference (95% interval) | McNemar p |
|---|---|---|---|---|---|
| All | 800 | 0.786 | 0.749 | +3.8 (+1.0 to +6.5) | 0.010 |
| Trained sources (decision-v7) | 400 | 0.818 | 0.797 | +2.0 (−1.2 to +5.0) | 0.28 |
| New sources (transfer-v4) | 400 | 0.755 | 0.700 | +5.5 (+1.0 to +10.0) | 0.021 |

Thinking costs 33.9 s per question against 0.31 s (110 times), with a median of 910 thinking tokens; 151 of 800 answers (19%) hit the 2,048-token cap. The largest gains are on MMLU (+12.5, p 0.04) and offensive-tweet detection (+12.5, p 0.09); QNLI and PAWS do not move. H3, first half: the overall gain is inside ±4 points as a point estimate, but its interval reaches +6.5 and excludes zero, so reasoning does help, mostly on new sources. "Loses on QNLI" is refuted (0.863 both ways); "gains on rule-following sources" cannot be read from this subset, which has too few of them. A 0.6B student scores about 0.81 / 0.62 on the test splits in 0.05 s.

**Order from here.** At Patrick's request ("full speed"), the generative arm went next. Its memory fix passed the CPU checks with the queue held after T1, both GPU smoke runs passed, and the first 0.6B generative run started on November 1 at 01:12. Estimated finish times, from measured rates:

| Work | Ends about |
|---|---|
| Two 0.6B generative runs (about 6 h each) | November 1, 13:00 |
| S5 ablation seeds (8 × 0.9 h) | November 1, 20:00 |
| Tier 2: 1.7B and 8B teacher labels, six students | November 2, 23:30 |
| Tier 3: bf16 control, five 1.7B runs | November 4, 19:00 |
| Final suite evaluation | November 4, 21:30 |
| Two 1.7B generative runs (about 13 h each) | November 6, early morning |

**Status, November 5.** Everything in the schedule above finished by November 5 at 03:46, ahead of the estimate because the 1.7B runs took about 6 hours each and the 1.7B generative runs about 8.6. Every job exited cleanly. The size, 1.7B distillation and generative comparisons are tested in [`scripts/seed_compare.py`](../scripts/seed_compare.py) and written up in [RESEARCH.md](../RESEARCH.md). Resolving H1–H6 one by one, including the never-seen-suite evaluation of 23 models for H6, is the next write-up. Current state and next steps: [JOURNAL.md](../log/journal.md).
