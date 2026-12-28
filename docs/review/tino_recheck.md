# Tino evidence check, 2026-12-28 (UTC)

Source: tino at 989f4081f122525f251e92ca4d1afd0282949ba8, checked in a copy (tino-check, own .git with no remote). Manuscript: copy of brandeispatrick/manuscripts/tino at fca8d82. No training, no --smoke, nothing committed or pushed. S = .

## A. Set-up and the five checks: all pass

| Command | Expected | Result |
|---|---|---|
| `uv sync --frozen --group cloud` | installs | ok, 22 s. libjemalloc2 was already present, so apt-get was not run. `HF_HUB_DISABLE_XET=1` set |
| `cloud_queue.py --list` | 6 lines, all done | 6 lines, all done |
| `cloud_compare.py` | no change in git | docs/cloud_compare.json byte-identical |
| `collapse_probe.py` | 10 lines | 10 lines |
| `train_torch.py --check` | 3e-7 or less | schedule 8.8e-10, AdamW 2.4e-07, distillation gradient 6.0e-08 |
| `check_torch.py` | about 6e-06 | **6.35e-06**, 395 tensors, cosine 0.99999982, worst tensor 2.24e-05; plain against checkpointed 0. 5 min 21 s, exit 0 |

The earlier HTTP 403 did not come back: Qwen/Qwen3-0.6B-Base and BrandeisPatrick/tino-adapter downloaded from huggingface.co.
Extra: `seed_compare.py` rewrites docs/seed_compare.json byte-identically (all 39 tests). `insights.py` reproduces its whole `blend` (cascade) section exactly; other sections change because it now also globs in the six cloud runs (correlation over 35 runs, not 29) and the random stream shifts. The committed insights.json is therefore not regenerable as-is.

## B. Manuscript: passes, blocker resolved

- `make verify`: exit 0, no output from either checker.
- `python3 audit.py tino-check check-data --fetch` (Python 3.12.3, NumPy 2.3.5): "Verified 27 finished runs, 30 cloud archives, 39 archived tests, 15 historical cascade rows and 297 input checksums." Exit 0, 12.8 s.
- All 14 public files were fetched and matched (8 teacher-label, 6 kev-suites). They are in check-data.
- My first call failed with "Keep data outside the repositories": I had put the cache under the manuscript copy's parent folder. That was my path, not the evidence.
- The audit cannot refit temperatures: Mac calibration logits are not saved. It covers 27 + 9 = 36 of the 42 finished full-data runs; the six runs with a 1.7B or 8B teacher (tino-distil-t1.7b, -t8b, -t8b-a1) are outside it.

## C. Numbers

| Claim | Verdict | Exact |
|---|---|---|
| 107 run records | right | 107 directories; breakdown below |
| 27 audited runs | right | 21 Mac + 6 cloud |
| 39 accuracy comparisons | right | 13 recipe pairs x 3 test sets; families RQ2 9, RQ4 15, H4 3, RQ3b 3, PE 9 |
| 15 cascade replays | right | 5 recipes x 3 test sets (11 runs, 33 run-level replays) |
| 30 cloud prediction files | right | 6 finished runs x 5; 15 more files exist from 3 cloud smoke runs |
| Adapter 43 MB against 2.1 GB | right | 42,513,474 and 2,075,170,234 bytes (48.8x). The adapter still needs the base model. The large file includes 155.6M frozen embedding weights; trained weights are 10.6M against 441.0M |
| Adapter minus full, transfer-v9, +2.27 | right | 55.67% minus 53.40% = +2.268; archived 95% interval 0.87 to 3.64; raw p 0.00185; Holm in RQ2 (9 tests) 0.0111; Holm over all 39 0.0555; seeds +0.40, +3.48, +2.93 |
| Label 63.66%, 50% teacher 62.39% (v4, 764 questions) | right | 1,459 and 1,430 correct of 2,292; seed differences +2.36, -2.49, -3.66 |
| Raw ECE 12.82 / 4.51 | right | same from logits and from final.json |
| Scaled ECE 4.56 / 5.24 | right | same |
| Replay 63.81 to 72.38 at 64.01% | right | 975 and 1,106 of 1,528; 978 calls. Two seeds, recipe tino-distil-a025 |
| Random asking gives about 70.6% | right for teacher-replaces-student only | 70.62%. With the replay's own blend it is 69.53% |

Differences worth knowing, none in the listed numbers:
- TAKEOVER_PROMPT.md result 2 says label calibration error is "12 to 18" on transfer-v4. Per run it is 11.1 to 18.3 (seven runs).
- The 4B's 77.5% on decision-v7 covers the 1,324 of 1,440 questions it can letter; over all questions it is 71.25%.
- 7 of the 39 tests survive Holm over all 39; the adapter-against-full result does not.

### The adapter result under other uncertainty (new)

| Test set | Difference | 95%, questions | 95%, groups | p, questions / groups | t test on 3 seed pairs |
|---|---|---|---|---|---|
| decision-v7 | -0.51 | -1.53 to 0.51 | -1.65 to 0.67 | 0.3464 / 0.4194 | p = 0.31 |
| transfer-v4 | +2.49 | 0.61 to 4.41 | 0.50 to 4.49 | 0.0105 / 0.0167 | p = 0.24 |
| transfer-v9 | +2.27 | 0.84 to 3.67 | 0.83 to 3.74 | 0.0019 / 0.0024 | p = 0.14 |

Three seeds are too few to generalise over training runs: treating seeds as the sample, p = 0.14 on transfer-v9.

### The 107 records

| Kind | Records | Finished | Stopped or incomplete |
|---|---|---|---|
| Full-data training (15,576 questions) | 47 | 42 (36 Mac, 6 cloud; 38 decision, 4 generative) | 5 (one is the collapse) |
| 4,000-question training | 23 | 23 (5 collapsed) | 0 |
| 1,000-question training | 3 | 3 (1 collapsed) | 0 |
| Teacher labelling | 4 | 3 | 1 |
| Zero-shot evaluation | 3 | 2 | 1 |
| Suite evaluation | 2 | 2 | 0 |
| Collapse probes (200 steps, stopped by design) | 8 | 0 | 8 (1 stopped before step 20) |
| Smoke runs | 17 | 13 | 4 |
| Total | 107 | 88 (75 without smoke) | 19 |

Collapsed: 7 (six finished small runs and the cloud label run, seed 2). Two more finished small runs did not learn but are not flagged: abl-finetuned-1k (35.6% on decision-v7 development) and abl-attn-only-4k (34.7%).

## D. The gate against random asking

Same number of calls as the gate, drawn at random from the questions the 4B can letter, 20,000 draws per seed (matches the exact expectation to 0.01). Weights, gates and temperatures are the archived ones. Script: check_numbers.py.

### Recipe tino-distil-a025, per seed (accuracy, %)

| Test set | Seed | Calls | Student | Gate + blend | (i) random, teacher alone (95% of draws) | (ii) random, same blend (95% of draws) | Always teacher | Always blend |
|---|---|---|---|---|---|---|---|---|
| transfer-v4 | 0 | 65.05% | 65.05 | 72.25 | 71.18 (69.37 to 72.91) | 69.91 (68.46 to 71.34) | 74.48 | 72.51 |
| transfer-v4 | 1 | 62.96% | 62.57 | 72.51 | 70.06 (68.06 to 71.99) | 69.16 (67.67 to 70.68) | 74.48 | 73.04 |
| transfer-v4 | mean | 64.01% | 63.81 | 72.38 | 70.62 | 69.53 | 74.48 | 72.77 |
| decision-v7 | 0 | 25.56% | 83.19 | 83.40 | 81.44 (80.49 to 82.36) | 83.18 (82.64 to 83.75) | 76.88 | 83.12 |
| decision-v7 | 1 | 23.82% | 82.08 | 82.01 | 80.75 (79.79 to 81.74) | 82.09 (81.46 to 82.71) | 76.94 | 82.08 |
| decision-v7 | mean | 24.69% | 82.64 | 82.71 | 81.10 | 82.63 | 76.91 | 82.60 |
| transfer-v9 | 0 | 66.53% | 55.46 | 64.48 | 63.24 (61.87 to 64.64) | 61.56 (60.52 to 62.66) | 67.17 | 64.64 |
| transfer-v9 | 1 | 66.14% | 55.14 | 65.11 | 63.11 (61.63 to 64.56) | 62.21 (61.08 to 63.29) | 67.17 | 65.82 |
| transfer-v9 | mean | 66.34% | 55.30 | 64.79 | 63.18 | 61.89 | 67.17 | 65.23 |

On decision-v7, 116 questions have too many options for the 4B; there the student answers in every column.

### Selection gain, points (10,000 bootstrap draws over group ids; asking rate recomputed in each draw; seeds held fixed)

| Recipe (seeds) | Test set | Gate minus random, same blend | Gate minus random, teacher alone | Gate minus student |
|---|---|---|---|---|
| tino-distil-a025 (2) | transfer-v4 | +2.85 (1.82 to 3.92) | +1.76 (0.01 to 3.48) | +8.57 (5.87 to 11.26) |
| tino-distil-a025 (2) | decision-v7 | +0.08 (-0.67 to 0.82) | +1.61 (0.69 to 2.55) | +0.07 (-0.96 to 1.08) |
| tino-distil-a025 (2) | transfer-v9 | +2.91 (2.18 to 3.62) | +1.62 (0.18 to 3.02) | +9.49 (7.46 to 11.54) |
| tino-distil (3) | transfer-v4 | +2.20 (1.38 to 3.04) | +1.20 (-0.43 to 2.72) | +10.25 (7.21 to 13.20) |
| tino-distil (3) | decision-v7 | -0.87 (-1.59 to -0.14) | +0.12 (-0.68 to 0.93) | -1.48 (-2.69 to -0.26) |
| tino-distil (3) | transfer-v9 | +2.23 (1.65 to 2.83) | +1.58 (0.28 to 2.82) | +11.02 (8.74 to 13.35) |
| tino-adapter-bf16 (1) | transfer-v4 | +2.24 (1.14 to 3.39) | +1.70 (-0.24 to 3.66) | +7.46 (4.25 to 10.76) |
| tino-adapter-bf16 (1) | decision-v7 | +0.51 (-0.43 to 1.46) | +2.24 (1.10 to 3.37) | +0.62 (-0.73 to 2.00) |
| tino-adapter-bf16 (1) | transfer-v9 | +2.63 (1.83 to 3.45) | +2.08 (0.50 to 3.65) | +8.86 (6.46 to 11.29) |
| tino-adapter-1.7b (3) | transfer-v4 | +2.20 (1.06 to 3.35) | +1.17 (-0.41 to 2.68) | +5.24 (2.78 to 7.69) |
| tino-adapter-1.7b (3) | decision-v7 | +0.04 (-0.76 to 0.87) | +1.72 (0.82 to 2.66) | -0.07 (-1.14 to 1.05) |
| tino-adapter-1.7b (3) | transfer-v9 | +2.20 (1.47 to 2.96) | +1.11 (-0.10 to 2.29) | +5.67 (3.96 to 7.42) |
| tino-distil-1.7b (2) | transfer-v4 | +1.78 (0.74 to 2.82) | +0.42 (-1.17 to 1.94) | +4.71 (2.32 to 7.07) |
| tino-distil-1.7b (2) | decision-v7 | -1.07 (-1.81 to -0.33) | +0.30 (-0.48 to 1.09) | -1.67 (-2.79 to -0.59) |
| tino-distil-1.7b (2) | transfer-v9 | +1.66 (1.01 to 2.33) | +0.38 (-0.89 to 1.63) | +5.50 (3.66 to 7.35) |

Groups: transfer-v4 544, decision-v7 880, transfer-v9 934. Clustering barely widens the intervals (question-level for transfer-v4, same blend: 1.89 to 3.81).

Reading:
- On transfer-v4 choosing which questions to ask is worth +2.85 of the +8.57 points. The other 5.72 come from asking a stronger model at all, at any 64%.
- On decision-v7 the gate has no selection gain for this recipe (+0.08) and a loss for both 50%-teacher recipes.
- The blend costs accuracy on new sources: with the same gate, letting the teacher replace the student gives 73.82% on transfer-v4, against 72.38%. The teacher alone gives 74.48%, above every cascade. So the gate can save calls but does not beat the 4B.
- Resampling the 11 sources of transfer-v4 instead of groups gives 0.71 to 5.28 (same blend) and -1.21 to 4.51 (teacher alone), so the second comparison is not safe across sources.
- Asking at random inside each source at the gate's rate for that source gives 70.09% (same blend).
- 668 of the 764 transfer-v4 test questions come from the eight sources also used to choose the gate. This remains an after-the-fact analysis.

Not checked: weights of the six cloud models and of the Mac-only runs, temperature refits, any new run.

Files: check_numbers.py, check_runs.py, logs and full JSON in check-logs/.

## Hard questions, from saved answers (December 28)

A hard question is one the small model gets wrong and Qwen3-4B gets right. Averages of the three Mac seeds of each recipe, in percent. "Ask 30%" lets the 4B's answer replace the small model's on 30% of questions.

| | transfer-v4, labels | transfer-v4, half teacher | transfer-v9, labels | transfer-v9, half teacher |
|---|---|---|---|---|
| Small model alone | 63.7 | 62.4 | 55.7 | 54.9 |
| 4B alone | 74.5 | 74.5 | 67.2 | 67.2 |
| Hard: small wrong, 4B right | 19.8 | 21.1 | 21.1 | 22.0 |
| Both wrong | 16.6 | 16.5 | 23.2 | 23.1 |
| Small right, 4B wrong | 8.9 | 9.0 | 9.7 | 9.8 |
| Ask 30%, at random | 66.9 | 66.0 | 59.1 | 58.6 |
| Ask 30%, at random within the same sources | 67.8 | 65.8 | 61.0 | 59.8 |
| Ask 30%, least confident | 69.7 | 67.8 | 62.6 | 60.5 |
| All three seeds give the same answer | 69.4 | 76.7 | 64.5 | 71.7 |
| Right when all three agree | 72.5 | 68.1 | 66.7 | 62.7 |
| Right when they don't | 43.7 | 43.6 | 35.6 | 35.1 |

Reading: part of the gain from asking when unsure is only knowing which source is harder, so random asking within each source is the fair rival. No intervals were computed. This is an after-the-fact analysis on sources already used in development.
