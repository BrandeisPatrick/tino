# What the finished runs say beyond the planned tests

December 23, 2026. No training was run. [`scripts/insights.py`](../../scripts/insights.py) re-reads the per-question predictions already in `runs/` and the teacher labels ([numbers](insights.json)). [`scripts/torch_probes.py`](../../scripts/torch_probes.py) runs two new inference probes on the released models.

**How far to trust this.** These analyses were chosen after the runs finished, so they are exploratory. Intervals are bootstrap 95%, seeds are averaged, and p values are not corrected for multiple tests. Settings that had to be chosen (blend weight, confidence gate) were chosen on development splits; which recipes to report was not. Anything meant as a claim needs a fresh test set or fresh seeds.

## Findings

### 1. Asking the 4B model only when the small one is unsure beats every trained model on new sources

The small model answers. If its calibrated confidence is under a gate, its log-probabilities are averaged with those of the zero-shot Qwen3-4B teacher.

| Small model | Seeds | Trained sources | New sources (v4) | Hardest (v9) | 4B asked: trained / new |
|---|---|---|---|---|---|
| Teacher weight 0.25, 0.6B | 2 | 0.826 → 0.827 | 0.638 → **0.724** | 0.553 → 0.648 | 25% / 64% |
| Adapter bf16, 0.6B | 1 | 0.816 → 0.822 | 0.661 → 0.736 | 0.574 → 0.663 | 29% / 69% |
| Teacher weight 0.5, 0.6B (`tino-distil`) | 3 | 0.810 → 0.795 | 0.624 → 0.726 | 0.549 → 0.659 | 36% / 75% |
| Adapter, 1.7B | 3 | 0.841 → 0.841 | 0.671 → **0.723** | 0.594 → 0.650 | 23% / 54% |
| Teacher weight 0.5, 1.7B | 2 | 0.833 → 0.817 | 0.670 → 0.717 | 0.594 → 0.649 | 30% / 58% |
| 4B alone, zero-shot | – | 0.775 on the 1,324 questions it can letter | 0.745 | 0.672 | 100% |

- The gain on new sources is 4.7 to 10.3 points; every interval excludes zero.
- Three of the five recipes keep their in-domain accuracy. The two half-teacher ones lose about 1.5 points.
- On new sources alone, the 4B by itself is still slightly better. The blend is for not knowing in advance which kind of question arrives.

### 2. Size matters much more on the never-seen suites than on transfer-v4

1.7B adapter (three seeds) against the 0.6B adapter:

| Suite | 0.6B, 3 seeds | 1.7B | Difference | Against the one 0.6B seed at the same precision |
|---|---|---|---|---|
| SemIf (252) | 0.601 | 0.726 | +12.6 (+7.9 to +16.9) | +14.3 |
| Public trio (348) | 0.523 | 0.643 | +12.0 (+7.7 to +16.2) | +12.8 |
| Binding (560) | 0.642 | 0.738 | +9.6 (+6.9 to +12.4) | +9.9 |
| transfer-r3 (1,260) | 0.658 | 0.694 | +3.6 (+1.7 to +5.4) | +4.6 |
| Scienthoon (873) | 0.524 | 0.554 | +3.1 (+0.9 to +5.2) | +1.7, not shown |
| transfer-v4 (764) | 0.637 | 0.671 | +3.4 (+1.1 to +5.6) | +1.0, not shown |

- The bf16 control scored 0.661 on transfer-v4, above all three fp32 seeds. Against it the size gain on transfer-v4 is not shown. It is one seed; on the new suites the control sits with the fp32 seeds, so precision is an unlikely explanation there.
- Averaged over the five suites, size is worth 8.1 points. The largest recipe effect tested there, adapter over full fine-tune, is worth 3.0.

### 3. More of the same data stops helping new sources almost at once

Full fine-tune, development splits, runs that trained:

| Training questions | Trained sources | New sources |
|---|---|---|
| 1,000 (1 run) | 0.673 | 0.572 |
| 4,000 (2 runs) | 0.759 | 0.578 |
| 15,576 (3 runs) | 0.792 | 0.592 |

- 15 times the data bought 11.9 points in domain and 2.0 on new sources.
- This corrects RESEARCH.md and LESSONS.md, which say 1,000 questions is below the data floor. The second seed of the full fine-tune (November 1) did train. The first seed and the one LoRA run did not.

### 4. Bigger models are surer when the deciding fact is missing; distillation reduces that

transfer-v9 has 110 pairs in which one copy has the deciding sentence removed. Share of those unanswerable questions answered with over 80% confidence, after temperature scaling:

| | Gold labels | Half teacher |
|---|---|---|
| 0.6B | 35% | 20% |
| 1.7B | 50% | 18% |

- Confidence falls by 9.8 points for the 0.6B adapter when the fact is removed and by 17.3 for its distilled twin (difference +7.5, +5.1 to +9.9). At 1.7B the difference is +4.9 (+2.1 to +7.7).
- As a detector (AUROC, answerable against not), distillation helps at 0.6B (0.68 to 0.76) but not at 1.7B (0.73 and 0.74), so at 1.7B the change is mostly in level. No recipe we trained averages above 0.76; the 4B teacher reaches 0.81.
- These 110 questions still count in transfer-v9 accuracy, scored against the label the full text would have had.

### 5. Date rules fail for two different reasons

New inference on the released 0.6B models, with the day count worked out in code and added as one sentence. Development and test pooled:

| Rule | In training? | `tino-adapter` | `tino-distil` |
|---|---|---|---|
| Return window (64) | yes | 0.750 → 0.969 (+12 to +33) | 0.766 → 0.844 (−6 to +22) |
| Report deadline (80) | no | 0.263 → 0.275 (0 to +4) | 0.288 → 0.375 (+2 to +16) |

- For a rule it was trained on, arithmetic was most of what `tino-adapter` lacked. For `tino-distil` the gain is not shown on 64 questions. Doing the date arithmetic in code before asking costs nothing.
- For a rule it was not trained on, the day count barely helps. Both models answer "late but accepted" to nearly everything (150 of 160), even when told the report came eight days early. The deadline question is a three-level score, so a pull toward the middle level may be part of this.
- The training set has only eight kinds of everyday policy, 112 questions each. (Corrected December 26: it also has 1,680 artificial logic policies in 60 shapes, which this list first left out. They did not teach the logic to a 0.6B model: on unseen shapes the label recipe scores 0.47 on the Mac and 0.49 on the cloud, where guessing gives 0.50, and 1.7B scores 0.59. On the training suite's own development questions of this type the three score 0.60, 0.65 and 0.75.) The other held-out rule, authorization, scores 0.55 to 0.74 across recipes where guessing scores 0.50 and the 4B teacher scores 1.00.

### 6. Smaller results

- **Choosing the best development run does not find the best model for new sources.** Over 29 0.6B runs, the selection metric (decision-v7 development) correlates 0.90 with trained-source test accuracy and 0.02 with new-source test accuracy. transfer-v4 development reaches 0.46.
- **One 1.7B model beats three 0.6B models averaged,** at about the same total parameters: +1.6, +2.4 and +3.2 points on the three test sets; the middle one is not shown (interval −0.1 to +5.0).
- **Averaging three seeds is worth 1.0 to 1.5 points at 1.7B** (0.852 / 0.686 / 0.604), for three times the compute.
- **Score questions are nearly right, not random.** Exact-level accuracy is 0.49 to 0.59, but 90 to 97% of answers are within one level. Reading the median level instead of the most likely one adds 7.6 points for the teacher-only student and nothing clear for the others.
- **Averaging over option orders does not help.** Asking each transfer-v4 choice question in four orders and averaging changes accuracy by −0.5 to +1.1 points, not shown for either released model on either split (444 questions each). It is still an instability: 20 to 30% of answers change in at least one order.

## H1–H6

Against the wording fixed in [PHASE2.md](../PHASE2.md) before the runs.

| | Predicted | Found | Verdict |
|---|---|---|---|
| H1 | No full-data collapse; at most 1 in 6 at 4,000; attention-only does not win | 0 of 32 decision runs on the Mac; 1 of 6 added LoRA seeds; attention-only never got three seeds. On the cloud, seed 2 of the label recipe collapsed at full data, and short repeats show that start is fragile in both precisions | Holds for the Mac's runs, but the risk is not zero; last part untested |
| H2 | Adapter and full fine-tune tie; 1.7B gains 5+ on transfer-v4 | Adapter +2.3 on transfer-v9; 1.7B +3.4 on transfer-v4 | Refuted, though 1.7B gains 3 to 13 on the new suites |
| H3 | Thinking within ±4, loses on QNLI; post-trained start no different | +3.8 (+1.0 to +6.5), QNLI unchanged; post-trained start −2.3 on transfer-v9 | Mostly refuted |
| H4 | Distilled temperatures 0.8 to 1.1 for every teacher; unsoftened at least 1.5 | 0.61 to 0.95; unsoftened 1.37 and 1.47 | Direction holds, both bands missed |
| H5 | Bigger teacher, better teacher-only student; half-teacher matches gold labels for every teacher | 8B teacher-only 0.626 against 0.640 from the 4B; the 1.7B one was never run; half-teacher matches gold for all three | First part refuted, second holds |
| H6 | Recipe order on the public trio matches transfer-v4; distilled models better calibrated on every new suite; no recipe above 60% on SemIf perturbations | Rank correlation 0.23 over 11 recipes; half-teacher better on 5 of 5 suites at 0.6B and 4 of 5 at 1.7B, teacher-only on 4 of 5; 1.7B models reach 56 to 72% | First and third refuted, second mostly holds |

## What this cloud container can do

Four Xeon cores, 16 GB, no GPU. MLX is very slow here, so `scripts/torch_probes.py` ports inference to PyTorch.

| | Mac (M4) | This container |
|---|---|---|
| Fidelity, `tino-distil`, 110 questions, fp32 | reference | largest logit difference 0.0001, no answer changed |
| 0.6B inference, transfer-v4, per question | 0.05 s | 0.09 s in bf16 (one answer in 110 changed) |
| 0.6B adapter training, bf16, per step | 3.2 s | 4.3 s (10-step benchmark) |
| Full-data 0.6B run | 2.6 h measured | 4.5 h measured (the 10-step benchmark had suggested 3.4) |

The PyTorch trainer now exists ([`scripts/train_torch.py`](../../scripts/train_torch.py)), and its [first full run](../../runs/20261223-145614-tino-adapter-cloud) finished on December 23. Against the Mac's four runs of the same recipe:

| Test accuracy | Cloud | Mac, four runs |
|---|---|---|
| decision-v7 | 0.810 | 0.804 to 0.818 |
| transfer-v4 | 0.623 | 0.613 to 0.661 |
| transfer-v9 | 0.542 | 0.548 to 0.574 |

Six runs of the two main recipes have now finished here (December 25), three with a partner on the Mac that has the same starting weights and question order. [`scripts/cloud_compare.py`](../../scripts/cloud_compare.py) compares them ([numbers](../cloud_compare.json)).

**The main result repeats on the cloud.** Training on the 4B teacher's probabilities fixes overconfidence and leaves accuracy where it was:

| transfer-v4, three cloud runs each | Label recipe | Teacher recipe |
|---|---|---|
| Accuracy | 0.592 to 0.623 | 0.609 to 0.624 |
| Raw calibration error | 0.124 to 0.183 | 0.042 to 0.063 |
| Calibration error after the fitted temperature | 0.053 to 0.077 | 0.042 to 0.089 |
| Fitted temperature | 1.67 to 2.05 | 0.76 to 0.90 |

**Cloud against Mac.** The three matched pairs differ by +0.2 points on decision-v7, -0.7 (-2.3 to +0.9) on transfer-v4 and -0.3 (-1.5 to +0.8) on transfer-v9, with mixed signs, so they show no gap. Over all runs the label recipe is still 3.1 and 2.4 points lower on the two new-source sets, against 0.7 and 0.4 for the teacher recipe (both recipes together: p = 0.07 and 0.05 when whole runs are shuffled). Only one label pair has scores, because the other one's cloud run collapsed, so a gap for that recipe is not excluded. New comparisons should train both sides on the same machine.

**A caution for every result here that rests on one or two runs.** The Mac trained seed 0 of the label recipe twice, from the same starting weights and in the same question order, once in fp32 and once in bf16. The two differ by 4.8 points on transfer-v4 and 2.6 on transfer-v9 (0.6 in domain). Intervals and p-values computed over questions do not include this variation between runs, so a new-source difference of a few points between single runs says little about the recipes.

## Suggested next experiments

Since December 26 the suggested first step is number 4: it is the cheapest and tests the largest gain.

Times are Mac hours from measured runs, for three seeds unless stated.

1. **Many kinds of policy instead of eight** (about 8 h plus a generator). Test on held-out kinds. Finding 5 suggests the model learned its eight rules rather than how to follow a rule. The 60 logic shapes speak against variety being enough at 0.6B, so score the released model on the new test first.
2. **Same number of questions from many more sources** (about 8 h plus data work). Finding 3 says volume from the same sources is spent.
3. **Train on "the fact is missing"** (about 8 h). Remove the deciding sentence from training records and use an even target. The 110 pairs from finding 4 are the test.
4. **Build the 4B fallback into `tino/api.py`** (no training). Confirm finding 1 on the never-seen suites, which needs 4B labels for them (about 20 minutes).
5. **Two more bf16 seeds at 0.6B** (5.3 h). Settles whether the size gain on transfer-v4 is real. The cloud rerun's label-trained seeds are bf16 but average 3.1 points lower there than the Mac's runs, so they do not settle it; the 1.7B side would have to come from the same machine.
