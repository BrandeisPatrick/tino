# Coded evidence, first pass

This is one coder's first pass over the 119 rows of `evidence.json`, with no second coder and so no agreement figure. Doubts were checked in the paper texts we have. Records are in `coded.json`.

## Counts

| Field | Of 119 | Of the 104 with own training runs |
|---|---:|---:|
| Own experiments | 117 | 104 |
| Own training runs | 104 | 104 |
| Runs per setting: three or more | 41 | 41 |
| Runs per setting: one | 19 | 19 |
| Runs per setting: not stated, or no training | 59 | 44 |
| Test or confidence interval on the main comparison: yes | 40 | 34 |
| Test or confidence interval on the main comparison: no | 73 | 67 |
| Test or confidence interval on the main comparison: not stated | 6 | 3 |
| Trains a model under 2B | 80 | 80 |
| Calibration reported | 49 | 43 |
| Calibration measured under shift | 23 | 21 |
| One-domain transfer, broad reading | 12 | 12 |
| Grade A | 31 | 31 |
| Grade B | 74 | 67 |
| Grade C | 12 | 6 |
| Grade N | 2 | 0 |
| At least one of the eight factors varied | 78 | 71 |
| Three or more runs, under 2B, and calibration under shift | 8 | 8 |

| Factor | Papers that vary it | Grade A for it | Grade B for it | Indirect only |
|---|---:|---:|---:|---:|
| Start (base or instruction-tuned) | 4 | 0 | 4 | 2 |
| Adapter (LoRA or full tuning) | 5 | 1 | 4 | 4 |
| Target (labels or soft and teacher targets) | 22 | 8 | 14 | 1 |
| Size | 21 | 0 | 21 | 6 |
| Data variety | 16 | 3 | 13 | 1 |
| Scaling (calibration after training) | 21 | 7 | 14 | 0 |
| Routing (asking a bigger model, or abstaining) | 13 | 0 | 13 | 1 |
| Model type (encoder or decoder, head or words) | 8 | 2 | 6 | 5 |

## What stands out

- **The planned transfer experiment has almost no direct precedent here.** On the broad reading, 12 papers train on one domain or data set and test on another. Only three (k6, k62, k66) compare with a model trained on the target domain or a mixture. Only k6 does so with decision models: two finance domains, decoders only.
- **No coded paper compares encoder with head, decoder with head and decoder in words across training domains.** The nearest, k41, has one training corpus.
- **Repeated runs are in the minority:** 41 of 104 papers that train. Start, size and routing have no grade A evidence.

## How the codes were set

- **Grade** is for the paper's main comparison. Each factor also has its own grade, used in the tables below, because many papers repeat the main result but run ablations once. In k6, size is B (one run each) and data variety is A (three seeds at 2B).
- **Uncertainty** for grade A can be a standard deviation; the significance field needs a test or interval.
- **Runs** is null when the paper does not say, even if it looks like one run. Cross-validation folds count as runs (k33, k78). Uneven arms take the smallest (k0).
- **Papers without training** can reach B at most. k16 is C because its tables contradict each other.
- **Indirect** comparisons, where data, size or source also differ, sit in a separate `indirect` field, not under factors.
- **Target** includes label smoothing, human vote shares and written reasons from a teacher. **Model type** includes letter read-outs and the attention direction inside one backbone.
- **Calibration under shift** is "no" when overlap with training is not stated (k5, k7, k42, k45). It is "yes" for k38 and k96, which fit the calibration step in one domain and check it in another.
- **Under 2B** includes image networks but not "2B" models or tiny routers.

## The eight factors

### Start (base or instruction-tuned)

| k | Paper | Runs, main result | Under 2B | Grade | Direction |
|---:|---|---:|---|---|---|
| 14 | Inner Jev | 3 | no | B | After the same training a 31B base model scored 70.3 against 84.4 for the instruct model (one seed). |
| 18 | Small Heads, Strong Decisions | 1 | yes | B | Base and post-trained Qwen3 stayed within 0.25 points in-domain at every size from 0.6B to 14B, and within one point held-out except at 8B (-1.33). |
| 49 | Language Model Fine-Tuning on Scaled… | not stated | no | B | The chat model did worse than the base model after the same tuning (cell values not in our text). |
| 52 | Order Independence With Finetuning | not stated | no | B | Gains were similar from Llama-2-7B and from its chat version (values only in figures). |

### Adapter (LoRA or full tuning)

| k | Paper | Runs, main result | Under 2B | Grade | Direction |
|---:|---|---:|---|---|---|
| 41 | Task Format as a Factor in Adaptation | 15 | yes | A | At preset rates LoRA trailed full tuning by 2.1 points (encoder) and 2.8 (decoder with head); after a learning-rate search on the encoder they were equivalent (84.45 against 84.07). |
| 5 | General Decision Models | not stated | no | B | LoRA and full-rank training landed within one point of each other at 4B and at 27B. |
| 50 | LoRA Without Regret | not stated | yes | B | LoRA matched full tuning until the data exceeded its capacity; its best learning rate was about 10 times higher. |
| 51 | LoRA vs Full Fine-tuning | 5 | yes | B | Equal task accuracy for LoRA and full tuning on RoBERTa; LoRA usually forgot less, but more at high learning rates (no single figure). |
| 61 | LoRA Learns Less and Forgets Less | not stated | no | B | Code instruction tuning: LoRA 0.358, 0.417 and 0.498 at rank 16, 64 and 256 against 0.497 for full; in further pretraining 0.224 against 0.263. |

### Target (labels or soft and teacher targets)

| k | Paper | Runs, main result | Under 2B | Grade | Direction |
|---:|---|---:|---|---|---|
| 0 | Below the Noise Floor | 4 | yes | A | Full-strength teacher KL cut accuracy from 82.6 +/- 4.8 to 61.1 +/- 22.1 (2 of 5 seeds collapsed); phased in later it gave 82.5 +/- 2.8, no gain. |
| 15 | Self Decision Distillation | 5 | yes | A | Labels plus self-written reasons gave 75.18 against 73.89% for labels alone (unseen sets 71.45 against 70.33); soft labels from a teacher that saw hints had no clear advantage. |
| 26 | A simple log-based loss function for… | 5 | yes | A | Order-aware soft labels cut SST-5 mean error from 0.754 to 0.738 but did nothing on Yelp (0.529 each). |
| 55 | The Role of Teacher Calibration in… | 3 | yes | A | Calibrating the teacher first changed plain distillation by -0.16 to +2.17 points over 11 pairs. |
| 74 | Rethinking Calibration of Deep Neural… | 5 | yes | A | After scaling, label smoothing calibrated worse than hard labels: ECE 2.54 against 0.95 (CIFAR-10) and 5.22 against 3.11 (20 Newsgroups). |
| 79 | Metric-Dependent Annotation Saturation… | 5 | yes | A | Human vote shares gave KL 0.136 against 0.212 for hard labels plus scaling; ECE favoured hard labels (0.036 against 0.098); accuracy was level (p = 0.13). |
| 90 | Soft-Label Training Preserves Epistemic… | 10 | yes | A | ChaosNLI accuracy 55.30 with vote shares against 51.75 with majority labels (p = 0.0009), no accuracy gain on two other sets; KL lower on all three. |
| 98 | Distilling Step-by-Step! Outperforming… | 4 | yes | A | Adding teacher-written reasons gained 8% on ANLI over labels alone and 13% over plain teacher labels (averages; exact scores only in curves). |
| 4 | GLiDE: A Fast, Calibrated Decision Model… | 1 | yes | B | Soft targets moved the score from 61.78 to 62.59, within seed noise; a last distillation step added 2.4 points at 0.8B and 1.1 at 2B. |
| 8 | Large Decision Models | 3 | yes | B | On one 27B pool, reasoning vote shares scored 77.7 / 76.5 / 75.0 on three test sets against 78.0 / 77.2 / 72.4 for hard intended labels (two seeds). |
| 9 | One Model, Two Speeds | not stated | yes | B | Soft and hard self-made targets gave 0.62 and 0.60 accuracy at 0.6B; raw ECE was 0.07 against 0.23. No scaled comparison. |
| 14 | Inner Jev | 3 | no | B | Hard labels in place of soft targets changed the score by -0.2 +/- 2.1 (one seed). |
| 49 | Language Model Fine-Tuning on Scaled… | not stated | no | B | One-hot targets did worst and real vote shares best (cell values not in our text). |
| 76 | Calibration of Pre-trained Transformers | 5 | yes | B | Label smoothing was worse in domain and helped under strong shift (HellaSWAG 11.93 to 2.14), mostly on that one set. |
| 80 | Probabilistic Calibration Is a Trainable… | 1 | yes | B | With equal steps soft and hard targets were equal on sampling; averaged over 12 models GSM8K fell from 0.494 to 0.321 (soft) and 0.414 (hard). |
| 81 | Strong Teacher Not Needed? On… | 1 | yes | B | Adding teacher probabilities in pretraining gave +4.3% (relative) downstream and up to +8.9% on out-of-distribution text (1.7B). |
| 88 | Qwen3Guard Technical Report | not stated | yes | B | Relabelling with a 32B teacher added 0.47 to 1.10 points at 4B. |
| 101 | A statistical perspective on distillation | not stated | yes | B | A small student got worse once the teacher passed depth 14, where the teacher's log-loss rose although its accuracy improved. |
| 102 | Does Knowledge Distillation Really Work? | 3 | yes | B | With an ensemble teacher, adding gold labels to the loss helped slightly at weight 0.1 and mostly hurt at other weights (figure only). |
| 108 | Distilling the Knowledge in a Neural Network | 1 | yes | B | With 3% of the speech data, hard labels gave 44.5 and soft targets 57.0, but the teacher had seen all the data; MNIST errors fell from 146 to 74. |
| 111 | Rethinking Kullback-Leibler Divergence in… | not stated | yes | B | TinyLLaMA on Dolly (ROUGE-L): labels only 22.05, forward KL 22.24, reverse KL 23.95, adaptive mix 24.40. |
| 118 | DistiLLM: Towards Streamlined… | 1 | yes | B | GPT-2 on Dolly (ROUGE-L): labels 23.33, teacher KL 23.52, skewed KL method 26.11 at 0.1B; 25.19, 26.51 and 28.68 at 0.8B. |

### Size

| k | Paper | Runs, main result | Under 2B | Grade | Direction |
|---:|---|---:|---|---|---|
| 1 | Chinese Decision | 1 | yes | B | 83.11, 84.11 and 85.97 at 0.8B, 2B and 4B (objective and batch also change from 0.8B to 2B). |
| 6 | Honest Small Models for Finance | 1 | yes | B | Foreign-panel accuracy 0.581, 0.649, 0.707 and 0.791 at 0.8B, 2B, 4B and 27B (the 27B is another Qwen generation). |
| 8 | Large Decision Models | 3 | yes | B | The gain from tuning shrank from 15.8 points at 0.8B to 2.3 at 27B (one seed). |
| 9 | One Model, Two Speeds | not stated | yes | B | One-pass accuracy 0.62, 0.60 and 0.72 at 0.6B, 1.7B and 4B; the gap to thinking (0.78, 0.91, 0.96) did not close. |
| 11 | Our Own Jev | 1 | yes | B | Hard-tier accuracy 54.1, 61.3 and 79.3 at 1B, 2B and 35B; a 27B judge did not beat a 4B one (p = 0.45 to 0.74). |
| 13 | Punching Above Their Weight | not stated | yes | B | HellaSwag with a head: 80.95, 90.81, 94.24 and 95.62 at 0.6B, 1.7B, 4B and 8B. |
| 15 | Self Decision Distillation | 5 | yes | B | The gain from reasons held at 1.7B, 4B and 8B (values only in a figure). |
| 18 | Small Heads, Strong Decisions | 1 | yes | B | 0.6B to 4B: 82.0 to 85.9 in-domain and 78.0 to 88.9 on held-out sources. |
| 19 | StartLux-Decision | 3 | yes | B | Index score 53.8, 59.1, 67.9, 70.0 and 72.8 from 0.8B to 27B (the 27B saw less first-stage data). |
| 27 | Super-NaturalInstructions | not stated | yes | B | A T5-large trained on 757 tasks (48.0 ROUGE-L) equals a 3B trained on 128 (48.4). |
| 29 | BTZSC: A Benchmark for Zero-Shot Text… | 3 | yes | B | NLI-trained encoders gained about 3.5 F1 points from base to large. |
| 45 | Valen-Decision-1.5 Technical Report | not stated | yes | B | Ten-track mean 75.46, 80.93, 84.59, 85.74 and 87.63 from 0.8B to 27B (last step changes generation); Brier fell, ECE did not (0.035 to 0.036). |
| 65 | When Scaling Meets LLM Finetuning | 3 | yes | B | Loss fell faster with model size (exponents 0.52, 0.40, 0.36 for three tuning methods) than with pretraining data (0.21, 0.21, 0.18). |
| 67 | The Flan Collection | not stated | yes | B | Only the 80M model peaked early as tasks were added; 250M and 780M kept improving to all tasks. |
| 70 | Scaling Instruction-Finetuned Language… | not stated | yes | B | Gain from instruction tuning +6.1 at 80M, +11.6, +18.8, +23.2 and +26.6 at 11B. |
| 71 | Finetuned Language Models Are Zero-Shot… | not stated | yes | B | Instruction tuning hurt held-out tasks at 8B and below and helped only in larger models (up to 137B). |
| 72 | MetaICL: Learning to Learn In Context | not stated | yes | B | Channel version on unseen tasks: 46.2 at 124M, 44.3 at 355M, 49.1 at 770M. |
| 73 | Multitask Prompted Training Enables… | not stated | no | B | Gains clear on 5 of 11 held-out sets at 3B; the 11B beat its untrained base on all. |
| 88 | Qwen3Guard Technical Report | not stated | yes | B | F1 88.1 at 0.6B against 90.0 at 8B on English prompts, 74.8 against 85.0 on a multilingual set. |
| 89 | Skywork-Reward-V2 | not stated | yes | B | 70.9, 75.2, 77.8 and 79.3 at 0.6B, 1.7B, 4B and 8B; a Llama 8B reached 85.7 on the same data. |
| 116 | Sharpness-Aware Minimization Improves… | 1 | yes | B | The gain from sharpness-aware training did not follow size: +0.7 at 77M, +3.2 at 250M, +0.3 at 800M, +1.9 at 3B. |

### Data variety

| k | Paper | Runs, main result | Under 2B | Grade | Direction |
|---:|---|---:|---|---|---|
| 3 | Evidence Absence Is Not Evidence… | 5 | yes | A | With counts matched, one placeholder kind of evidence cut hard-case F1 from 0.793 (untrained) to 0.054; a balanced mix gave 0.817, a hard mix 0.834. |
| 6 | Honest Small Models for Finance | 1 | yes | A | At 2B, public accuracy was 0.812 after general training, 0.627 policy-only, 0.461 outcome-only and 0.813 mixed (three seeds). |
| 8 | Large Decision Models | 3 | yes | A | A varied pool plus teacher shares beat a step-matched baseline by 1.8 [0.6, 3.1] and 1.5 [0.9, 2.2] points; either part alone gets most of it. |
| 19 | StartLux-Decision | 3 | yes | B | Extra task families added 8.6 points on the 18 tasks they cover and 0.3 on others (4B). |
| 24 | typed-decisions | 1 | yes | B | Adding 13 more data sets left new-question accuracy unchanged (0.669 and 0.670 against 0.667); training on the target question families lifted it from 0.668 to 0.829. |
| 27 | Super-NaturalInstructions | not stated | yes | B | ROUGE-L on unseen tasks rose with the logarithm of the number of tasks: 48.4 at 128, 54.3 at 757. |
| 58 | From Symbolic Tasks to Code Generation | not stated | yes | B | With 1M examples fixed, unseen rules were never solved under 300 training rules and always from 1,000. |
| 63 | SMART: Submodular Data Mixture Strategy… | not stated | no | B | At 25,000 examples a chosen mix scored 39.8 against 36.27 and 38.05 for plain mixes; scores peaked near 16 of 1,840 tasks. |
| 66 | Building Efficient Universal Classifiers… | not stated | yes | B | On held-out tasks 64.1 with NLI data only, 73.4 with other tasks added, 85.2 when the task itself was trained. |
| 67 | The Flan Collection | not stated | yes | B | Leaving out single parts of the mixture cut MMLU from 50.3 to 45.4 and 41.7; held-out scores rose with the logarithm of the number of tasks. |
| 70 | Scaling Instruction-Finetuned Language… | not stated | yes | B | 282 tasks gave 14.1 of the 15.5 points gained with 1,836 tasks (8B). |
| 71 | Finetuned Language Models Are Zero-Shot… | not stated | yes | B | Held-out scores rose from 49.9 to 63.5 as training went from 11 to 39 data sets (endpoints from a secondary source). |
| 72 | MetaICL: Learning to Learn In Context | not stated | yes | B | 13 varied tasks beat 13 similar ones on unseen tasks, 45.6 against 38.8. |
| 73 | Multitask Prompted Training Enables… | not stated | no | B | Going from 39 to 49 data sets is said to raise all held-out medians, but the appendix shows three falling (CB 78.57 to 71.43). |
| 100 | tasksource | 1 | yes | B | First training on 480 tasks raised the mean over 36 tasks from 79.04 to 80.73, but about 30 of the 36 are in the training list. |
| 114 | DoReMi: Optimizing Data Mixtures Speeds… | not stated | yes | B | Reweighting 22 pretraining domains raised one-shot accuracy from 20.03 to 26.56 (8B); about 2 points when proxy and main model had the same size. |

### Scaling (calibration after training)

| k | Paper | Runs, main result | Under 2B | Grade | Direction |
|---:|---|---:|---|---|---|
| 12 | PACT: Pairwise-Anchored Calibrated Tuning… | 3 | no | A | A fitted temperature lowered ECE on unseen source families in all nine runs, on average 9.5 to 5.4% (published recipe) and 10.8 to 7.9% (PACT). |
| 22 | When Can You Trust a Jev Probability?… | 5 | yes | A | A temperature fixed calibration on MNLI, but on ChaosNLI ECE stayed over ten times larger; on a second set it overcorrected. |
| 53 | Rethinking Early Stopping | 10 | yes | A | Choosing the checkpoint by log-loss after a temperature gave 0.983 against 1.015 for plain log-loss (CIFAR-100, ResNet-18). |
| 74 | Rethinking Calibration of Deep Neural… | 5 | yes | A | A temperature cut ECE of plain cross-entropy from 6.43 to 0.95 (CIFAR-10) and from 20.82 to 3.11 (20 Newsgroups). |
| 79 | Metric-Dependent Annotation Saturation… | 5 | yes | A | Scaling a hard-label model left KL to human votes at 0.212, short of 0.136 from training on vote shares. |
| 82 | Temperature Scaling Is Not Enough | 3 | yes | A | A temperature fitted on majority labels left a Brier gap of 0.045 to 0.134 to one fitted on human votes in language, 0.002 to 0.003 in vision. |
| 83 | Unimodal, Calibrated, and Order-Aware | 5 | yes | A | Refitting only the width after training gave ECE 0.073 (0.18 to 0.38 without it on four sets); a plain temperature was better on one of six sets. |
| 1 | Chinese Decision | 1 | yes | B | One temperature lowered the pooled error but worsened some domains (0.8B medical 0.17 to 1.13%). |
| 8 | Large Decision Models | 3 | yes | B | One temperature removed most of the calibration gap (raw transfer ECE at 9B 23.8 after long hard-label training, 8 to 12 for the recipes); Brier stayed lower for the recipes. |
| 11 | Our Own Jev | 1 | yes | B | A fitted temperature made the 2B and the 35B worse on held-out halves. |
| 14 | Inner Jev | 3 | no | B | A temperature raised the untrained 31B score from 72.9 to 79.6; after training the gains were smaller, and temperatures below 1 did not transfer. |
| 35 | JEV-as-a-Judge | no training | no | B | A pilot temperature improved log-loss on one task (0.496 to 0.304) and worsened it on two (0.449 to 0.475; 0.192 to 0.216). |
| 38 | Narrow Decision Models | 3 | yes | B | One temperature per type cut choice ECE from 0.188 to 0.033 but raised yes/no from 0.012 to 0.030; fitted on synthetic data it raised log-loss on public data from 0.123 to 0.232. |
| 42 | Towards Foundation Decision Models | not stated | no | B | A temperature tuned on half of the test index cut ECE from 3.61 to 1.35% (27B) and from 4.54 to 1.17% (9B). |
| 44 | Typed Decision Models under Prevalence… | 1 | yes | B | Scaling with labels plus a prior correction was best in 13 of 14 cases on two badly calibrated sets (Nimble-9B 0.271 to 0.035). |
| 76 | Calibration of Pre-trained Transformers | 5 | yes | B | In domain a temperature cut RoBERTa ECE from 1.93 / 2.33 / 1.76 to 0.84 / 0.88 / 0.76; out of domain unscaled ECE was mostly 8 to 12. |
| 95 | Bayesian Low-rank Adaptation for Large… | not stated | yes | B | A Laplace fit had lower ECE than a temperature on 5 of 6 tasks (7.8 against 12.8 on one, 7.5 against 4.6 on the exception); under large shift they tie. |
| 96 | Conformal Prediction with Large Language… | no training | no | B | Answer sets calibrated on one subject covered about 83% on a dissimilar one, against a 90% target. |
| 105 | Can You Trust Your Model's Uncertainty?… | not stated | yes | B | On shifted images a temperature was better than no scaling but fell behind ensembles as shift grew; on ad clicks its Brier score was worse than no scaling. |
| 107 | On Calibration of Modern Neural Networks | not stated | yes | B | One temperature cut ECE from 16.53 to 1.26 (CIFAR-100) and from 8.02 to 4.11 (20 News), with no gain on Reuters (0.85 to 0.91). |
| 117 | Calibrating Deep Neural Networks using… | not stated | yes | B | ECE raw to scaled: cross-entropy 17.52 to 3.42 and focal 5.13 to 1.97 (CIFAR-100); 7.37 to 2.62 and 16.05 to 1.78 (SST). |

### Routing (asking a bigger model, or abstaining)

| k | Paper | Runs, main result | Under 2B | Grade | Direction |
|---:|---|---:|---|---|---|
| 7 | JevCascade | no training | no | B | A 0.8B-to-4B cascade reached 0.760 at 2.40 cost units, against 0.652 for averaging option orders at 2.00 units. |
| 9 | One Model, Two Speeds | not stated | yes | B | Sending half of the questions to thinking recovered 94% of the gain at 4B, about 79% at 1.7B and 56% at 0.6B. |
| 21 | Insufficient Evidence | no training | no | B | An added cannot-decide option cut confidently wrong answers from 33-39% to 2-4% when evidence was insufficient; accuracy with evidence stayed within a point. |
| 23 | Who Pays for Efficient Inference?… | no training | no | B | Sending half of the questions up beat random sending by 4.67 [3.53, 5.82] and 3.52 [1.94, 5.16] points on two tests but not on the knowledge test (-0.15 [-1.07, 0.76]). |
| 31 | Can We Trust Small Language Models as… | no training | no | B | Uncertainty-based escalation beat 500 random policies in 37 of 40 legal settings but in 0 of 28 essay settings. |
| 35 | JEV-as-a-Judge | no training | no | B | A cascade scored 93.4 against 92.5 for the big judge alone on the held-out pool, but 92.2 against 93.0 on JudgeBench. |
| 36 | LLM Abstention Can Be a Prompt Artifact,… | no training | no | B | Adding an Unknown option cut true/false accuracy by 19.8 points and four-option accuracy by 1.2. |
| 48 | Gatekeeper | 5 | yes | B | A confidence loss improved deferral about 7 times (ARC-easy) and 10 times (ARC-challenge) over the tuned model without it; the small model's accuracy generally fell. |
| 62 | RouteLLM: Learning to Route LLMs with… | not stated | yes | B | Routers trained on chat votes were near random on MMLU; adding about 1,500 MMLU labels cut big-model calls by about 20%. |
| 64 | Sufficient Context | not stated | no | B | With 20% I-don't-know labels abstaining still fell from 11.8% to 1.2-2.2%; with plain tuning it fell to 0%. |
| 92 | Cascade-Aware Training of Language Models | not stated | yes | B | Training the small model only on tokens either model gets right cut big-model work by 13% at 87% accuracy (a caption says 50% at 86%). |
| 99 | R-Tuning: Instructing Large Language… | not stated | no | B | Training to mark unsure answers changed average precision on new MMLU domains by -1.3 at 3B, +2.3 at 7B and +10.0 at 13B. |
| 115 | FrugalGPT | not stated | yes | B | A learned cascade matched the best single model at 98.3%, 73.3% and 59.2% lower cost on three sets. |

### Model type (encoder or decoder, head or words)

| k | Paper | Runs, main result | Under 2B | Grade | Direction |
|---:|---|---:|---|---|---|
| 15 | Self Decision Distillation | 5 | yes | A | A pointer head beat a letter read-out by 1.15 points with 2-3 options and by 8.71 with 18 or more. |
| 41 | Task Format as a Factor in Adaptation | 15 | yes | A | The encoder beat its matched decoder by 3.86 points [3.33, 4.38] under full tuning; decoder with head and decoder writing the verdict were close (80.8 and 81.3). |
| 13 | Punching Above Their Weight | not stated | yes | B | A scoring head beat writing the letter by 2.2 to 3.1 points at 0.6B and 0.7 to 2.5 at 1.7B; no significant difference at 4B or 8B. |
| 18 | Small Heads, Strong Decisions | 1 | yes | B | Five read-outs lay between 81.3 and 82.0 in-domain, the letter read-out 1.41 ahead held-out; attention in both directions cost 3.5-6.0 in-domain and 5.4-11.8 held-out. |
| 19 | StartLux-Decision | 3 | yes | B | Attention in both directions over the prompt helped at four of five sizes, by up to 2.4 index points, and by 3.0 on 16 uncovered tasks. |
| 33 | Decision-Level Ordinal Modeling for… | 5 | no | B | Reading the score token gave kappa 0.685 against 0.646 for a written score, but the read-out was trained on top of the written-score model. |
| 45 | Valen-Decision-1.5 Technical Report | not stated | yes | B | At 0.8B a block mask reading in both directions gained 4.10 points on one track and lost 19.21 on a set with about 58 questions per text (one seed). |
| 88 | Qwen3Guard Technical Report | not stated | yes | B | At 0.6B writing the verdict beat a head, 88.1 against 86.3 on English prompts and 74.8 against 64.4 on a multilingual set; for responses the head sees only part of the text. |

## Verdict per factor

- Start (base or instruction-tuned): **Open, results conflict.** k14 favours instruct by 14 points (31B), k18 finds a tie from 0.6B to 14B, k49 favours base. None repeats the runs.
- Adapter (LoRA or full tuning): **Mostly agrees.** LoRA matches full tuning when rank and learning rate are high enough or tuned. The only grade A test (k41) found it 2 to 3 points behind at preset rates and equal after a rate search, done for the encoder only. Small decoders remain open.
- Target (labels or soft and teacher targets): **Conflicts, because "soft" means different things.** Human vote shares bring a model closer to human votes (k79, k90), but plain ECE can favour hard labels (k79). Soft targets changed decision accuracy little in the ablations of k4, k9 and k14 and did harm in k0, though a last distillation step in k4 added 2.4 points at 0.8B (no interval). Written reasons as a side task helped (k15, k98). Few papers scale both arms before comparing.
- Size: **Agrees on accuracy, not on calibration.** Larger is nearly always more accurate, with shrinking steps. ECE did not fall with size in k45. k19 and k65 repeat runs at each size but give no interval per size. The largest model often differs in generation or data (k6, k19, k45).
- Data variety: **Agrees that variety beats narrow data; conflicts on how far it carries.** Gains reach unseen tasks in instruction tuning (k27, k66, k70), but in decision models they stayed with the covered task families (k19) or vanished on new questions (k24). The number and the kind of tasks usually change together.
- Scaling (calibration after training): **Agrees in domain, conflicts under shift.** One temperature repairs most in-domain error (k74, k107). Elsewhere it failed or did harm in k11, k22, k35 and k38, but helped in k12. Losses that look better raw can lose after scaling (k74) or keep their lead (k117).
- Routing (asking a bigger model, or abstaining): **Conflicts by task.** Confidence beats random sending on some tasks and not on others (k23, k31). No paper repeats training runs and gives intervals.
- Model type (encoder or decoder, head or words): **Conflicts.** Heads win in k13 (small sizes) and k15, roughly tie in k18 and k41, and lose to words in k88. Reading in both directions costs accuracy in k18 and helps in k19. Only k41 uses a matched encoder and decoder: one size, one yes/no task.

## Least certain codes

- **k3** and **k8** under data variety: k3 varies only the kind of evidence, and k8 bundles varied data with teacher shares.
- **k57, k68, k69, k76** count as one-domain transfer only on the broad reading.
- **k90** counts as calibration through KL to human votes.
- **k31** and **k43** were seen only as an abstract and as search excerpts. **k49** and **k52** have a direction but no number.
