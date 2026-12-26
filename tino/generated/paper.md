# Teacher Targets and Temperature Scaling in a Small Decision Model

**Tino · Working paper · December 2026**

[PDF](../paper.pdf) · [Run archive](https://github.com/BrandeisPatrick/tino/tree/989f4081f122525f251e92ca4d1afd0282949ba8/runs) · [Study plan](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/docs/PHASE2.md) · [Paired comparisons](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/docs/seed_compare.json) · [Cascade code](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/scripts/insights.py)

## Abstract

Does a teacher improve calibration once a student can fit its own temperature? We audit Tino, a 0.6B-parameter model that chooses among supplied options. On 764 transfer-v4 questions, mean accuracy over three Mac runs per objective was 63.66% with labels alone and 62.39% with an equal mix of labels and teacher targets. The ordering changed across seeds. Raw expected calibration error averaged 12.82% and 4.51%. Fitting one temperature per student brought the means to 4.56% and 5.24%. Both approaches remained overconfident on deadline decisions. In a two-run replay with 25% teacher weight in training, a 4B fallback gained 8.57 percentage points on transfer-v4 at a projected 64% call rate. The gain on decision-v7 was 0.07 points. This policy awaits evaluation on questions held out from its selection.

## 1. Which probabilities reach the user?

A model can choose the right option and still attach too much confidence to that choice. Consider a model that judges whether a request meets a deadline. If it gives its chosen answer a probability of 0.8, how often is that answer right?

**Figure 1.** Expected calibration error (ECE, 15 bins) on transfer-v4. Lower is better. Run columns follow Table 4. Seeds are 0, 1, 2 except for cloud labels, which use 0, 1, 1. Means give each run equal weight.

| Setting | ECE (%) | Run 1 | Run 2 | Run 3 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mac, labels | Raw | 15.16 | 11.10 | 12.19 | 12.82 |
| Mac, mixed | Raw | 4.88 | 4.02 | 4.63 | 4.51 |
| Cloud, labels | Raw | 18.28 | 13.75 | 12.41 | 14.81 |
| Cloud, mixed | Raw | 5.34 | 4.18 | 6.29 | 5.27 |
| Mac, labels | Scaled | 5.50 | 4.01 | 4.18 | 4.56 |
| Mac, mixed | Scaled | 4.58 | 5.27 | 5.86 | 5.24 |
| Cloud, labels | Scaled | 7.66 | 5.39 | 5.27 | 6.11 |
| Cloud, mixed | Scaled | 7.24 | 4.23 | 8.94 | 6.80 |

Tino can change its probabilities at two stages. During training, a small student can learn from a teacher's distribution over options as well as from the answer key. After training, either student can divide its logits by a positive number fitted on separate calibration questions. This scaling preserves every top choice. The apparent advantage of mixed training in raw ECE largely disappears after this step.

**Which confidence?** Throughout, including in the 4B replay, confidence means the largest option probability. Tino's [interface](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/tino/api.py) scales probabilities by default. Its separate confidence field adjusts for chance on categorical questions and uses dispersion on ordered questions. The replay thresholds apply to the probabilities themselves.

## 2. What the archive compares

**Study design.** We audit predictions at [Tino revision 989f408](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/HANDOFF.md). The [study plan](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/docs/PHASE2.md), written after initial runs, made transfer-v4 accuracy primary and calibration secondary. We focus on two objectives repeated on both machines. The tests have been inspected repeatedly. The source breakdown and the later cascade analysis are exploratory. We ran no models for this audit.

### 2.1 A common student with two training objectives

Each question supplies a state, instructions and alternatives. Following Kev [1], the student reads them in order. A 256-dimensional pointer head compares a final decision representation with each option's end representation by scaled dot product. A softmax gives probabilities in one pass. We score the most probable option on binary, categorical and ordered tasks. For ordered tasks we require the exact level, though the interface reports the expectation.

The main Mac runs adapted Qwen3-0.6B-Base [2] on an Apple M4 with MLX and a float32 backbone. Rank-16 LoRA updates [3] covered attention and feed-forward projections. The adapters and head had 10,617,344 trainable parameters. Both objectives used two epochs, a 2,048-token batch budget and AdamW. Peak learning rates were $10^{-4}$ for the adapters and $2\times10^{-4}$ for the head.

**Labels.** Write $p$ for the student's probability vector and $y$ for the correct option. Training on labels alone minimizes $-\log p_y$.

**Mixed targets.** Distillation adds a teacher distribution [4]. A [four-bit Qwen3-4B-Instruct-2507](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/configs/teacher-qwen3-4b.json) scored next-token option letters without generating text. Its [chat prompt](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/tino/teacher.py) includes the full state. In training and archived evaluations, the [student](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/tino/format.py) saw at most 383 state tokens plus a marker. The API allows longer states. Only the teacher is softened during training [5]. Dividing its letter logits by 8.987, fitted on 1,088 calibration questions, and applying softmax gives $q$. The loss is

$$
L_\alpha=(1-\alpha)(-\log p_y)+\alpha\,D_{\mathrm{KL}}(q\Vert p).
$$

Our main mixture uses $\alpha=0.50$. The 12,576 decision-v7 training records contain 15,576 questions. The teacher covers 14,576. The other 1,000 have more than 26 options and use labels alone. Mixed training thus uses calibration labels indirectly.

### 2.2 Selection and evaluation

Tino uses both synthetic subsets and selects the earliest checkpoint maximizing accuracy on 1,468 development questions. Kev specifies one synthetic subset and macro-averaged development log loss [1]. For each student, the trainer fits a temperature $T$ by minimizing log loss [6] on the same 1,148-question calibration split used for the teacher.

Decision-v7 tests 1,440 questions from familiar sources. Transfer-v4 tests 764 from 11 sources or rule families held out of adaptation by design. Transfer-v9 repeats all 764 and adds 500. Tino scores all items for accuracy, including 110 with deciding evidence removed. For these items, Kev specifies a confidence comparison with intact controls [1]. Transfer-v9 is a stress test with substantial overlap.

## 3. What remains after temperature scaling?

**Accuracy.** On transfer-v4, the mixed student got 18 more answers right at seed 0, then 19 and 28 fewer at seeds 1 and 2. The mean difference was $-1.27$ percentage points. The archived 95% bootstrap interval spans $-3.36$ to $+0.87$ points. The two-sided sign-flip test gave $p=0.255$ and the Holm adjustment gave $p=1.00$. Both procedures treat questions as independent and hold training runs fixed (Appendix A). These comparisons establish neither an accuracy gain nor equivalence.

**Confidence.** Expected calibration error (ECE) divides the unit interval into 15 equal-width bins. In each bin it takes the absolute difference between mean confidence and accuracy. We weight those differences by the fraction of questions in each bin and then average ECE across runs. Bin boundaries and sample size matter [7].

**Table 1.** Transfer-v4 means, three runs per row. Confidence is the mean largest probability. Log loss in nats and the multiclass Brier score use all options. Lower values are better for both losses. Scaling preserves accuracy.

| Setting | Acc. (%) | Conf. raw (%) | Conf. scaled (%) | Log loss raw | Log loss scaled | Brier raw | Brier scaled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac, labels | 63.66 | 76.00 | 65.10 | 0.984 | 0.822 | 0.500 | 0.466 |
| Mac, mixed | 62.39 | 62.75 | 65.32 | 0.815 | 0.817 | 0.473 | 0.475 |
| Cloud, labels | 61.21 | 75.19 | 64.96 | 0.978 | 0.838 | 0.523 | 0.483 |
| Cloud, mixed | 61.74 | 62.61 | 66.18 | 0.813 | 0.816 | 0.471 | 0.475 |

On the Mac, before scaling, the label student averaged 76.00% confidence at 63.66% accuracy. Mixed training lowered both log loss and Brier score in each seed. After scaling, labels had slightly lower mean Brier score and mixed training had slightly lower mean log loss. Cloud runs show a similar drop in raw ECE. Both scaled losses favor mixed targets there, while scaled ECE favors labels.

**Table 2.** Mac training at 0.6B. Weight is the teacher's share on eligible items. The last row uses the teacher's original logits at temperature 1. Mean $T$ is the fitted student temperature. Seeds start at 0. The v9 test includes all of v4.

| Teacher weight | Seeds | Acc. v7 (%) | Acc. v4 (%) | Acc. v9 (%) | Mean T | v4 ECE raw (%) | v4 ECE scaled (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 3 | 81.06 | 63.66 | 55.67 | 1.95 | 12.82 | 4.56 |
| 0.25 | 2 | 82.64 | 63.81 | 55.30 | 0.95 | 5.54 | 5.47 |
| 0.50 | 3 | 80.97 | 62.39 | 54.88 | 0.87 | 4.51 | 5.24 |
| 0.75 | 2 | 78.61 | 61.91 | 54.27 | 0.80 | 4.84 | 5.31 |
| 1.00 | 3 | 75.97 | 63.96 | 55.25 | 0.89 | 6.84 | 5.76 |
| 0.50, unsoftened | 2 | 79.65 | 62.76 | 54.91 | 1.42 | 9.31 | 4.99 |

**Did softening matter?** The unsoftened pair averaged 9.31% raw ECE versus 4.45% for the same two seeds with a softened teacher at $\alpha=0.50$. Both temperature predictions in hypothesis H4 failed. Unsoftened runs gave $T=1.47$ and $1.37$, below 1.5. The softened range of 0.8 to 1.1 also had a counterexample ($T=0.778$, weight 0.75, seed 1). A control with equally soft targets unrelated to teacher judgments would help separate smoothing from the information in those judgments [8].

## 4. Which errors does a pooled number hide?

After scaling, the mixed student's mean confidence exceeded accuracy by 2.93 percentage points on transfer-v4. On the 40 deadline questions, the excess was 44.86 points. On 116 SciQ questions, confidence fell 6.22 points short of accuracy. Averaging across questions cancels errors in opposite directions.

**Figure 2.** Source gaps after scaling, averaged over three Mac seeds. Positive values mean overconfidence. Group counts use the benchmark’s identifiers. The final three rows test logical composition. Gaps are in percentage points (pp).

| Source | Items | Groups | Labels (pp) | Mixed (pp) |
| --- | ---: | ---: | ---: | ---: |
| MMLU | 116 | 80 | +11.2 | +6.1 |
| SciQ | 116 | 80 | -3.1 | -6.2 |
| Emotion | 116 | 80 | -3.5 | -5.2 |
| PAWS | 80 | 80 | -7.8 | -4.8 |
| QNLI | 80 | 80 | -5.4 | +0.8 |
| Offensive tweet | 80 | 80 | -2.0 | -5.3 |
| Authorization | 40 | 20 | +2.4 | +34.6 |
| Deadline | 40 | 20 | +30.8 | +44.9 |
| Combination | 32 | 8 | +3.5 | +4.6 |
| Negation | 32 | 8 | +3.1 | +3.7 |
| Exception | 32 | 8 | +7.8 | +4.7 |

[Full source breakdown before and after scaling](sources.md)

**A check across all sources.** Let $r_i$ be confidence minus the indicator of a correct choice on question $i$. For a partition $\mathcal{P}$ of the $n$ questions, define

$$
D(\mathcal{P})=\frac{1}{n}\sum_{A\in\mathcal{P}}\left|\sum_{i\in A}r_i\right|.
$$

Confidence bins give ECE. Using sources gives a weighted mean absolute source gap. We take absolute values within each run before averaging across runs, giving 7.43 points for labels and 9.47 for mixed targets after scaling. Figure 2 instead displays signed means. Splitting by both source and bin must yield at least the larger of the two errors by the triangle inequality, even with identical predictions.

**Limits.** On deadlines, confidence averaged 69.94% and 69.86% with labels and mixed targets, while accuracy was 39.17% and 25.00%. The gaps ranged from 7.95 to 63.39 points for labels and 40.10 to 49.65 for mixed targets across seeds. These 40 items come from just 20 groups. They cannot establish a safe action threshold.

## 5. When should the smaller model ask for help?

The 4B model can also help at inference. When the student's largest scaled probability is below $g$ and the teacher can score all options, the cascade chooses the option maximizing

$$
(1-w)\log p_j(T)+w\log q_j(9).
$$

Here $p_j(T)$ is the scaled student probability and $q_j(9)$ uses the teacher's rounded temperature of 9. Otherwise the student decides alone. The training weight $\alpha$ and the inference weight $w$ serve different purposes.

**Selection.** For each run, the [original analysis](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/scripts/insights.py) tried 21 values each of $w$ and $g$ from 0 to 1 in steps of 0.05. It weighted decision-v7 and transfer-v4 development equally, then minimized the mean call rate within half a percentage point of the best accuracy. Eight of 11 transfer-v4 test sources also occur in its development set, covering 668 of 764 test items. Students were highlighted after inspecting results. We replayed the recorded settings without a new search.

**Table 3.** Four of five settings in the archived replay had multiple Mac seeds. Alone and gated are accuracies (%). Change uses unrounded accuracies, gated minus alone in percentage points. The call rate is the percentage of all questions sent to the 4B model. The 1.7B backbone used bfloat16.

| Student, weight | Seeds | v4 alone (%) | v4 gated (%) | v4 change (pp) | v4 calls (%) | v7 change (pp) | v7 calls (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B, 0.25 | 2 | 63.81 | 72.38 | +8.57 | 64.01 | +0.07 | 24.69 |
| 0.6B, 0.50 | 3 | 62.39 | 72.64 | +10.25 | 74.96 | -1.48 | 36.04 |
| 1.7B, 0 | 3 | 67.06 | 72.29 | +5.24 | 54.32 | -0.07 | 23.43 |
| 1.7B, 0.50 | 2 | 67.02 | 71.73 | +4.71 | 57.53 | -1.67 | 30.03 |

[Per-run thresholds, correct answers and calls](replay.md)

Among the two 0.6B rows, $\alpha=0.25$ used fewer calls and retained decision-v7 accuracy on average. Seeds 0 and 1 used $w=0.35$ with gates of 0.75 and 0.70, respectively. On transfer-v4 they went from 497 to 552 and from 478 to 554 correct out of 764, with 978 calls in 1,528 decisions. The teacher alone scored 569 of 764 (74.48%), above every cascade mean in Table 3. On decision-v7, seed 0 gained three answers and seed 1 lost one. The teacher covered 1,324 of 1,440 questions.

### 5.1 What a fresh comparison would need

A useful gate depends on what the teacher adds on selected items [9]. Chen and colleagues compare routing to reasoning against random routing [10]. Here a random gate at the same call rate with the same blend would test selection. Using only the teacher on the same selected items would test the blend. Calls alone cannot establish latency, memory or cost savings.

The [proposed check](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/TAKEOVER_PROMPT.md) would freeze both $\alpha=0.25$ policies and average paired accuracy changes equally over five suites (3,293 questions). Student results there are known. These suites were held out from gate selection. The 4B comparison has yet to run. A change of teacher precision needs a check against historical predictions. The expected gain, grouping and handling of ineligible items should be recorded before scoring. This follow-up awaits separate approval.

## 6. Interpretation and limits

**Prior evidence.** A softened teacher can transfer calibration [5]. Shrestha's model cards compare an extra epoch on Kev-0.8B with a 50/50 mix from Kev-4B or with labels alone [11]. Geuter and colleagues mix targets on public data and use confidence to trigger reasoning, averaging log probabilities across passes [12]. In larger models, Chen and colleagues also find that scaling narrows transfer ECE gaps. Their methods retain a Brier advantage [10]. Sifa and colleagues find low scaled ECE can coexist with poor separation of correct and incorrect answers [13]. Other preprints study entropy-based escalation within one model [14] and compare soft targets with reasoning traces [15].

**What the evidence supports.** When labeled calibration data are available, a label-only model with a fitted temperature is a useful baseline. In Tino's repeated runs, scaling largely erased the raw ECE advantage of mixed training. No recipe led on every metric. Low overall error in confidence gives little assurance about a particular source. Testing the 4B cascade requires evidence outside its selection process.

## A. Run accounting and inference

**Table 4.** Main transfer-v4 runs. Correct counts are out of 764. Raw and scaled columns give ECE (%). Start names the initialization. Redraw marks cloud runs that redraw dropout masks during backward recomputation, matching the Mac convention.

| Setting | Seed | Start | Best step | Correct | T | Raw | Scaled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac, labels | 0 | MLX | 2881 | 468 | 2.009 | 15.16 | 5.50 |
| Mac, labels | 1 | MLX | 2154 | 497 | 1.959 | 11.10 | 4.01 |
| Mac, labels | 2 | MLX | 2880 | 494 | 1.882 | 12.19 | 4.18 |
| Mac, mixed | 0 | MLX | 1800 | 486 | 0.951 | 4.88 | 4.58 |
| Mac, mixed | 1 | MLX | 2872 | 478 | 0.843 | 4.02 | 5.27 |
| Mac, mixed | 2 | MLX | 2880 | 466 | 0.818 | 4.63 | 5.86 |
| Cloud, labels | 0 | Torch | 2881 | 476 | 2.052 | 18.28 | 7.66 |
| Cloud, labels | 1 | Torch, redraw | 2872 | 452 | 1.724 | 13.75 | 5.39 |
| Cloud, labels | 1 | MLX, redraw | 2878 | 475 | 1.667 | 12.41 | 5.27 |
| Cloud, mixed | 0 | Torch | 2881 | 465 | 0.822 | 5.34 | 7.24 |
| Cloud, mixed | 1 | MLX, redraw | 2154 | 477 | 0.905 | 4.18 | 4.23 |
| Cloud, mixed | 2 | MLX, redraw | 2520 | 473 | 0.763 | 6.29 | 8.94 |

We summarize the PyTorch bfloat16 cloud runs separately. The two seed-1 label runs share a question order. One seed-2 label run collapsed, reaching development log loss 1.4785 near uniform prediction, and stopped at step 522. It contributes no test score. Two cloud starts stopped before evaluation. Two Mac label starts stopped under memory limits. We exclude a separate Mac bfloat16 repeat of seed 0 from the means.

The plan named McNemar's test and corrected intervals. The [implemented test](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/scripts/seed_compare.py) averages correctness across seeds per question, then uses 20,000 paired sign flips and 5,000 percentile bootstrap samples of questions. It applies Holm correction to 15 accuracy tests under RQ4 and separates three H4 tests grouped with RQ4 in the plan. Intervals are unadjusted. The 764 items form 544 groups (444 singles, 40 pairs and 60 quartets). Neither procedure accounts for grouping or variation across training runs. Calibration and source contrasts are descriptive.

## References

[1] Jared Palmer. [*Kev*](https://github.com/jaredpalmer/kev) and [*Kev suites*](https://huggingface.co/datasets/jaredpalmer/kev-suites/tree/cc4bac803e73112689ec327ffa481c519cbc7a05). Software and benchmark data, 2026. See the [decision-v7](https://huggingface.co/datasets/jaredpalmer/kev-suites/blob/cc4bac803e73112689ec327ffa481c519cbc7a05/v7/decision-v7/manifest.json) and [transfer-v9](https://huggingface.co/datasets/jaredpalmer/kev-suites/blob/cc4bac803e73112689ec327ffa481c519cbc7a05/v9/transfer-v9/manifest.json) manifests at revision cc4bac80.

[2] Qwen Team. [*Qwen3 Technical Report*](https://arxiv.org/abs/2505.09388). arXiv:2505.09388, 2025. See also the [0.6B base model](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) and [4B Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Tino uses the [MLX four-bit version](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/tree/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b).

[3] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen. [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685). ICLR, 2022.

[4] Geoffrey Hinton, Oriol Vinyals and Jeff Dean. [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531). arXiv:1503.02531, 2015.

[5] Han Guo, Ramakanth Pasunuru and Mohit Bansal. [*An Overview of Uncertainty Calibration for Text Classification and the Role of Distillation*](https://aclanthology.org/2021.repl4nlp-1.29/). RepL4NLP, pp. 289–306, 2021. See Section 4.4.

[6] Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Q. Weinberger. [*On Calibration of Modern Neural Networks*](https://proceedings.mlr.press/v70/guo17a.html). ICML, PMLR 70, pp. 1321–1330, 2017.

[7] Rebecca Roelofs, Nicholas Cain, Jonathon Shlens and Michael C. Mozer. [*Mitigating Bias in Calibration Error Estimation*](https://proceedings.mlr.press/v151/roelofs22a.html). AISTATS, PMLR 151, pp. 4036–4054, 2022.

[8] Shrey Desai and Greg Durrett. [*Calibration of Pre-trained Transformers*](https://aclanthology.org/2020.emnlp-main.21/). EMNLP, pp. 295–302, 2020. See Table 3.

[9] Wittawat Jitkrittum, Neha Gupta, Aditya Krishna Menon, Harikrishna Narasimhan, Ankit Singh Rawat and Sanjiv Kumar. [*When Does Confidence-Based Cascade Deferral Suffice?*](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html) NeurIPS 36, 2023. See Proposition 3.1.

[10] Ziyi Chen, Yan Zhang, Jianhui Wei, Jianing Yin and Daoan Zhang. [*Large Decision Models: Repurposing Large Language Models as Single-Pass Decision Makers*](https://arxiv.org/abs/2610.15501). arXiv:2610.15501v1, 2026. See Figure 2, Appendix Q and Table 30.

[11] Anish Shrestha. [*Qwen3.5-0.8B decision distillation from Kev-4B*](https://huggingface.co/anish-shrestha/qwen3.5-0.8b-decision-distill-4b/blob/4c3b8314e26106ada4bb8a9978776e3171c12f8b/README.md) and [*matched gold-label control*](https://huggingface.co/anish-shrestha/qwen3.5-0.8b-decision-gold-control/blob/ef5fd88b12df85be72d30de99bfea416a561d1d6/README.md). Hugging Face model cards, accessed December 2026.

[12] Jonathan Geuter, Andrew Cheng and David Alvarez-Melis. [*Releasing the Inner Jev: A Simple Recipe for Open Decision Models*](https://arxiv.org/abs/2610.17205v2). arXiv:2610.17205v2, 2026. See Section 4 and Table 16.

[13] Rafet Sifa, Rajkumar Ramamurthy, Tobias Deußer and David Berghaus. [*When Can You Trust a Jev Probability? Typed Decision Models as Measurements*](https://arxiv.org/abs/2612.07552v1). arXiv:2612.07552v1, 2026. See Tables 2 and 3.

[14] Wenliang Zhong, Qi Li, Kushal Kumar, Prashant Mathur, Abhishek Dan and Rob Barton. [*One Model, Two Speeds: Self-Distilling Reasoning Marginals into Calibrated Decision Modes*](https://arxiv.org/abs/2612.31084v1). arXiv:2612.31084v1, 2026.

[15] Haobo Fu et al. [*Self Decision Distillation: From Token Prediction to Jev-Like Typed Decision Making*](https://arxiv.org/abs/2612.41022v1). arXiv:2612.41022v1, 2026. See Section 4.1.

## Data and reproducibility

The [Tino archive](https://github.com/BrandeisPatrick/tino/tree/989f4081f122525f251e92ca4d1afd0282949ba8) supplies scores and predictions. The [teacher training revision](https://huggingface.co/datasets/BrandeisPatrick/tino-teacher-labels/tree/31e5bfd7100cb600f8272437c33a7ab755a1cfbe) and [replay revision](https://huggingface.co/datasets/BrandeisPatrick/tino-teacher-labels/tree/e3b9803b3b3b674ecaac505fe175cdecfa410024) contain identical teacher files for these tests. Source gaps and cascades use saved student logits rounded to four decimals. We retain original run scores because rounding can change bin assignments (9.31% raw ECE for the unsoftened pair, 9.35% on replay). Student calibration logits are unavailable, so we use recorded temperatures. We could not independently exclude training overlap.

Codex agents drafted this paper and independently reviewed successive drafts. It has not undergone external peer review.
