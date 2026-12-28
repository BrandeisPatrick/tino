# How well does training in one domain transfer?

**Short answer.** Narrow training usually helps its own domain and often lowers scores elsewhere. Against the untrained model, both harm (LLM-as-Jev at 4B) and gain (monitors, mostly on the nearest domain) have been reported. No study we found answers Patrick's question fully for small decision models.

| Paper | Sizes | Design | Seeds | Main transfer numbers | Untrained baseline? | Limits |
|---|---|---|---|---|---|---|
| [Honest Small Decision Models for Finance](https://arxiv.org/abs/2611.03755) | 0.8B-32B, LoRA | 3 training sets one at a time (public 14,576 rows; policy 1,857; outcome 15,640) and all together (32,073); tested on 4 panels | 3 at 2B only; 1 elsewhere | 2B, public-panel accuracy: public-trained 0.812, policy-only 0.627, outcome-only 0.461, all 0.813 | Partly: on the two finance panels, not on the public ones | Unequal rows; mix is the sum of all rows; one model kind |
| [LLM-as-Jev](https://arxiv.org/abs/2610.02076) | 0.6B, 4B | Intent-only, reasoning, or mixed training; tested in and out of domain | 1 (stated) | Intent only, change from untrained: 0.6B Banking77 +41.8, JevBench -3.0; 4B +7.7 and -6.5 | Yes | Intent set has no yes/no questions; one seed |
| [TableJEV](https://arxiv.org/abs/2612.09765) | 27B | Leave one source group out, 11 folds, updates and tokens held equal | Not stated for training | Mean AUC 0.716 before, 0.822 with the source, 0.714 without it: about 0% of the gain kept (my arithmetic) | Yes (an already trained decision model) | Tables only; large model |
| [Lev-3B](https://arxiv.org/abs/2610.38915) | 3B | System logs; one logging system and 18 log types kept out of training, calibration and selection | 1 (stated) | F1 88-99 on trained sources, 43.3 on the unseen system; general log data moved unseen attack accuracy 34.3 to 42.1 | Yes (unseen-system F1 12.2) | Unseen attack set is 178 records |
| [Small Heads](https://arxiv.org/abs/2611.15592) | 0.6B-14B | 15 pooled sources, 5 unseen; compares answer heads | 1 (stated) | 0.6B: 82.0 trained sources, 78.0 unseen; two-way attention in the decoder lost 5.4-11.8 on unseen | No | Mix only; no single-source arm |
| [StartLux-Decision](https://arxiv.org/abs/2610.17309) | 4B in the controlled runs | Adds task families, tests covered and uncovered tasks | Released models average 3-4 runs; ablation not seen | Covered tasks +8.6, uncovered +0.3 | Not seen | Its two-way attention gain (+3.0) contradicts Small Heads |
| [Ibis0 (biology forecasts)](https://arxiv.org/abs/2610.41015) | 30B mixture of experts | Leave one of 3 domains out | No training seeds mentioned | Share of Brier gain kept: 70.0%, 45.6%, 26.3%; calibration carried over, ranking skill did not | Yes | One field; large model |
| [Cross-domain training for LLM monitors](https://arxiv.org/abs/2605.12265) | 8B-235B | One classification task in training, new tasks in testing | Not stated; bootstrap intervals | Nearest domain kept about 75% of the in-domain gain; some others gave much less | Yes | Can ignore a new question on familiar text |
| [Guardrails on unseen policies](https://aclanthology.org/2026.acl-long.748/) | 1B-9B | Released guard models against their own starting models | None mentioned | Unseen policy F1: guard 0.65, its starting model 0.81 (Llama 8B) | Yes | Training sets differ by model |
| [Reward models under preference shift](https://arxiv.org/abs/2605.25629) | 1B/1.7B teachers, 8B | 3x3 train-by-test, helpful and harmless | 3 | Drop from own-domain training: 10.2 points at 1.7B, 8.2 at 8B (my averages, helpful set) | No | Preference scores, not typed questions |
| [Abusive language across datasets](https://aclanthology.org/K19-1088/) | BERT | 4x4 train-by-test | None mentioned | Drop from own-domain training averages 18 F1 points, range 2 to 41 (my arithmetic) | No | Sizes and label balance differ |
| [MultiQA](https://arxiv.org/abs/1905.13453) | BERT | Every source at 75K questions; mix is 15K from each of 5 | Not seen | Best zero-shot source averages 31.5% below own-domain training; equal-size mix 3.7% below the best source | No | Reading questions only |
| [MultiNLI](https://arxiv.org/abs/1704.05426) | LSTM era | Same task and labels, 10 genres, 5 unseen | Not seen | 72.3 on trained genres, 72.1 on unseen | No | Old models |
| [UnifiedQA](https://arxiv.org/abs/2005.00700) | T5 | Train on one question format or all | Not seen | Average on 12 unseen sets: yes/no only 24.2, choice only 42.3, all formats 60.7 | No | Format and domain vary together |
| [Expert language models](https://arxiv.org/abs/2302.03202) | 3B | One adapter per dataset (296) against T0-3B | Not seen | One dataset (CosmosQA) 54.6, T0-3B 51.4; only 7 of 296 beat T0 | No (T0-3B is the baseline) | Best expert was picked on test sets |
| [FLAN](https://arxiv.org/abs/2109.01652) | 0.4B-137B | Hold out whole task clusters | Not seen | At 8B and below, tuning hurt unseen clusters | Yes | Old models |
| [Domain robustness](https://arxiv.org/abs/2306.00168) | Up to 70B | 7 tasks, 5-6 domains each, equal training size | None mentioned | Source drop and target drop can disagree in sign, so report both | Few-shot models | No single number carries over |
| [Do Generalisation Results Generalise?](https://arxiv.org/abs/2512.07832) | 2.7B-32B | Several unseen test sets, many checkpoints | None mentioned | Whether two unseen sets agree depends on the model | Not seen | Mainly language inference |
| [Generalizability across architectures](https://aclanthology.org/2024.genbench-1.11/) | BERT, RoBERTa, OPT, T5 | Train on SNLI or SQuAD, test on others | 3 | SNLI to MultiNLI: RoBERTa-base 91.4 to 80.2, OPT-base 89.6 to 71.3; decoders do better on reading | No | Different pretraining data |
| [What Language Model Architecture Works Best for Zero-Shot](https://arxiv.org/abs/2204.05832) | 4.8B, 11B | Architectures before and after multitask tuning | Not seen | Untuned, decoder best (42.4); tuned, encoder-decoder 53.7, decoder 45.8 | Yes | Large; no pure encoder |


"Not seen" means the text we read does not say. "My arithmetic" marks numbers computed from the paper's table.

## 1. Has this matrix been published?

**Not that we found**, for typed decision models under 2B with several seeds. Four papers come close, so the claim must be narrow:

- **Finance** has the matrix, but with unequal rows, and three seeds only at 2B.
- **LLM-as-Jev** has 0.6B and the untrained model, but one seed.
- **TableJEV** leaves one source out with equal training, but at 27B.
- **Reward models** has a 3x3 matrix with three seeds, including 1.7B, but not typed questions.

What would be new: equal data, matched question types, several seeds, and encoder against decoder against a normal LLM. "Narrow training hurts elsewhere" is already known.

## 2. How did strong papers define a domain and keep data equal?

- **Genre, same task** (MultiNLI): the cleanest, because only the text changes.
- **Data source** (MultiQA, Small Heads): the most common.
- **Task family** (FLAN, StartLux): the strictest test of new skills.

Copy MultiQA for amount: every source has 75K questions, and the mix also totals 75K. Domain Robustness also balances labels. TableJEV also fixes updates and tokens.

## 3. Which measures?

| Measure | Meaning | Use |
|---|---|---|
| Target drop | Trained on the test domain, minus trained elsewhere | **Main measure**; works for all three model kinds |
| Gain over untrained | After training, minus before | Shows harm; only for models that can answer before training |
| Share of gain kept | Gain from elsewhere, divided by own-domain gain | Only when the own-domain gain is clearly above zero |
| Source drop | Own-domain score, minus score elsewhere | Report beside target drop, never alone |

Also report calibration error, with the temperature fitted on the training domain only. On Lev-3B's unseen system, scaling left most confident misses in place.

## 4. Recommended domains

Same number of questions for each, one third per question type. "Recast" means we would build the question from a human label by code.

| Training domain | Choice | Yes/no | Score |
|---|---|---|---|
| A. Online moderation | HateXplain | Civil Comments | Measuring Hate Speech |
| B. Rules and records | procedural-typed-decisions, assay-synthetic | same | same |
| C. Customer requests and shopping | BANKING77, MASSIVE, CFPB | **recast** from ESCI (exact match or not) | **recast** from ESCI (four relevance levels) |
| Mix | one third of each, same total | | |

- **C is the weak one.** Only its choice questions are native. The backup is judging answers: HelpSteer2 gives native scores and HelpSteer3 a preference between two answers, but yes/no is still recast and the texts are long.
- **Impossible as full training domains:** evidence reading (VitaminC, SNLI, SQuAD 2.0, TabFact) and law (LexGLUE). Neither has a native score source, so domain and question type would be mixed up.
- **Leave out Aegis 2.0.** Its card says its prompts come from Anthropic's HH-RLHF, so Anthropic model text may be inside. `datasets.json` says "none found"; please correct it.
- **Leave out assay's `dates` part.** It repeats a kev test skill.

**Tests**

| Distance | Sources |
|---|---|
| Same domain | Each domain's own test split |
| Same domain, new source | A: DICES, TweetEval offensive. B: unused procedural configurations. C: CLINC150, Schema-Guided Dialogue |
| Never trained: opinion | Emotion (choice), IMDB (yes/no), SST-5 (score). **The only unused domain with all three types** |
| Never trained: evidence | ContractNLI, PubMedQA (choice); PAWS, QNLI (yes/no) |
| Never trained: knowledge | MMLU, ARC, CommonsenseQA (choice); StrategyQA (yes/no) |
| Never trained: judging answers | HelpSteer2 (score), RewardBench 2 (choice), unless used for C |

New sources for A are yes/no only and for C choice only, so compare within a question type. Keep GoEmotions and DynaSent out of every training set, or opinion stops being unseen. On transfer-v9, offensive tweets are near A and the rule questions near B, so do not call those unseen.

## 5. What would make the result meaningless?

1. **Question type changes with domain.** UnifiedQA trained on yes/no alone averaged 24.2, against 60.7 for all formats. LLM-as-Jev's intent training pushed answers toward "yes".
2. **Unequal data or steps**, or a mix with more rows. This is the finance paper's main weakness.
3. **A false untrained baseline.** An encoder or decoder with a new random head starts at chance, so any training looks like a gain. Use the same decoder answering in words before training, and target drop for encoders.
4. **An untrained model already at chance.** Then harm cannot show. Ettin decoders are plain base models, so measure this first; if they fail, add Qwen3-0.6B.
5. **Encoders and decoders with different pretraining.** Use Ettin pairs.
6. **One source domain for the encoder question.** In GenBench the winner changed with the training task.
7. **Tuning on the test domains**: learning rate, checkpoint, temperature or "best single domain".
8. **One test set per domain.** 2512.07832 shows two unseen sets can disagree.
9. **Shared text**: SQuAD with QNLI, MultiNLI with ChaosNLI.
10. **Too few seeds.** With no real effect, two seeds agree in sign half the time, and three a quarter of the time.
11. **Overclaiming.** Three training domains are three examples, not "domains in general".

**Runs:** 3 model kinds x 4 training sets = 12 per seed: 24 with two seeds, 36 with three. I recommend three for this ablation, because the project counts a claim only when all seeds agree.

## Not checked

- Seeds where the table says "not seen".
- Whether any unpublished or non-arXiv work has this matrix.
- Zero-shot scores of Ettin decoders on typed questions.
- Whether HateXplain's three options can be matched to the longer lists in B and C. Report by option count.
