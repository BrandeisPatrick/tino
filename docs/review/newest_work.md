# Has our question already been answered? (work up to 27 December 2026)

**Partly.** We found no paper with the full comparison: each domain alone, tested on the others, with three model types and an equal-size mix, under 2B, with Brier and a home-fitted temperature. Most of the pieces are published separately. Two papers we already knew stay very close: 2610.33813 (three model types, one safety task, no calibration) and 2611.03755 (finance matrix, unequal amounts).

## The five closest new papers

1. **SecJev** (2610.03073). It trains 0.8B to 9B decoders on security only, then tests on general questions. At 0.8B, accuracy on new general sources falls from 68.45 to 66.01, while 2B and larger hold. ECE at 0.8B is 24.36 raw and 21.10 with the security temperature. The starting model had 4.19 (Tables 8, 15). This is the nearest to our trust question. It has one training field, no encoder, no mix and one run.
2. **Biomedical claim checking** (BioNLP 2026, 2026.bionlp-1.57). It trains on one dataset and tests on the other, both ways, with 1,008 examples each. It compares an encoder with decoders answering in words. No probabilities are scored, and the decoders are 3B to 7B.
3. **Simulated survey respondents** (2611.31613). It trains on study A, study B or both, then tests on unseen studies, at 0.8B and up. Training on both gives the lowest loss, but uses the sum of the data and one seed. The authors ask for "matched-volume ablations".
4. **Emotion in five languages** (2611.27721). Encoders are trained on one dataset and tested on the rest, with 3 seeds. ECE rises from about 0.13 at home to 0.20 to 0.23 elsewhere. A home temperature brings it to 0.10 to 0.12, and a target temperature to 0.059. No decision model is trained.
5. **PathJev** (2610.32478). It compares a decision head with a generative twin on the same data, 3 seeds, on two organs left out of training. The head is more accurate there (0.390 against 0.277) but can be worse calibrated (ECE 0.301 against 0.110). It is a 4B image model.

| Paper | Sizes | Seeds | Equal data per domain? | Calibration elsewhere? | What it leaves open |
|---|---|---|---|---|---|
| 2610.03073 SecJev | 0.8B-9B | 1 | One field only | Yes, with home temperature | Matrix, encoder, mix |
| 2026.bionlp-1.57 | Encoder base; 3B-7B | Not seen | Yes, 1,008 | No | Trust, head on decoder, mix |
| 2611.31613 | 0.8B-9B | 1 | No (18,591 / 36,297 / 54,888) | Loss only | Equal-size mix, model types |
| 2611.27721 | XLM-R base | 3 | No (1,305-24,802) | Yes, with home temperature | Trained decoders, mix |
| 2610.32478 PathJev | 4B | 3 | One mix | Yes, with home temperature | Encoder, single domains |
| 2611.15572 | 0.6B, 1.7B | 1-3 | One mix | Yes, with home temperature | Encoder, matrix |
| 2610.38915 Lev-3B | 3B | 1 | No | Yes, with home temperature | Encoder, equal amounts |
| 2612.08250 | 9B-30B | 1 | Not seen | No | Small models, trust, mix |
| 2026.findings-emnlp.2358 | BERT-size; 7B-8B | 4 | Not seen | No | Option questions, trust, mix |

## What a reviewer would call new

- **The crossing itself.** The same questions, each domain alone, all other domains, and three model types.
- **Does model type change transfer?** Published answers conflict. Encoders held up better in argument mining (2026.findings-emnlp.2358). Decoders of 3B to 7B mostly held up better in claim checking. In a 4B mix, letters and a pointer head tied on unseen tasks (64.53 and 64.33, 2612.41022).
- **One domain against a mix with the same number of questions.** We saw equal-size mixes only for languages (2612.33377, 2611.33307). A 27B study we already knew (2612.09765) held training steps equal, but it left one source out instead of training on one alone.
- **Brier and temperature transfer by model type**, with several seeds and the untrained model as a baseline.

**Not new, so do not claim it:**

- Narrow training can hurt trust elsewhere.
- More varied data often helps.
- A home temperature often helps only partly. It can also hurt: 0.017 to 0.090 on one fresh medical set (2611.39842).

## What could not be checked

- **Search reach.** We screened about 43,000 arXiv titles (September only in part) and about 14,500 ACL Anthology abstracts from 2026. A title can hide a relevant test. SecJev was missing from our earlier lists.
- **Blocked or missing.** The arXiv search service, Semantic Scholar and the 2026 NeurIPS proceedings page did not open. Papers under review elsewhere were not searched.
- **Reading depth.** Some papers were read only in the relevant sections, and a few only as abstracts. `new_work.json` marks each one.
- **Lost tables.** Per-dataset ECE in 2611.15572 (Table A.6.1) did not survive in the text we could get.

## Added on December 28: encoder against decoder, and option order

| Study | What it shows | Read |
|---|---|---|
| UltraBERT-JEV ([2611.17867](https://arxiv.org/abs/2611.17867)) | A 380M encoder against a fully tuned Qwen3-0.6B on the same decision data: 69.7 to 72.1% against 67.6% at home, 57.8 to 59.6% against 56.1% outside. Pretraining differs. Full tuning led the adapter by 4.6 points at home and not outside | Main sections |
| MADE ([2604.15203](https://arxiv.org/abs/2604.15203)) | More than 20 encoders and decoders on one medical task. Full tuning led the adapter by 0.12 and 0.09 macro-F1 on Ettin decoders at 400M and 1B | Main sections |
| From Label Budget to Deployed Threshold ([202612.0605](https://www.preprints.org/manuscript/202612.0605)) | 2,387 runs of encoders and small decoders on human or teacher labels, three yes/no tasks | Search excerpt only |
| TypedBench ([2610.11392](https://arxiv.org/abs/2610.11392)) | Existing decision models scored on wording changes and calibration. Trains nothing | Abstract |
| Order Sensitivity ([2611.31174](https://arxiv.org/abs/2611.31174)) | Ten decision models lose 13.5 to 64.2% of their average accuracy in the worst option order. Reading options side by side removes this | Main sections |
| Position Bias in Decision-Model Judges ([2612.34397](https://arxiv.org/abs/2612.34397)) | Seven decision models: about one item in five gets a different answer across four orders | Abstract |
| Confidence-Routed Cascades ([2612.24715](https://arxiv.org/abs/2612.24715)) | A small encoder passes its least sure prompts to a hosted decision model, against random calls, three seeds, one safety task | Main sections |

In MADE the encoders used a classification head and the decoders wrote their answers, so its encoder lead (0.51 against 0.44 at 400M, 0.53 against 0.47 at 1B) mixes the two.

**What is still open, in narrow words:** no study found puts a matched encoder and decoder, many kinds of question, adapter or full tuning, teacher probabilities, data variety and consistency together.
