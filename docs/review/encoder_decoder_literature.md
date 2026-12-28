# Encoders versus decoders for decision-like tasks

Checked 28 December 2026. "pp" = percentage points. "Derived" = my arithmetic from printed numbers. Papers are preprints unless a venue is named.

## Findings

**1. The three-arm comparison has been published once.** Alderete et al. (2610.33813, October 2026) trained the Ettin-400M encoder with a head, the Ettin-400M decoder with the same head design, and the same decoder answering in words. All used the same 29,095 rows, with 15 seeds, and were tested on other corpora (Table 2, full tuning):

| Arm | In domain | WildJailbreak | ToxicChat | OR-Bench wrongly flagged |
|---|---|---|---|---|
| Encoder + head | 84.6 | 69.6 | 82.4 | 27.1 |
| Decoder + head | 80.8 | 56.5 | 77.1 | 53.3 |
| Decoder in words | 81.3 | 57.7 | 77.8 | 45.7 |

Encoder over decoder in domain: +3.86 pp, interval 3.33 to 4.38. Out of domain: +13.1 and +5.3 pp (derived; no test seen). Head versus words in domain: 0.57 pp, interval -0.26 to 1.39.

**2. It leaves room.** It covers one binary task (prompt safety), one training corpus and one size. It gives no ECE or Brier score. Only the encoder's learning rate was searched. Pooling differed (mean versus last token). The words arm read 128 tokens, the heads 256. The authors name 17M to 1B as follow-up work.

**3. Elsewhere the out-of-domain direction is mixed.** Encoders lead in UltraBERT-JEV. In RELOAD, Ettin-400M beats Qwen3-0.6B in distribution (93.0 versus 86.1) but trails out of distribution (47.9 versus 52.6; Table 1). These pairs differ in pretraining, so neither isolates architecture.

## (a) Is there published evidence?

Yes, for one binary safety task. I found no study that trains on one domain, or a mix, and tests on the others across both architectures. I found none with all three arms on multi-option questions, or with calibration reported for all three out of domain. That is the defensible gap. "First encoder versus decoder test out of domain" is not.

## (b) Confounds a reviewer will raise

- **Pretraining.** Use Ettin pairs. Ettin's extra models, trained 50B more tokens on the opposite objective, partly separate objective from mask. On MNLI at 400M: encoder 91.3, decoder 88.2, encoder-from-decoder 87.6, decoder-from-encoder 89.4 (Table 9).
- **Tokens seen.** The 1B models saw about a third of the 2T tokens. Leave 1B out of size claims.
- **What each token can see.** A decoder reads the text before the options. Fix one order, read after all options, and treat option isolation the same way in both. RELOAD isolates options in both.
- **Local attention.** Two thirds of Ettin layers are local. In transformers 4.57.1 the encoder sees 64 tokens each side, the decoder 64 back only. No paper I read mentions this.
- **Pooling.** Stock heads differ: mean for the encoder, last token for the decoder. Use one rule for both and test the other once. Small Heads crosses pooling with attention direction.
- **Learning rate.** Give each arm an equal-size search on validation data. In 2610.33813, halving the decoder's LoRA rate added 1.67 pp, and tuning both rates removed the encoder's LoRA gap. 2507.00994 used six rates and five seeds per model.
- **LoRA or full tuning.** Use full tuning for all arms at these sizes. LoRA cost 2 to 3 pp untuned in 2610.33813, and 4.6 pp on Qwen3-0.6B in UltraBERT-JEV.
- **Words arm.** Score the allowed options and normalise, so it yields probabilities. Keep input length equal. Letter codes carry a prior: Small Heads' letter readout gained 9.8 pp on Belebele, and lost it when letters became symbols.
- **Forcing a decoder to look both ways** is not a fair encoder. It cost 5.4 to 11.8 pp on held-out sources (Small Heads).
- **Seeds.** Out-of-domain seed spread was 2 to 5 pp on accuracy and 9 to 19 pp on over-flagging. With a 3 pp spread and three seeds, only gaps near 7 pp are reliably detectable (derived, seeds unpaired). About 24 runs can show large effects, not equality.
- **Calibration.** Report Brier with ECE. In the label-budget study's shifted hallucination set, ModernBERT-large had lower ECE than Qwen3.5-2B (0.039 versus 0.139) but a worse Brier score (0.474 versus 0.391).

## (c) Which Ettin size on CPU?

No timing was run, so this is judgement.

- **32M** for pipeline checks and learning-rate searches.
- **150M** for the main CPU pass if a timed pilot fits the budget; otherwise **68M**. Body parameters, excluding embeddings, are about 4M, 13M, 43M, 111M and 344M for 17M to 400M (derived). So 150M costs roughly 2.6 times 68M per token.
- **400M** later on a GPU, because the closest study used it.

**Caveat:** Ettin decoders are base models. No instruct version exists, though pretraining included some instruction data. The words arm therefore needs fine-tuning, and it is not "a normal chat LLM". Untrained, both 400M models scored at chance in 2610.33813. To speak about standard LLMs, add an instruct model as a separate, unmatched reference.

## Ettin facts

All 12 main repositories exist and are tagged MIT. Weights are `pytorch_model.bin` only, float32. Context is 7,999 tokens, vocabulary 50,368. Encoders need transformers 4.48 or later, decoders 4.54 or later.

| Size | Layers | Hidden | Heads | File (MB) | MNLI enc / dec |
|---|---|---|---|---|---|
| 17M | 7 | 256 | 4 | 68 | 79.5 / 77.6 |
| 32M | 10 | 384 | 6 | 128 | 83.4 / 80.4 |
| 68M | 19 | 512 | 8 | 274 | 87.0 / 83.9 |
| 150M | 22 | 768 | 12 | 599 | 89.2 / 85.6 |
| 400M | 28 | 1024 | 16 | 1,584 | 91.3 / 88.2 |
| 1B | 28 | 1792 | 28 | 4,125 | 91.8 / 89.9 |

Ettin (ICLR 2026) compares both types on MNLI, MS MARCO retrieval and an average of generative tasks. MNLI is the best of up to 160 settings per model. No seeds, head design, unseen domains or calibration are reported.

## Not checked

- The label-budget paper's text (site returned 403); its numbers come from its repository.
- Which local window Ettin's decoder training used.
- RELOAD, Small Heads and Crivo were read in part. Searches can miss papers.

## Comparison table

| Paper | Held equal | Main result | Seeds | Limits |
|---|---|---|---|---|
| [2610.33813](https://arxiv.org/abs/2610.33813) | Ettin-400M pair, data, steps | See finding 1 | 15 | One binary task; decoder rate not searched |
| [RELOAD 2611.07736](https://arxiv.org/abs/2611.07736) | Data, epochs, recipe | Out of distribution: Ettin-400M 47.9, Ettin-1B 48.7, Qwen3-0.6B 52.6; Brier 0.714, 0.717, 0.642 | 3 | Different pretraining and heads; no words arm |
| [UltraBERT-JEV 2611.17867](https://arxiv.org/abs/2611.17867) | 13,000 rows, one epoch, own rate search | External: encoder 57.8 to 59.6, Qwen3-0.6B 56.1 | Several; count not seen | 380M versus 0.6B; no decoder head |
| [MADE 2604.15203](https://arxiv.org/abs/2604.15203) | Data; Ettin 400M and 1B | Macro F1, encoder head 0.51 / 0.53, decoder in words 0.44 / 0.47; ECE+ 0.59 / 0.56, 0.60 / 0.57 | Not stated | Later time period, same domain; no Ettin decoder head |
| [Small Heads 2611.15592](https://arxiv.org/abs/2611.15592) | Qwen3-0.6B, data, recipe | Five readouts 81.3 to 82.0 in domain | 1 | No encoder |
| Label budget (preprints 202612.0605) | Labels, tasks | Shifted hallucination PR-AUC: Qwen3.5-2B 0.890, ModernBERT-large 0.778 | 3 to 5 | Decoder far larger |
| [2507.00994](https://arxiv.org/abs/2507.00994) (ICLR 2026) | Architecture, data, size | Masked pretraining usually better | 5 | No unseen domains |
| [2611.40948](https://arxiv.org/abs/2611.40948) | 127M, 3B tokens | CommonsenseQA single pass: encoder 32.2, decoder 41.5 | 1 | Tiny pretraining |
| [2512.12677](https://arxiv.org/abs/2512.12677) | Decoder; head or words | Head at least as good on F1 | 4, head arm | Patents only; unequal LoRA ranks |
| [2309.08316](https://arxiv.org/abs/2309.08316) | DeBERTa-v3; head or words | Out of domain 72.3 versus 74.6 | Folds and seeds | No decoder pair |
