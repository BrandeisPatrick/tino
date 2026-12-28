# How to build Phase 3

**Status, December 28, 2026: a guide for work that is not approved yet. Nothing below has been started.** What and why is in [PHASE3.md](PHASE3.md). This file is how. Names of new files are suggestions. Lines marked *suggested* are not part of the plan the reviewers read; the choice is open until it is written here as decided.

## Before anything

1. Look in [START_HERE.md](../START_HERE.md) for Patrick's yes to step 1. Without it, stop.
2. Check whether Patrick agreed to replace the question wording. If not, keep the `kev-suites` wording for the usual 10 sources and say so in the paper. The varied 22 need human wording either way.
3. Run the five setup checks in [TAKEOVER_PROMPT.md](../TAKEOVER_PROMPT.md) ("Set up and check"). All passed on December 28.

## What exists and what has to change

| File | Use as it is | Change needed |
|---|---|---|
| `tino/format.py` | Rendering, question types, one row per question | Delimiters are Qwen tokens. Ettin's tokenizer lacks them; it has `[unused0]` onwards |
| `tino/data.py` | Batching by length, checksums | Reads only `kev-suites`. Needs the new files |
| `tino/metrics.py` | Accuracy per source, Brier, calibration error, one temperature | Balanced accuracy, guess levels and right-in-every-order are missing |
| `tino/distil.py` | Mixing teacher probabilities into the loss | Labels are matched by record number; the new data needs an id |
| `scripts/train_torch.py` | Loop, resume, records, collapse stop, checkpoint format | CPU and adapters only, Qwen layer names only. See task D |
| `scripts/cloud_queue.py` | Resumable job list | None |
| `scripts/seed_compare.py` | Paired tests over questions | The new claim rule needs its own script |

## Step 1: build and check here

No rented computer. Each task ends with a check. Do not start the next one until it passes.

### A. The question files

**Make** `scripts/build_phase3_data.py`. It reads [phase3_sources.json](phase3_sources.json), loads each source at its pinned version, and writes one JSON line per question in the `kev-suites` shape that `tino/format.py` already reads:

```json
{"state": {"text": "..."},
 "questions": {"q": {"type": "choice", "instructions": "...", "criteria": {"option key": "option text"}, "label": "option key", "src": "banking77"}},
 "_meta": {"id": "banking77/train/123", "source": "banking77", "doc": "the document id", "template": "file and name of the human template"}}
```

`type` is `choice`, `noul` (yes/no) or `score`. For `noul` the label is true or false; for `score` it is a position in the list of levels.

**Splits:** training pool, development, temperature, set-aside for guess levels, open test (8 × 625), locked test (8 × 625).

**Check:**
- 10, 22, 8 and 8 sources, with the promised counts. The build stops if one is short.
- No question has more than 20 options or more than 1,024 tokens in **any** model's tokenizer. Such questions are left out, never cut. Report how many per source.
- No exact and no 13-word match between training and either test.
- The commonest answer's share is written down for every source.
- The build run twice gives the same SHA-256 for every file.
- The locked test is in its own folder, and the loader refuses to open it without an explicit flag that leaves a line in a log.

Files with rows from sources without a usable licence are not committed and not uploaded. Commit the script, the manifest and the checksums.

### B. The question wording

Use templates written by people, cut by code and **never reworded, by you or any model**: PromptSource, Super-NaturalInstructions and FLAN, pinned in [phase3_sources.json](phase3_sources.json). Which source has which kind is in [data_provenance.md](review/data_provenance.md). LEDGAR, HelpSteer2, HelpSteer3 and CFPB have no human question sentence, so **Patrick writes one for each.**

**Check:** a table with every source, its template, the template's file, and the date of its last edit. A person reads three rendered questions per source.

### C. Teacher probabilities

Qwen3-4B-Instruct-2507, the model behind the existing labels, scores the options of every training question. The existing script is for the Mac; port the prompt to PyTorch.

**Check:** on 200 old questions, the port agrees with the saved `kev-suites` labels, apart from the compression used there (4 bit). Write down the size of the difference before using it.

### D. The models

Facts read from the installed code (`transformers` 5.20.2) and the model files on December 28:

| | Qwen3-0.6B | Ettin encoder 400M | Ettin decoder 400M |
|---|---|---|---|
| Attention layers | `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` | `attn.Wqkv` (one joint layer), `attn.Wo` | `attn.q_proj`, `k_proj`, `v_proj`, `attn.Wo` |
| Feed-forward layers | `mlp.gate_proj`, `up_proj`, `down_proj` | `mlp.Wi`, `mlp.Wo` | `mlp.Wi`, `mlp.Wo` |
| Weights file | safetensors | `pytorch_model.bin` only | `pytorch_model.bin` only |
| Reads | Left to right | Both directions | Left to right |

What this means:

- **Pass the attention mask.** The trainer now sends none. That is harmless when reading left to right with padding at the end, and wrong for an encoder, which would read the padding.
- **The adapters differ in size.** Rank 16 on every layer gives the encoder about 7.2 million adapter weights and the decoder about 8.1 million, because the encoder's three attention parts share one layer. *Suggested:* give the encoder three rank-16 adapters, one per part, so both sides match.
- `load_model` downloads only `*.safetensors`; Ettin needs `*.bin`.
- Two of every three Ettin layers see only nearby tokens. That is the same in both and needs no change, but the reading position matters more for it.

**Add:** full tuning, answer letters, the head on all three models, random option order in training, and a device setting. `tino/guard.py` stays as it is; a GPU needs its own memory check.

**Check:**
- Old configs still give the same first 20 steps as before the change.
- For the encoder, adding padding to a batch changes no score beyond rounding.
- For each of the eight model, tuning and answering pairs, 32 questions can be learned by heart.
- The same input gives the same answer alone, in a batch, and twice in a row.
- `--smoke` runs through for all eight.

### E. Scoring and the claim rule

**Make** `scripts/phase3_eval.py` (all scores in [PHASE3.md](PHASE3.md), per source, then every source counting the same) and `scripts/phase3_compare.py` (the claim rule, word for word).

**Check on made-up runs, before any real one:** with no gap planted, claims come out in at most 5% of 1,000 tries. With a 3-point gap, the share found is close to [`scripts/phase3_power.py`](../scripts/phase3_power.py). A model that always gives the same answer cannot win on consistency. A collapsed run is found and handled as the rule says.

### F. Baselines, without training

Untrained Qwen3 at 0.6B, 1.7B and 4B, read four ways, and the four published models, on the **open** test only. List which published models trained on a source of the locked test; read their cards, and write "not stated" where a maker says nothing.

**Check:** each published model first reproduces a number from its own card, or the gap is explained.

### G. Four practice runs

About 4 hours each on the cloud machine, one at a time, full pipeline at 4,200 questions. *Suggested:* Ettin encoder with an adapter, Ettin decoder with an adapter, Qwen3-0.6B with an adapter and head, Qwen3-0.6B with an adapter and letters. They show that the pipeline works. **No claim is made from them.**

**Check:** each beats the commonest answer on its own sources, and each run folder is complete ([TRACKING.md](TRACKING.md)).

**Then stop.** Report to Patrick: what was built, the checks, the guess levels, the baselines, and what step 2 needs.

## Steps 2 to 6: the runs

Each needs its own yes. Short = 4,200 questions, full = 15,576.

| Step | Runs | Made of |
|---|---|---|
| 2. Pilot | 64 short | Learning rates: 8 pairs × 3 rates × 2 data sets = 48. Starts: 3 × 4 on Qwen3 = 12. Reading position on the Ettin pair = 4 |
| 3. Two routes | 128 short | (Ettin encoder 8 + Ettin decoder 8 + Qwen3 16 recipes) × 4 |
| 4. Our recipe | 48 short, 46 full | Short: 3 fixes × 8 = 24, two other encoders × 4 = 8, the 150M pair × 8 = 16. Full: 13 per route = 26, starting recipe 10, the Ettin pair 5 each = 10 |
| 5. Bigger sizes | 6 full | 1.7B and 4B, 3 each |
| 6. Side study | 80 short | 4 training sets × 5 runs × (Qwen3 with head, Qwen3 writing, Ettin encoder, Ettin decoder) |

**Step 2 begins with a speed test on two cards.** If the projected cost passes the approved cap, stop and ask. After the pilot, rerun the power script with the measured spread. Step 3 starts only after 12 pilot runs without a collapse at the chosen settings.

**Search again for the same comparison** before step 3 and before submission. Read preprint 202612.0605 in full before step 3; only its abstract has been seen.

**Step 4, in this order:** choose on the open test, write our recipe's name and settings in the journal and commit, then open the locked test once.

### Names and records

- Run name: `p3-<step>-<model>-<adapter|full>-<gold|qt>-<u10|v22>-<head|letters>-d<draw>`, for example `p3-main-ettenc-adapter-gold-v22-head-d2`. `qt` is the quarter teacher.
- The draw number fixes the questions. Encoder and decoder runs with the same draw use the same questions.
- One folder per run in `runs/`, as before. Add the draw, the checksums of the data files, and the card used.
- Commit before a run and after it. On a rented machine the results must be on GitHub before it is shut down.
- Failed and collapsed runs stay in the record.

## Still open

Settle these in step 1, write the choice here with a reason, and do it before the pilot.

1. **How a draw is split over sources.** *Suggested:* the same number from every source, and the same shares of question types in both data sets as far as the sources allow. Only then is "10 or 22" about variety.
2. **The adapter on the encoder's joint layer** (task D).
3. **Which kinds of question the locked and open tests ask**, source by source, and which count as a trained kind.
4. **Which rows give human vote shares** for the confidence fix. GoEmotions and Measuring Hate Speech have several raters per comment.
5. **The compressed form of the untrained 32B.** The source file names one candidate.
6. **The four practice runs** (task G).

## Traps found so far

- `huggingface.co/api/.../refs/convert/parquet` gives 404 from the cloud machine. The same files load by the commit in the source file.
- `datasets-server.huggingface.co` is blocked there.
- TabFact and QuAC are long: about 92% of their questions fit 1,024 Qwen tokens. In HelpSteer3 only about 40% fit. The 17 other sources counted so far are at 97% or more. Not counted yet: CFPB, DICES, Amazon ESCI, Civil Comments, and the usual short ones.
- The public test splits of CommonsenseQA and MedMCQA have no answers.
- **The cloud machine's processor changes between days, and with it the speed.** With `amx_bf16` in `lscpu`, half precision (bf16) was about twice as fast as full precision (fp32). Without it, about five times slower. Look before choosing `dtype`, and keep one precision for both sides of a comparison.
- Seed 2 of the old label recipe collapses in 2 of 8 tries. Watch the first evaluation: a log-loss equal to guessing means collapse.
- `transfer-v9` contains all of `transfer-v4`, and both have been read many times. Do not use them for a new claim.
