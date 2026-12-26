# Teacher Targets and Temperature Scaling in a Small Decision Model

[Read the paper](paper.pdf) · [Reflowable text](generated/paper.md) · [Source breakdown](generated/sources.md) · [Fallback counts](generated/replay.md) · [Tino archive](https://github.com/BrandeisPatrick/tino/tree/989f4081f122525f251e92ca4d1afd0282949ba8)

**Tino working paper · December 2026**

**Does the teacher improve accuracy?** Across three Mac seeds, the equal mixture gained 18 correct answers on transfer-v4 in one run and lost 19 and 28 in the other two. Mean accuracy was 63.66% for labels alone and 62.39% for the mixture. The evidence establishes neither an advantage nor equivalence.

**What changes after scaling?** With raw student outputs, expected calibration error averaged 12.82% for labels and 4.51% for the mixture. After fitting one temperature per student, the means were 4.56% and 5.24%. The teacher itself used calibration labels. Low overall error also hid large differences by source. On deadline decisions, scaled confidence averaged about 70% under both objectives while accuracy averaged 39% and 25%.

**Would the 4B fallback help?** In a separate two-seed replay with a quarter teacher weight during training, accuracy rose from 63.81% to 72.38% on transfer-v4. Projected calls covered 64.01% of questions. The teacher alone scored 74.48%. On decision-v7 the replay gained only 0.07 percentage points. This analysis gives no estimate of latency or savings.

**What remains open?** The [proposed comparison](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/TAKEOVER_PROMPT.md#L125-L132) would freeze both gates and give equal weight to five suites held out of gate selection. The [suite inventory](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/docs/PHASE2.md#L100-L113) totals 3,293 questions across SemIf (252), Scienthoon (873), Binding (560), the public trio (348) and transfer-r3 (1,260). Student scores were already examined. The 4B comparison awaits separate approval. No model ran for this paper.

## Reading guide

| Pages | Question |
|---|---|
| 1–2 | What is a teacher target? How does the largest option probability differ from the API confidence field? |
| 3 | Does the raw calibration advantage survive the same temperature fitting procedure for both students? |
| 4 | Where can a small overall calibration error conceal unreliable confidence? |
| 5 | Which decisions would require a 4B call? What controls would identify the value of selecting them? |
| 6–7 | Which runs finished? What uncertainty did the original tests omit? How does this compare with prior work? |

## Evidence and limits

- [Aggregate evidence](generated/evidence.json) records run IDs, training revisions, temperatures, test metrics, source counts, paired estimates and fixed-policy counts. Values are proportions unless the field is a count, temperature, weight or loss. The JSON retains up to 12 decimal places. Tables calculate changes before rounding for display.
- [Input checksums](generated/checksums.json) give SHA-256 digests. Relative paths resolve from [Tino at 989f408](https://github.com/BrandeisPatrick/tino/tree/989f4081f122525f251e92ca4d1afd0282949ba8). Absolute URLs identify the exact public data files. Raw questions, answers, checkpoints and per-question predictions stay out of this repository.
- [Run comparisons](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/docs/seed_compare.json) use the same questions across seeds. The implemented sign flips and percentile intervals hold training runs fixed and ignore grouping. Holm adjusts the p-values. The [plan](https://github.com/BrandeisPatrick/tino/blob/989f4081f122525f251e92ca4d1afd0282949ba8/docs/PHASE2.md) named McNemar’s test and corrected intervals.
- The cloud results are separate descriptive means. All six completed runs have five prediction files each. Two cloud label runs used seed 1 with different initializations. A seed-2 label run collapsed. One Mac bfloat16 control is included in the audit inventory only. The paper omits its single-run replay from Table 3.
- The original run records supply aggregate scores. The [Mac label seed-0 test files](https://github.com/BrandeisPatrick/tino/commit/0f14a9247c9ce2b920a91a1646a4dadd160e6de7) were added after the original evaluation. All 12 principal transfer-v4 runs reproduce accuracy exactly and ECE to within 0.0001 percentage points from rounded logits. The secondary unsoftened pair gives 9.35% on replay versus 9.31% in the original records. The student calibration logits and post-filter counts are unavailable, preventing an independent temperature refit.
- The audit matches the training split hash recorded by the trainer and teacher to the benchmark manifest and checks teacher target coverage. It does not read the raw training texts or establish decontamination. All transfer-v4 test records reappear at the start of transfer-v9. Source overlap with gate development is separate from this exact file overlap.

## Build and verify

Run the commands in this directory. The supplied TeX figures and tables allow an offline PDF build. We used latexmk and pdfLaTeX with TeX Live 2025/dev, Palatino (mathpazo), Latin Modern, TikZ, booktabs, caption, microtype, geometry, hyperref, bookmark and AMS packages.

```sh
make
```

The [LaTeX source](paper.tex) includes the [paper body](body.tex), [references](references.tex) and generated exhibits. Python 3.12 with the standard library suffices to check the tables, vector plots, reflowable text and supplementary tables against the supplied evidence. Use `make exhibits` to regenerate these files after editing the sources.

```sh
make verify
```

### Verify against the archived predictions

This optional step uses Git, Python 3.12 and NumPy 2.3.5. Use an external directory for the pinned Tino checkout and a cache for 14 public dataset files. Only the initial clone and missing downloads need the network.

```sh
work=$(mktemp -d)
git clone --single-branch --branch claude/festive-fermat-g3ddqy https://github.com/BrandeisPatrick/tino.git "$work/tino"
git -C "$work/tino" checkout --detach 989f4081f122525f251e92ca4d1afd0282949ba8
python3 audit.py "$work/tino" "$work/data" --fetch
make audit TINO="$work/tino" CACHE="$work/data"
```

[The audit](audit.py) checks the 27 runs in the evidence inventory, checks nine further runs to replay all 39 archived accuracy tests, and verifies the 15 historical cascade rows against saved counts. It verifies checkpoint choices against development accuracy and reuses the recorded gate and blend values. It fits no models or temperatures and performs no policy search. The default action verifies the checked-in JSON. To regenerate it from the same frozen inputs, append `--write` to the Python command, then run `make exhibits`, `make verify` and `make`.

Codex agents prepared the paper. Separate agents reviewed successive drafts for methods, statistics, prior work, clarity and figure design. This working paper has not undergone external peer review.
