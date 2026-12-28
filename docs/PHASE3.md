# Phase 3 (proposed): train in one domain, decide in another

**Status, December 28, 2026: proposed. Nothing here has run, and nothing runs before Patrick approves it.** Two independent AI critics backed the plan. The evidence behind it is in [docs/review/](review/README.md).

## Question

If a small decision model is trained in one domain, can its answers and its probabilities be trusted in another? Does that depend on the kind of model, or on mixing domains?

## Two papers

1. **February:** the main experiment below, alone, for a conference (UAI 2027) with a workshop version first (CAO at ICLR 2027).
2. **May:** the comparative review, written as a controlled comparison with the evidence review inside (TMLR). It adds 18 training methods, data variety, model size, and what is done after training. It cites the February paper and repeats none of its text, figures or results, as TMLR requires. TMLR and JAIR do not currently take pure surveys, and arXiv takes one only after a journal or conference has.

## Main experiment: 160 runs

| Part | Setting |
|---|---|
| Models | `ettin-encoder` and `ettin-decoder` at 150M and 400M with the same head; the two decoders answering in words; Qwen3-0.6B-Base with a head and in words. Eight in all |
| Training sets | Online comments (GoEmotions, Civil Comments), text evidence (MultiNLI without fiction, TabFact), customer service (BANKING77, MASSIVE, Amazon ESCI), or an equal mix |
| Size | 4,200 questions each, half choice with three options, half yes/no. The mix takes 1,400 from each |
| Repeats | Five, each with a new draw of questions |
| New domains, never trained on | Law (LEDGAR, CaseHOLD, UNFAIR-ToS), exams (ARC, MMLU, CommonsenseQA, StrategyQA), rules (ProofWriter, RuleTaker) |
| Same domain, new source | HateXplain, DICES; SNLI, QuAC; CLINC150. ContractNLI is a known kind of question in the text of a new domain |
| Scores | Accuracy and Brier, equal weight. One temperature per run, fitted at home only |
| Baselines | The untrained model at the best of four readings, its instruction-tuned version, a frozen model with a trained head, always the commonest answer |

### Four comparisons, eight tests

| Comparison | Claimed | Shown, not claimed |
|---|---|---|
| 1. Does one-domain training help or hurt elsewhere? | Qwen3-0.6B, both forms, against the untrained model; away and new domains | |
| 2. Does mixing help? | The mix against the average single domain; new domains | Against the best single domain (picked on development questions from all three domains); by kind of model |
| 3. Encoder or decoder, same head? | How the gap changes from home to away and new domains | The gap itself |
| 4. Head or words? | The two Ettin decoders and Qwen3-0.6B; away and new domains | |

Each is tested on accuracy and on Brier.

### Rules fixed before any run

- **A gap:** the 95% interval, corrected over the eight tests (Holm), is clear of zero, all five repeats agree in sign, and the sign survives dropping any one source.
- **No difference that matters:** the whole 90% interval lies within 2 points, or 0.02 Brier. Clear of zero and inside that range is "real but small".
- **Anything else is inconclusive.** Collapsed runs stay in; a second result leaves them out.
- Intervals come from differences between runs, with a t interval that also carries question noise.
- Learning rates (three per model) are picked on the average home development accuracy over all four training sets, never on the mix alone.
- **Room to move:** a new test source counts if Qwen3-4B, or a model trained on it, beats guessing by 10 points. For comparisons 2 to 4 a small model must also beat it by 5. Checked on questions kept out of the final score. In comparison 1, a source where every small model only guesses is reported as such and never counted as "no difference".
- Ettin and Qwen are never compared with each other. Mac and cloud runs are never averaged.
- Patrick writes the question, the predictions and the conclusions. The AI's part is disclosed.

In simulation, comparisons 2 and 4 find a true 2-point gap 7 to 9 times in 10 at Tino's run-to-run spread of 1.7 points. Comparisons 1 and 3 need 3 to 4 points. Comparison 3 is the newest part and may well end inconclusive. This is recomputed after the pilot.

### Exploratory, with no extra training

- New topic or new kind of question: on ContractNLI, ProofWriter and RuleTaker, the evidence-trained models against the other two.
- Whether disagreement between runs still warns of errors when the probabilities stop being trustworthy, against plain confidence.

## Order

1. Build and check on the cloud machine: encoders, answers in words, clean data, untrained scores, checks on saved answers.
2. Speed test and pilot on a rented GPU, about 134 short runs: collapse, how the head reads the text, learning rates, room to move.
3. The main experiment.
4. The 18 methods, data variety and finalists.
5. Sizes: 0.6B, 1.7B and 4B at one precision.

Each step ends with results and Patrick's yes.

## Stop

- The speed test projects more than the approved cap.
- No recipe avoids collapse, or fewer than two new domains have room to move.
- Someone publishes the same test first. Search again before step 3 and before submission.

## Data that may not be used

- `kev-suites` question wording was generated with an AI coding assistant whose model is not named, and six of its ten sources state no usable licence. The plan rebuilds the wording from templates written by people.
- Taken out of the varied set: procedural-typed-decisions (written with Claude), assay-synthetic, VitaminC, DynaSent, Aegis 2.0. Reasons in [data_provenance.md](review/data_provenance.md).
- Nothing Claude wrote may train a model.
