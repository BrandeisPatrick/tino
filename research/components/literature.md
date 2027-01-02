# What remains open

**2027-01-02 • D01.** Targeted screen of primary papers and implementation code, extending the [previous review](../../docs/review/newest_work.md). Search combinations included Ettin, matched pretraining, decision model, multiple choice, LoRA, calibration and option order. The evidence supports a controlled test, not a claim of priority. A newly found equivalent study must be escalated even if the checklist misses it. A formal full-text clearance of original 01 remains open.

Compare actual training repeats, probabilities and option permutations. Different orderings of one prediction are not training repeats. “Matched” here checks both pretrained family and budget in addition to the downstream data. A looser definition could change the screen, especially for UltraBERT. These are screening notes, not replacements for the locked definitions. A dash means no comparable evidence identified in the checked material.

| Evidence | Matched routes | Varied tasks | ≥3 repeats | Confidence | Option order |
| --- | --- | --- | --- | --- | --- |
| [Ettin](https://arxiv.org/pdf/2507.11412), tables 1–4 | Yes | Several benchmarks | Unclear per cell | — | — |
| [Safety classification](https://arxiv.org/pdf/2610.33813), sections 3–4 | Yes | One safety task | 15 on main cells | — | — |
| [Masked vs causal pretraining](https://arxiv.org/pdf/2507.00994), fine-tuning protocol | Both read bidirectionally downstream | Yes | 5 | — | — |
| [UltraBERT-JEV](https://arxiv.org/html/2611.17867v1), §§3–4 | Different families | Yes | Several, count unclear | Encoder diagnostics | Encoder diagnostics |
| [Label budget](https://www.preprints.org/manuscript/202612.0605/v1), §§3–6 | Different families and sizes | Three binary tasks | 3–5 | Yes | Across-seed agreement only |
| [Self Decision Distillation](https://arxiv.org/pdf/2612.41022), table 1 and figure 5 | Decoder comparisons | Yes | 5 on non-game tasks | ECE | Initially correct subset |
| [Order sensitivity](https://arxiv.org/html/2611.31174v1), §§5–6 | No matched pair | Yes | 3 | Position correction | Yes |
| [Crivo](https://arxiv.org/pdf/2610.30970), controlled grid | Encoders | Yes | 3 at 32M | External calibration | Permutation probes |
| [MADE](https://arxiv.org/html/2604.15203v1), fine-tuning | Ettin, different output formats | One medical application | Unclear | Yes | — |

**Interpretation.** The safety study reports a 3.86-point advantage for the fully tuned encoder. Its encoder full-minus-LoRA gap changes from +2.06 to −0.37 points after rate selection. Match opportunities to tune each arm. The large December label-budget preprint is accessible in full HTML. It evaluates 2,387 training runs but uses different model families and binary labels. SDD already reports nearly identical out-of-domain choice scores for two decoder readouts (64.53 and 64.33). That difference alone does not establish equivalence. Tree attention as a remedy is prior work. The useful comparison joins matched pretraining with repeated training, varied tasks, unseen-source probability quality and correctness across orders.

## Implementation evidence

- Transformers v5.20.2 [encoder](https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/modernbert/modeling_modernbert.py) and [decoder](https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/modernbert_decoder/modeling_modernbert_decoder.py) use different attention projections. Both have a gated first feed-forward projection. [Microsoft LoRA](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py#L155-L218) blob 637865600fc9 shows independent grouped factors. The matched count is a replication control.
- [Kev's padding tests](https://github.com/jaredpalmer/kev/blob/87c385c7e2c4cf6e4464c9aab2ed3da198ab486b/tests/test_model.py#L89-L104) give a useful parity test for a future live model. [Label-budget scoring tests](https://github.com/sdivyamit/label-budget-bench/blob/13b3d99f8703c57d4cd118db7e8ec4d7f44e4d05/tests/test_eval.py#L31-L65) confirm the sum-of-squares convention. Public code was inspected only. No datasets, weights or third-party implementation were incorporated.

## Audience assessment

A focused calibration finding could fit a workshop, as illustrated by [UncertaiNLP 2026](https://aclanthology.org/2026.uncertainlp-main.41/). That [program](https://uncertainlp.github.io/2026/program) had lightning presentations and posters. [TrustNLP](https://trustnlpworkshop.github.io/2026/) had contributed talks. A workshop oral would need a clear practical lesson. No later workshop call or oral rubric is assumed. A conference paper needs a reproducible insight beyond existing studies such as [ACL's Brier analysis](https://aclanthology.org/2026.acl-long.2128/). The [ACL 2027 call](https://2027.aclweb.org/calls/main/) permits negative results but January 4 is infeasible. Conference oral selection is discretionary and unsupported at this stage.
