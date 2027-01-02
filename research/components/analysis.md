# Measurement feasibility

**M01–M02, synthetic only.** [Plan before the draw](../phases/phase-1/checkpoints/04-measurement.md) · [Implementation](../../scripts/phase1_measure.py) · [All counts and intervals](../artifacts/feasibility.json)

### Which sources does the answer cover?

The same eight-source decision rule was applied to two constructions. In one, the mean of the eight true gaps is fixed exactly. In the other, the eight vary around a population mean. A direction on a sampled set can be real **for that set** even when the population mean is zero. The latter column counts how often generalizing that direction could mislead.

Each cell has 1,000 trials. Entries count positive / negative directions. The remaining trials give no directional call.

| Mean gap, points | Source SD | Fixed mean for eight | Population mean |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 3 / 0 | 3 / 0 |
| 0 | 3 | 3 / 0 | 60 / 62 |
| 0 | 8 | 2 / 0 | 191 / 193 |
| +3 | 0 | 958 / 0 | 958 / 0 |
| +3 | 3 | 936 / 0 | 790 / 0 |
| +3 | 8 | 658 / 0 | 527 / 34 |

At source SD 8 and a population null, either direction occurred in **38.4%** of studies (95% Wilson interval 35.4–41.5%) versus **0.2%** (0.05–0.73%) for fixed eight with a null mean. With a +3 population mean there were 34 wrong-direction calls. Every scalar decision matched its vectorized counterpart. The zero-heterogeneity controls agree. Intervals describe Monte Carlo error only. All conditions share random draws and cannot be treated as independent replications.

The fixed procedure uses an assumed half-width of 1.895 points. This illustration includes a 15-test critical value but simulates a single contrast. It omits actual paired covariance, document clusters, collapses, metric dependence and source selection. Centering the eight deviations constrains their sum. The two columns answer different questions. Neither estimates the family's real false-win probability or validates an action at the halfway look. See [multitask variance components, §3](https://aclanthology.org/2025.ijcnlp-long.125.pdf) for why repeated training and new tasks are distinct sources of uncertainty.

**Recommendation.** Consider [proposal 7](../../plan/proposals.md) before measurement. Restrict the primary interpretation to the tested eight and show a separate source sensitivity analysis. A wider claim also needs a defensible target population and sampling plan. Do not apply the recommendation retroactively.

### Allocation and decision checks

The [fixture tests](../../tests/test_phase1_measurement.py) cover both signs, disagreement by repeat, group and omitted source, rejection of incomplete records, equality at boundaries, and changes when collapsed runs are included. Constructed intervals are provided inputs. Real intervals still need a frozen correction, paired document-level resampling, training repeats, and an explicit policy for missing pairs. A directional finding and equivalence can coexist. Pause on both, exact equivalence endpoints, a disputed threshold or a changed direction or verdict. A run exactly 20 points below its model/data home median is not a collapse. The legacy near-uniform development loss abort is a separate event.

The [workload ledger](../artifacts/feasibility.json) reconciles 320 short and 52 full jobs, 2,153,952 question presentations for one pass each before retries, scoring or practice. Four separate practices add 16,800. The pilot covers 48 learning-rate trials, 12 start trials and four pooling trials. A candidate start has four dedicated trials. Twelve clean repeats at the selected settings do not follow from that allocation. The pilot also lacks repeated Ettin cells. At the halfway look **32 of 64** jobs are Ettin, or 16 matched pairs. [Proposal 4](../../plan/proposals.md) must distinguish the all-model and Ettin denominators before applying a collapse count. The illustrative pooled spread function accepts synthetic anonymous values only. No real look was made. No means or gaps may be released at the actual look.
