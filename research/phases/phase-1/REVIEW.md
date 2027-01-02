# Phase 1 review • 2027-01-02

**Refine before Phase 2.** The controlled comparison is worth pursuing. The local feasibility review is complete. All [nine formal gates](../../../checkpoints/README.md) remain unstarted and the [twelve proposed changes](../../../plan/proposals.md) remain proposals.

[Project](https://github.com/BrandeisPatrick/tino) · [Draft](https://github.com/BrandeisPatrick/tino/tree/codex/tino-phase1-readiness) · [Private historical handover](https://huggingface.co/datasets/BrandeisPatrick/tino-handover) · [Results](../../components/results.md) · [Attempts](../../records/runs.jsonl)

The [goal](../../../plan/GOAL.md) is to compare matched small encoders and converted decoders and determine if a better recipe improves accuracy while preserving probability quality and consistency. Use the 400M Ettin pair with identical downstream opportunities. Qwen3-0.6B is a separate comparator. Cross adapters versus full tuning, gold versus quarter teacher, and 10 versus 22 sources. Compare head and letters only on Qwen. Measure on new sources with one final opening. The new data have not been built.

| Local checkpoint | What it established |
| --- | --- |
| [CP1 Design](checkpoints/01-design.md) | No duplicate confirmed. Distinction comes from measuring the matched routes across varied tasks, repeated training, calibrated confidence and answer order together. |
| [CP2 Implementation](checkpoints/02-implementation.md) | Split Q/K/V closes a 917,504-weight mismatch on paper. All 27 training revisions matched, 20 candidate template files traced. Eligibility and actual wiring remain open. |
| [CP3 Evaluation](checkpoints/03-evaluation.md) | Hand arithmetic reproduced. Historical clipping can distort temperature. Constant labels can look consistent. Hold live calibration and consistency claims. |
| [CP4 Measurement](checkpoints/04-measurement.md) | Directional results do not safely extend to a wider population under source heterogeneity in the constructed example. A practical diagnostic is specified, with no model execution. |

### Decisions before proceeding

1. Reconfirm the original goal and provisional design. Review original 01 before any formal step. Keep the duplication, collapse and cost stops. No training decision is needed to review the design.
2. Before 02–03, clarify sequencing. The [build guide](../../../work/build.md) puts D before E/F, but gate 02 needs E/F and gate 03 assesses D/G. Recommended interpretation is to preserve task order and decide the gates in numerical order. Resolve this before training. Also settle eligibility, four owner-written prompts, independent splits, stable calibration and semantic baselines. Define the scope of the source claim and reconcile 1,000 mixed simulations versus 1,000 null studies with correction over 15 tests.
3. Before 04–05, define how 12 clean selected-setting repeats are obtained. A spread of 2.5 sits in overlapping rows. Over 3.5 stops. At the blind look 32 of 64 runs are Ettin. Never inspect means or gaps there. Leave the proposed denominator and extra runs undecided.
4. Before 06–09, settle the starting recipe, non-loss and equivalence wording, size and side-study claims and the one-opening conflict. Keep the existing two-point open-test gate, owner authorization, descriptive full-size locked replication and no 4B training. No locked-test retries or changes. Gate 08 still needs separate permission. Require exact reconstruction and owner-led conclusions before any submission.

The [minimum proposed diagnostic](../../components/training.md) would use PyTorch and Transformers for two sequential gold-only runs with rank-16 adapters and identical decision heads on the same 32 eligible training items. It requires separate authorization and original prerequisites. Require memorization, unchanged repeated and padded answers, valid gradients and matched inputs. The proposed work bound is 640 optimizer steps combined. Results would concern wiring only. No evidence yet on peak memory, runtime or winning route.

[Venue assessment](../../components/literature.md#audience-assessment) remains conditional. A focused workshop paper needs a measured lesson. A workshop oral needs a clear practical consequence. A conference paper needs a reproducible general insight, with adequate precision even for a null result. No conference oral case is supported yet.

The [47 offline checks](../../components/results.md) include expected failures. Deterministic replay matched the saved outputs. No external spend, paid allocation or research inference. The 372 rental workloads and existing cascade remain on hold. The historical calibration manuscript remains separate.
