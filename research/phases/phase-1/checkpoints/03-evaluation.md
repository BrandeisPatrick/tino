# CP3 • Evaluation

Original [02](../../../../checkpoints/02-test-sharp.md) and [03](../../../../checkpoints/03-race-fair.md), v1. Depends on checked identifiers and permutations. Expect a scalar temperature of 2 and summed Brier of 0.375 on the analytic synthetic example, against 0.42 raw. Require exact categorical controls, absolute error below 0.00001 for temperature and derived scores, and rejection of incomplete or leaked evidence. Pause on disagreement. No silent denominator changes.

One offline suite, up to four hours, no paid work. [Retry and review limits](../PLAN.md). No actual baseline, source-quality or practice verdict.

**E01 and E02.** The specified oracle agreed. An additional extreme-logit check triggered a hold on legacy temperature fitting. Diagnose using a stable log-likelihood calculation, retaining the disagreement. No historical change or live calibration.

**E03 result for review.** [Fourteen scoring tests](../../../../tests/test_phase1_scores.py) passed. The two extra controls in [metrics](../../../components/metrics.md) block live use of the legacy fitter and any claim based on a constant label. The independent check confirmed the synthetic discrepancy. Neither the historical record nor the locked rules were changed. The next available checks use only constructed summary values independent of that fit.

**E04 decision.** Two independent reviews and a separate goal check supported independent feasibility work only. Regressions now check the training and probe inventory, constant answers on a subset, and nearly tied logits. All 16 score tests and 13 implementation tests pass. Live calibration and the interpretation of consistency remain on hold. The successful oracle cannot offset E02.

**E05.** Independent calibration and evaluation ID inventories are now required as well. A same-size substitution fails. With no probes, full-draw first-position behavior remains visible and probe metrics are absent. The 30 tests passed and E04 arithmetic reproduced byte-for-byte.

**E06.** With the same IDs, changed content or a changed valid order now fails against a separately frozen plan digest. All 47 current checks pass and the oracle outputs are unchanged. Sampled choice sets still need a semantic class and eligible-option baseline policy.
