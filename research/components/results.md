# What the evidence supports

**2027-01-02 • local feasibility evidence.** [Attempts](../records/runs.jsonl) · [Artifacts and replay](../artifacts/INDEX.md) · [Historical evidence](../../docs/review/tino_recheck.md)

| Check | Observation | Limit |
| --- | --- | --- |
| Design | No confirmed duplicate in a targeted review. The contribution is narrow. | The original full-text clearance and owner prediction are open. |
| Implementation | Metadata matched all 27 distinct training revisions. The split encoder and decoder each have 8,114,176 adapter weights by shape. | Eleven training sources have unclear or missing rights statements. No examples, real encodings or weights were checked. |
| Evaluation | The analytic case reached T = 2 and Brier 0.375 from 0.420. A constructed outlier made the historical fit disagree with stable NLL. | The scorer rejects that case. A constant semantic answer can score 75% across orders in a 3-to-1 split. No claim about historical or future performance. |
| Measurement | With 8-point source heterogeneity, 384/1,000 population-null trials gave a direction versus 2/1,000 fixed-mean trials. | Synthetic single-contrast sensitivity. No real null calibration, gate 02 result or measured power. |

All 47 offline checks passed, including expected rejections. The implementation report, synthetic scores, single frozen diagnostic and offline capacity report reproduced byte-for-byte. This demonstrates that the controls detect particular failures. It does not clear the legacy method for research. No real pilot, model comparison, final opening, training or manuscript work took place.
