# Offline harness

The [pair contracts](../../tino/phase1_pair.py) and [scorer](../../tino/phase1_scores.py) have no dataset, loader, checkpoint or model entry point. Commands from the root with Python 3.12 and NumPy are listed in the [evidence index](../artifacts/INDEX.md). CPU only. All identifiers and logits in the tests are constructed. The separate public pin checker needs network access. The unit tests do not.

Validate the expected inventory independently of the predictions. Match by global item ID, frozen document group, option IDs and rendered fingerprints. Check full uncut lengths for every model and answer format, truncation, identical draws and per-option teacher probabilities. The trial order must be recorded. An unrelated label with the same vector length can otherwise appear valid.

Test score coverage, unplanned IDs, class coverage, source counts, changed content, missing permutations, nonfinite logits, ties and overlap. Reorder submissions, shift all logits, change source sizes, permute every canonical order for two to four options, and compare hand calculations with numerical fits. The raw stress failure is retained. No real time, device, baseline or performance estimate follows.

Before real use, the trusted builder must derive fingerprints from original records and independently freeze the permitted draw, splits, expected probes and corresponding predictions. Nothing here authenticates data before capture, checks pretrained exposure or implements blind evaluation. [Original implementation work](../../work/build.md) remains open.

The independent digest in [E06](metrics.md) catches post-freeze substitutions. Before live work, also bind predictions to the exact trained checkpoint, code version, tokenizer, split manifest and run ID. A valid draw alone cannot authenticate the producing model.
