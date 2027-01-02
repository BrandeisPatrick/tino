# Evidence index

- [Manifest v2](../../plan/sources.json) and [locks](../../plan/locks.json) are input metadata.
- [Public build notes](../../work/build.md) describe future tasks. [Historical data card](../../work/data_card.md) and [existing artifact locations](../../work/data.md) describe previous work. Access to archived materials does not authorize using them in a new experiment.
- [Design evidence](../components/literature.md) includes public source and code revisions. [Readiness attempts](../records/runs.jsonl) are distinct from the historical [training log](../../log/runs.md).
- [I01](implementation.json) uses the [public metadata snapshot](public-pins.json). From repository root run `python3 -B -m scripts.phase1_check` and `python3 -B -m unittest discover -s tests -p 'test_phase1_*.py'`. The tests are offline. The optional public network request is separate. Python 3.12.14 and NumPy 2.3.5 were used.
- [E01–E03](scoring.json) come from `python3 -B -m scripts.phase1_oracle`. A reported disagreement is a preserved synthetic failure. See [the arithmetic](../components/metrics.md).
- [I03](pair-files.json) was recorded separately via `python3 -B -m scripts.phase1_public_metadata --pair-file-metadata`. Network request for public file trees and tokenizer settings only. The reported binary identifiers and sizes are Hub declarations, not local file verification.
