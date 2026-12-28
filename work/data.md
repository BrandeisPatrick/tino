# Data list: every dataset, model and result, and where it lives

Checked December 28, 2026. SHA-256 unless it says commit. "Hub" is the Hugging Face Hub.

**Nothing is left only on a temporary machine.**

## In one place only

| What | Only copy | Size | Do |
|---|---|---|---|
| Weights of 58 older runs, all 1.7B models among them | Patrick's Mac | 15.3 GB, no checksums recorded | Patrick decides whether to upload. If they are lost, no result is lost: their predictions are in `runs/`. Only scoring them again needs the weights |

## Made by this project, public

| What | Where | Size | Version or checksum |
|---|---|---|---|
| Every finished run: settings, logs, scores | [`runs/`](../runs/INDEX.md), in git | 21 MB | the commit |
| Every prediction, 457 files | `runs/<id>/predictions/`, in git | 10.3 MB | the commit |
| Collected results | [docs/results.json](../docs/results.json) | 204 kB | `cfab983e5d0dd103…` |
| Seed and cloud comparisons | [seed_compare.json](../docs/seed_compare.json), [cloud_compare.json](../docs/cloud_compare.json) | 26 kB, 5 kB | `e6d3f1d53ded4733…`, `28e68d0a8aace22d…` |
| Later analysis | [docs/insights/](../docs/insights/README.md) | 194 kB | the commit |
| Evidence: 119 papers, closest studies, 89 data sets | [papers.json](../docs/review/papers.json), [closest_studies.json](../docs/review/closest_studies.json), [data_check.json](../docs/review/data_check.json) | 332 kB, 22 kB, 34 kB | `36eb1534dd7ab902…`, `d6aff17944da505e…`, `b95edbe78e41d4ff…` |
| Teacher labels: probabilities from Qwen3 at 1.7B, 4B and 8B | Hub dataset `BrandeisPatrick/tino-teacher-labels` | 11.3 MB | commit `e3b9803b`; the runs pin `31e5bfd7` or their own |
| `tino-finetuned` | Hub model `BrandeisPatrick/tino-finetuned` | 2,075 MB | `83922a79cdcf10c3ddcceae657af3a29267333729392e74dcac4d39371d7858d` |
| `tino-adapter` | `BrandeisPatrick/tino-adapter` | 42.5 MB | `7e78759be41881b7fa5278eed7f18697aa81b30ba9452d0fff54e63dfac3cfcb` |
| `tino-distil` | `BrandeisPatrick/tino-distil` | 42.5 MB | `b2d959a07ce34073d8be4a5e5f5806d37178c26491089ae45b84e6679fa7bd36` |
| `tino-adapter-post` | `BrandeisPatrick/tino-adapter-post` | 42.5 MB | `b514ec646e2dd67cb581be4aaaadaa396f414061db766a8a2c9af2b438969d5d` |
| `tino-distil-a1` | `BrandeisPatrick/tino-distil-a1` | 42.5 MB | `8b14e79c6f1b1cf927258ff947dcfa01a33fe5d0511ebf9c516e5020b95e1aea` |

Model checksums are of `model.safetensors`. [docs/MODELS.md](../docs/MODELS.md) has their scores and pinned commits.

## Made by this project, private

| What | Where | Size | Version |
|---|---|---|---|
| The six cloud models of December 23 to 25, with their run records | Hub model `BrandeisPatrick/tino-cloud-runs`, one folder per run | 325 MB, 42.5 MB for each `model.safetensors` | commit `ba58d6fb`; all six checksums match [README.md](README.md#the-six-cloud-models) |
| **Hand-over data set:** questions, predictions, runs, scores, papers, sources and models in eight tidy tables | Hub dataset `BrandeisPatrick/tino-handover`. [Data card](data_card.md); built by [`scripts/build_handover.py`](../scripts/build_handover.py) | 22.5 MB, 11 files | commit `288ecef7`; checksums of the tables in its `manifest.json` |
| Money limits, cost estimate, full review reports | Hub dataset `BrandeisPatrick/tino-private` | 187 kB, 31 files | commit `70c14d63` |

Private files go there and nowhere else. There is no second, private code repository.

## Made by others, public

Not copied by us. Load each at its pinned commit.

| What | Where | Size | Pin |
|---|---|---|---|
| Questions behind all finished runs | Hub dataset `jaredpalmer/kev-suites` | 295 MB | `cc4bac80`; each file is checked against its own list of checksums on load |
| Phase 3 data: 44 sources (10 usual, 22 varied, 8 open test, 8 locked test, some in two groups) | [plan/sources.json](../plan/sources.json) | Not measured | A commit for each |
| Phase 3 models: 17, and three collections of question templates | [plan/sources.json](../plan/sources.json) | Not measured | A commit for each |

## Does not exist yet

- **The Phase 3 question sets.** They are built from the sources above in step 1, which has not started. Some sources must not be handed out again; the notes in [plan/sources.json](../plan/sources.json) say which.
- **Teacher probabilities for the new wording,** also step 1.

## Gone

- The raw calibration scores of the older models were never saved, so their temperatures cannot be fitted again without the weights.
