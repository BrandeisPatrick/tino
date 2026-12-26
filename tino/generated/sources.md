# Confidence and accuracy by source

Each row averages three Mac runs on the same transfer-v4 questions. Accuracy and confidence are percentages. Gaps are mean confidence minus accuracy in percentage points. Raw and scaled predictions have the same top choice.

## Labels

| Source | Items | Accuracy | Raw confidence | Raw gap | Scaled confidence | Scaled gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU | 116 | 40.80 | 67.75 | +26.95 | 51.98 | +11.17 |
| SciQ | 116 | 87.64 | 92.85 | +5.21 | 84.53 | -3.11 |
| Emotion | 116 | 53.45 | 68.91 | +15.46 | 50.00 | -3.45 |
| PAWS | 80 | 65.42 | 64.00 | -1.42 | 57.58 | -7.84 |
| QNLI | 80 | 80.42 | 85.56 | +5.14 | 74.99 | -5.42 |
| Offensive tweet | 80 | 81.25 | 88.37 | +7.12 | 79.28 | -1.97 |
| Authorization | 40 | 74.17 | 85.92 | +11.75 | 76.55 | +2.39 |
| Deadline | 40 | 39.17 | 81.15 | +41.98 | 69.94 | +30.77 |
| Combination | 32 | 50.00 | 56.57 | +6.57 | 53.50 | +3.50 |
| Negation | 32 | 54.17 | 63.50 | +9.33 | 57.30 | +3.14 |
| Exception | 32 | 46.88 | 58.82 | +11.95 | 54.68 | +7.80 |

## Mixed targets

| Source | Items | Accuracy | Raw confidence | Raw gap | Scaled confidence | Scaled gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU | 116 | 41.38 | 44.66 | +3.28 | 47.43 | +6.05 |
| SciQ | 116 | 87.64 | 77.95 | -9.69 | 81.42 | -6.22 |
| Emotion | 116 | 52.87 | 43.99 | -8.88 | 47.70 | -5.18 |
| PAWS | 80 | 60.00 | 54.57 | -5.43 | 55.23 | -4.77 |
| QNLI | 80 | 79.58 | 78.17 | -1.41 | 80.43 | +0.85 |
| Offensive tweet | 80 | 80.42 | 72.81 | -7.61 | 75.15 | -5.27 |
| Authorization | 40 | 55.00 | 87.81 | +32.81 | 89.59 | +34.59 |
| Deadline | 40 | 25.00 | 66.01 | +41.01 | 69.86 | +44.86 |
| Combination | 32 | 58.33 | 61.28 | +2.94 | 62.88 | +4.55 |
| Negation | 32 | 62.50 | 64.40 | +1.90 | 66.16 | +3.66 |
| Exception | 32 | 59.38 | 62.54 | +3.16 | 64.07 | +4.70 |

## Aggregation by run

The absolute source gap gives each source weight proportional to its question count. Take the absolute value of each source’s signed gap **within a run**, then average over sources with those weights, then over runs. Opposite signs across runs can cancel in the first two tables, so taking absolute values in those tables gives a different result. The last column gives the signed deadline gap after scaling. All values are percentage points.

| Setting | Seed | Raw absolute | Scaled absolute | Scaled deadline |
| --- | ---: | ---: | ---: | ---: |
| Mac, labels | 0 | 14.87 | 8.76 | 63.39 |
| Mac, labels | 1 | 12.34 | 6.19 | 7.95 |
| Mac, labels | 2 | 11.80 | 7.35 | 20.98 |
| Mac, labels | **Mean** | **13.00** | **7.43** | **30.77** |
| Mac, mixed | 0 | 9.76 | 9.69 | 44.83 |
| Mac, mixed | 1 | 10.91 | 10.25 | 40.10 |
| Mac, mixed | 2 | 9.63 | 8.48 | 49.65 |
| Mac, mixed | **Mean** | **10.10** | **9.47** | **44.86** |

[Back to the paper](paper.md)
