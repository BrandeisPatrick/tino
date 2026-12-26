# Exploratory 4B fallback

These are counts from existing saved predictions at each run’s recorded settings. The teacher weight in training and the log probability weight at inference are distinct. The gate compares the student’s largest scaled probability with the threshold. Below it the teacher contributes if it can score every option. Calls count those eligible decisions. Alone and gated count correct choices.

## transfer-v4

The teacher alone got 569 of 764 eligible questions right out of 764 total questions.

| Size, training weight | Seed | Inference weight | Gate | Alone | Gated | Calls | Calls (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B, 0.25 | 0 | 0.35 | 0.75 | 497 | 552 | 497 | 65.05 |
| 0.6B, 0.25 | 1 | 0.35 | 0.70 | 478 | 554 | 481 | 62.96 |
| 0.6B, 0.50 | 0 | 0.40 | 0.85 | 486 | 557 | 599 | 78.40 |
| 0.6B, 0.50 | 1 | 0.50 | 0.75 | 478 | 554 | 535 | 70.03 |
| 0.6B, 0.50 | 2 | 0.50 | 0.85 | 466 | 554 | 584 | 76.44 |
| 1.7B, 0 | 0 | 0.45 | 0.75 | 500 | 541 | 445 | 58.25 |
| 1.7B, 0 | 1 | 0.40 | 0.75 | 511 | 559 | 409 | 53.53 |
| 1.7B, 0 | 2 | 0.35 | 0.75 | 526 | 557 | 391 | 51.18 |
| 1.7B, 0.50 | 0 | 0.40 | 0.80 | 512 | 543 | 443 | 57.98 |
| 1.7B, 0.50 | 1 | 0.45 | 0.80 | 512 | 553 | 436 | 57.07 |

## decision-v7

The teacher alone got 1026 of 1324 eligible questions right out of 1440 total questions.

| Size, training weight | Seed | Inference weight | Gate | Alone | Gated | Calls | Calls (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B, 0.25 | 0 | 0.35 | 0.75 | 1198 | 1201 | 368 | 25.56 |
| 0.6B, 0.25 | 1 | 0.35 | 0.70 | 1182 | 1181 | 343 | 23.82 |
| 0.6B, 0.50 | 0 | 0.40 | 0.85 | 1164 | 1138 | 581 | 40.35 |
| 0.6B, 0.50 | 1 | 0.50 | 0.75 | 1181 | 1159 | 433 | 30.07 |
| 0.6B, 0.50 | 2 | 0.50 | 0.85 | 1153 | 1137 | 543 | 37.71 |
| 1.7B, 0 | 0 | 0.45 | 0.75 | 1217 | 1214 | 320 | 22.22 |
| 1.7B, 0 | 1 | 0.40 | 0.75 | 1204 | 1203 | 343 | 23.82 |
| 1.7B, 0 | 2 | 0.35 | 0.75 | 1213 | 1214 | 349 | 24.24 |
| 1.7B, 0.50 | 0 | 0.40 | 0.80 | 1196 | 1176 | 446 | 30.97 |
| 1.7B, 0.50 | 1 | 0.45 | 0.80 | 1204 | 1176 | 419 | 29.10 |

[Back to the paper](paper.md) · [Run IDs and aggregate counts](evidence.json)
