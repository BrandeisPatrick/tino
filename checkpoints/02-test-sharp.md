# 2. Can our test tell a good model from a bad one?

**Status: proposed.** December 28, 2026. Patrick has not approved this page, so it binds nobody yet.

**When:** step 1, tasks A, E and F of the [build guide](../work/build.md). **Needs Patrick:** no, unless it fails.

## Question

Would our open test and our claim rule find a real difference, and only a real one?

**Why it comes before the next one:** A comparison scored by a blunt test says nothing, however many runs it has.

## Prediction

Untrained Qwen3-4B beats untrained 0.6B by 5 points or more. Two of the eight open sources are doubtful: SciQ is nearly too easy, TweetEval nearly too hard.

A draft by an AI agent. Patrick writes the final one before the run.

## Test

Score models we already know are better or worse. Run the claim rule on 1,000 made-up studies, some with a planted gap. Look for questions shared between training and tests.

**Weak spot it shows early:** Every source counts the same, but some cannot move. In saved answers the plain adapter got 88% on SciQ. On TweetEval its three runs scored 57, 57 and 69 with both answers counted equally, where guessing gives 50.

## Pass rule

- The 4B leads the 0.6B by 5 points. *(new)*
- At least 6 of the 8 open sources have room: some model beats the commonest answer by 5 points, and none passes 95%. *(new; the 5 points are the plan's)*
- At most 5% false wins, and no shared questions. *(plan)*

| Go on | Change | Stop |
|---|---|---|
| Freeze the test. | A source fails: propose a swap to Patrick before any training run. | Fewer than 6 usable sources after one round of swaps. |

## Result

Empty until run.

## Decision

Empty until run.

## Next

[Checkpoint 3](03-race-fair.md), if this one says go on.
