# 4. Is luck small enough to see a winner?

**Status: approved.** Not started. Patrick, December 28, 2026: "Approve with A, B, C".

**When:** step 2, 64 short runs. **Needs Patrick:** **yes**: a yes to rent for step 2, and a second yes before the 128 runs of step 3.

## Question

How much does the same recipe vary between runs, and can the main study see a 3-point gap through that?

**Why it comes before the next one:** The next step is the biggest batch of runs. With too much luck it would end inconclusive.

## Prediction

The same recipe varies by about 1.7 points between runs on Qwen3, and by more on the Ettin decoder.

A draft by an AI agent. Patrick writes the final one before the run.

## Test

The speed test on two cards, then the pilot as planned. Rerun [phase3_power.py](../scripts/phase3_power.py) with the measured spread.

**Weak spot it shows early:** The pilot never repeats the same run on the Ettin pair, so it does not measure luck on the pair that decides the route. Change A covers that in step 3. And 12 clean runs in a row still happen 28% of the time when 1 run in 10 collapses.

## Pass rule

- 12 clean runs at the chosen settings, and a projected cost under the approved cap. *(plan)*
- A spread of 2.5 points or less. *(new)*
- The best learning rate is the middle one of the three, not at the edge. *(new)*

| Go on | Change | Stop |
|---|---|---|
| Ask Patrick for step 3. | A spread of 2.5 to 3.5: propose to use the side study's runs for two more repeats of the main study. At a spread of 3 this raises the chance of finding a 3-point gap from 54–71% to 68–88%. | No setting avoids collapse, or the cost passes the cap *(plan)*; the spread is over 3.5 *(new)*. |

## Result

Empty until run.

## Decision

Empty until run.

## Next

[Checkpoint 5](05-route.md), if this one says go on.
