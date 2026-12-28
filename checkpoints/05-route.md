# 5. Which route wins?

**Status: proposed.** December 28, 2026. Patrick has not approved this page, so it binds nobody yet.

**When:** step 3, 128 short runs. **Needs Patrick:** **yes**: writes the final prediction before the run, and reads the result.

## Question

Which makes the better small decision model: an ordinary LLM turned into one, or an encoder trained directly?

**Why it comes before the next one:** Until this is known there is no winner to double-check.

## Prediction

The encoder gives 2 to 5 points more right answers on new sources. No difference that matters in confidence.

A draft by an AI agent. Patrick writes the final one before the run.

## Test

Encoder against decoder on the Ettin pair, 32 runs each. The other three choices are crossed with it, as in the [design](../plan/design.md). Repeat checkpoint 1 first.

**Weak spot it shows early:** Sources may disagree. In simulation, if the gap varies by about 8 points from source to source, the chance of claiming a true 3-point gap falls from 96% to 66%.

## Pass rule

The rules "A gap" and "No difference that matters" in the [design](../plan/design.md), word for word. *(plan)*

| Go on | Change | Stop |
|---|---|---|
| A clear gap, or clearly no gap that matters. Both are findings. | Inconclusive, or exams and other sources disagree: no route claim, and no extra runs to chase one. The other choices lead the paper. | Only if checkpoint 1, repeated, finds the same study published. |

**Change to the plan proposed here, not made:** **A.** Run step 3 one repeat at a time. After two of the four, look only at how much runs vary, with the route names hidden. It changes the order and adds no run.

## Result

Empty until run.

## Decision

Empty until run.

## Next

[Checkpoint 6](06-winner-holds.md), if this one says go on.
