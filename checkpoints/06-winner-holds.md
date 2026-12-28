# 6. Does the winner stay the winner?

**Status: proposed.** December 28, 2026. Patrick has not approved this page, so it binds nobody yet.

**When:** step 4, 10 full runs of the Ettin pair and 16 short runs of the 150M pair. **Needs Patrick:** no.

## Question

Does the answer of checkpoint 5 hold with more training data, and at another size?

**Why it comes before the next one:** Our recipe should be built on a result that holds at its own data size.

## Prediction

Same winner, smaller gap. In arXiv 2610.33813 the encoder's lead shrank from 7.4 to 3.9 points as the data grew.

A draft by an AI agent. Patrick writes the final one before the run.

## Test

The same pair with 15,576 questions, five runs each. The 150M pair with 4,200 questions, eight runs each.

**Weak spot it shows early:** Step 3 trains on 4,200 questions and the final models on 15,576. In Tino's earlier runs, full tuning led the adapter on the small set and not on the full one.

## Pass rule

The same direction in both. *(new)*

| Go on | Change | Stop |
|---|---|---|
| Claim the route for both data sizes and both model sizes. | One flips: claim the route only where it held. One flip is not proof. If the true gap is 1 point, luck flips the full-size pair 20 to 27% of the time. | Nothing here ends the paper. It can only narrow the claim. |

## Result

Empty until run.

## Decision

Empty until run.

## Next

[Checkpoint 7](07-our-recipe.md), if this one says go on.
