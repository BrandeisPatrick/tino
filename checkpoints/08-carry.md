# 8. How far does it carry?

**Status: proposed.** December 28, 2026. Patrick has not approved this page, so it binds nobody yet.

**When:** steps 5 and 6, 6 full and 80 short runs. **Needs Patrick:** no, beyond the usual yes to each step.

## Question

Does our recipe still win on bigger models, and does training on one category help on others?

**Why it comes before the next one:** It sets the limits of every claim in the paper.

## Prediction

Size helps more than any recipe. Training on one category helps at home and little elsewhere.

A draft by an AI agent. Patrick writes the final one before the run.

## Test

Train at 1.7B and 4B. Train on one category and test on the others, next to ordinary LLMs, as in the side study of the [design](../plan/design.md).

**Weak spot it shows early:** The plan trains only our recipe at the bigger sizes. With no plain recipe beside it, we could say that size helps, not that our recipe still wins there.

## Pass rule

- Size: all three runs agree. *(new)*
- Category: the plan's claim rule *(plan)*, and the trained model beats itself untrained by at least 3 points away from home *(new)*.

| Go on | Change | Stop |
|---|---|---|
| Claim it. | Report it as a limit: trust the model only on topics it was trained on. | Runs are slow: the side study is cut first, then the bigger sizes. *(plan)* |

**Change to the plan proposed here, not made:** **C.** At 1.7B, train three runs of our LLM recipe and three of the plain recipe, and leave out 4B. It needs less computing, and we lose the 4B result.

## Result

Empty until run.

## Decision

Empty until run.

## Next

[Checkpoint 9](09-stranger.md), if this one says go on.
