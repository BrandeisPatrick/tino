# 8. How far does it carry?

**Status: approved.** Not started. Patrick, December 28, 2026: "Approve with A, B, C".

**When:** steps 5 and 6, 6 full and 80 short runs. **Needs Patrick:** no, beyond the usual yes to each step.

## Question

Does our recipe still win on bigger models, and does training on one category help on others?

**Why it comes before the next one:** It sets the limits of every claim in the paper.

## Prediction

Size helps more than any recipe. Training on one category helps at home and little elsewhere.

A draft by an AI agent. Patrick writes the final one before the run.

## Test

Train our LLM recipe and the starting recipe at 1.7B, three runs each. Train on one category and test on the others, next to ordinary LLMs, as in the side study of the [design](../plan/design.md).

**Weak spot it shows early:** Three pairs of runs are few, so this can show that our recipe still leads at 1.7B, not by how much.

## Pass rule

- Size: our recipe leads the starting recipe in all three pairs of runs. *(new)*
- Category: the plan's claim rule *(plan)*, and the trained model beats itself untrained by at least 3 points away from home *(new)*.

| Go on | Change | Stop |
|---|---|---|
| Claim it. | Report it as a limit: trust the model only on topics it was trained on. | Runs are slow: the side study is cut first, then the bigger size. *(plan)* |

**In the plan since version 2:** change **C**. The starting recipe is trained beside ours at 1.7B, and 4B is left out. Version 1 trained only our recipe, so it could not say whether ours still wins on a bigger model.

## Result

Empty until run.

## Decision

Empty until run.

## Next

[Checkpoint 9](09-stranger.md), if this one says go on.
