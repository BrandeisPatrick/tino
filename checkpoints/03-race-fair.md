# 3. Is the race fair?

**Status: proposed.** December 28, 2026. Patrick has not approved this page, so it binds nobody yet.

**When:** step 1, tasks D and G, with the four practice runs. **Needs Patrick:** no, unless it fails.

## Question

Do both routes get the same chance, so that a gap means the route and not our set-up?

**Why it comes before the next one:** A slip in the set-up looks exactly like a win. In arXiv 2610.33813 one learning rate setting moved a score by 1.7 points, more than half of the 3-point gap we look for.

## Prediction

Both twins learn. The encoder is slightly ahead on MultiNLI, as its makers report (91.3 against 88.2).

A draft by an AI agent. Patrick writes the final one before the run.

## Test

The checks of task D for all eight ways of training, adapters of equal size on both sides, then the four practice runs.

**Weak spot it shows early:** Tino's trainer was written for decoders. As it stands, an encoder would read the blank padding, and the same adapter rank gives it 7.2 million weights against 8.1.

## Pass rule

- All checks of task D pass: 32 questions learned by heart, padding changes nothing, same input same answer. *(plan)*
- Adapters of equal size. *(new)*
- Each practice run beats the commonest answer on its own sources *(plan)* by 5 points *(new)*.
- If the decoder leads by more than 5 points on MultiNLI, look for a mistake first. *(new)*

| Go on | Change | Stop |
|---|---|---|
| Ask Patrick for step 2. | Fix the set-up and repeat the practice run. | One route cannot be trained fairly. Then there is no route comparison, and Patrick decides what the paper is. |

## Result

Empty until run.

## Decision

Empty until run.

## Next

[Checkpoint 4](04-luck-small.md), if this one says go on.
