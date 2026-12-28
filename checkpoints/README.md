# Checkpoints

Nine questions that can change or end the paper, in the order they must be answered. **All nine are proposed, not approved.** Until Patrick approves them, [plan/design.md](../plan/design.md) rules alone.

| | Question | When | Patrick needed | Status |
|---|---|---|---|---|
| 1 | [Is the question still open?](01-question-open.md) | Reading | No | Proposed |
| 2 | [Can our test tell a good model from a bad one?](02-test-sharp.md) | Step 1 | No | Proposed |
| 3 | [Is the race fair?](03-race-fair.md) | Step 1 | No | Proposed |
| 4 | [Is luck small enough to see a winner?](04-luck-small.md) | Step 2 | **Yes** | Proposed |
| 5 | [Which route wins?](05-route.md) | Step 3 | **Yes** | Proposed |
| 6 | [Does the winner stay the winner?](06-winner-holds.md) | Step 4 | No | Proposed |
| 7 | [Does our recipe beat the plain one?](07-our-recipe.md) | Step 4, locked test | **Yes** | Proposed |
| 8 | [How far does it carry?](08-carry.md) | Steps 5 and 6 | No | Proposed |
| 9 | [Would a stranger reach the same claims?](09-stranger.md) | Before submission | **Yes** | Proposed |

"No" means that the plan's usual yes to each step is enough.

- **In a pass rule**, *(plan)* marks what the approved plan already says and *(new)* what these pages add. A new number was chosen by an AI agent and is Patrick's to change.
- **Three changes to the plan are proposed**, none made: A on [page 5](05-route.md), B on [page 7](07-our-recipe.md), C on [page 8](08-carry.md).
- **Where the percentages come from:** simulation with the run-to-run spread of Tino's finished runs (1.7 points) and wider ones, and saved answers. No model was run for them. The pages have not been reviewed by an independent reader.
- **On approval** the part from Question to Pass rule is locked in [plan/locks.json](../plan/locks.json). Result, Decision and Next are filled in after the run.

The model weights of finished runs are also written to this folder, as `checkpoints/<run id>/`. Git ignores them. **Never clear this folder as a whole.**
