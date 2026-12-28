# Checkpoints

Nine questions that can change or end the paper, in the order they must be answered. **All nine are approved and none has started.** Patrick, December 28, 2026: "Approve with A, B, C". A start needs a new word from Patrick. **The approval is provisional:** Patrick reviews it again, see [HANDOFF.md](../HANDOFF.md).

| | Question | When | Patrick needed | Status |
|---|---|---|---|---|
| 1 | [Is the question still open?](01-question-open.md) | Reading | No | Approved, not started |
| 2 | [Can our test tell a good model from a bad one?](02-test-sharp.md) | Step 1 | No | Approved, not started |
| 3 | [Is the race fair?](03-race-fair.md) | Step 1 | No | Approved, not started |
| 4 | [Is luck small enough to see a winner?](04-luck-small.md) | Step 2 | **Yes** | Approved, not started |
| 5 | [Which route wins?](05-route.md) | Step 3 | **Yes** | Approved, not started |
| 6 | [Does the winner stay the winner?](06-winner-holds.md) | Step 4 | No | Approved, not started |
| 7 | [Does our recipe beat the plain one?](07-our-recipe.md) | Step 4, locked test | **Yes** | Approved, not started |
| 8 | [How far does it carry?](08-carry.md) | Steps 5 and 6 | No | Approved, not started |
| 9 | [Would a stranger reach the same claims?](09-stranger.md) | Before submission | **Yes** | Approved, not started |

"No" means that the plan's usual yes to each step is enough.

- **In a pass rule**, *(plan)* marks what the design already said and *(new)* what these pages added. The new numbers were chosen by an AI agent and approved by Patrick with the pages.
- **Three changes to the plan came with them** and are in [version 2](../plan/design.md): A ([page 5](05-route.md)), B ([page 7](07-our-recipe.md)), C ([page 8](08-carry.md)).
- **Two fresh reviewers read these pages** on December 28 and want fixes before the runs: [plan/proposals.md](../plan/proposals.md). They wait for Patrick.
- **Where the percentages come from:** simulation ([phase3_power.py](../scripts/phase3_power.py), [phase3_checkpoint_sims.py](../scripts/phase3_checkpoint_sims.py)) with the run-to-run spread of Tino's finished runs (1.7 points) and wider ones, and saved answers. No model was run for them.
- **The part from Question to Pass rule is locked** in [plan/locks.json](../plan/locks.json). Result, Decision and Next are filled in after the run. Patrick's final prediction goes in as a new version.

## Words used

- **Tino:** this project. **Decision model:** picks among given options and says how sure it is, in one pass, without writing.
- **Decoder:** an ordinary LLM, built to write. **Encoder:** built to read; it sees the whole text at once. **Ettin:** a family of open models with a matched encoder and decoder.
- **Decision head, letters:** two ways to answer. A small scoring part on top of the model, or the model's own probability for each option's letter.
- **Adapter:** a small set of trained weights on a frozen model. **Spread:** how much runs of the same recipe differ (standard deviation, in percentage points).
- **Brier:** a score for how good the probabilities are; lower is better. **Open test:** used to choose. **Locked test:** opened once.

The model weights of finished runs are also written to this folder, as `checkpoints/<run id>/`. Git ignores them. **Never clear this folder as a whole.**
