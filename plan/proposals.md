# Proposed changes, waiting for Patrick

**Nothing on this page is in force.** Two fresh reviewers, AI agents who saw only the goal, the design, the checkpoint pages and the evidence, read version 2 on December 28, 2026. Both said: ready after the critical fixes. Both found no drift from the goal. One checked that changes A, B and C are on every page they touch; the other that A and B do not bias the tests. Most of what they want changes a pass rule, so it is Patrick's to decide.

After a yes, each change goes into a new version of the page it names, and the row leaves this page. The chances quoted come from [`scripts/phase3_checkpoint_sims.py`](../scripts/phase3_checkpoint_sims.py), unless another source is named.

## Must be settled before the step they concern

| | Page | Now | Proposed | Why |
|---|---|---|---|---|
| 1 | [Goal](GOAL.md), [design](DESIGN.md), [7](../checkpoints/07-our-recipe.md) | "Starting recipe" is not spelled out. "Without losing on confidence or consistency" has no number | **Starting recipe:** Qwen3-0.6B-Base, adapter of rank 16, correct answers only, the usual 10 sources, decision head. **Success:** clearly more right answers, and no clear loss on the other two scores (the corrected interval does not lie wholly on the losing side). The paper writes "without a loss" only if the 90% interval also excludes a loss of 2 points or 0.02 Brier | The headline cannot be judged without it |
| 2 | [Goal](GOAL.md), [7](../checkpoints/07-our-recipe.md) | If our recipe does not win, the paper says the plain one is enough | It says so only if the design's rule "No difference that matters" holds. Otherwise it says inconclusive. Page 7 gets a row for this, its most likely outcome | A true 3-point gain is missed 47 to 77% of the time ([`phase3_power.py`](../scripts/phase3_power.py)), and "enough" would then be false |
| 3 | [7](../checkpoints/07-our-recipe.md) | The locked test opens only after a lead of 2 points on the open test | It is opened once in any case, when Patrick says so, after our recipe and the expected score are written down. If the Ettin runs on it (B) point the other way than step 3, the paper says that the route result did not repeat there | The gate would also block the route check of change B, and stop many real gains |
| 4 | [4](../checkpoints/04-luck-small.md), [5](../checkpoints/05-route.md), [design](DESIGN.md) | Luck is judged on the pilot, and no page says what the look after two repeats (A) decides | The pilot's spread is only a warning. The limits 2.5 and 3.5 apply at the look, on right answers, over the Ettin runs together. More than 6 collapses in those 64 runs also means stop and ask. With six repeats, all six must agree | The pilot repeats runs only on Qwen3, and a true spread of 3 passes there 29% of the time or more. "12 clean runs" also counts runs that were picked for doing well |
| 5 | [4](../checkpoints/04-luck-small.md), [design](DESIGN.md) | The best learning rate must be the middle one for all eight pairs | An edge rate counts only if it leads the middle one by more than 2 points on home development questions. Then one more rate is tried for that pair, in two short runs, **at most 8 extra short runs in all**. The start is chosen before the rates | As written it would nearly always fail by luck, and no row says what then |
| 6 | [6](../checkpoints/06-winner-holds.md), [design](DESIGN.md) | Same direction twice: claim the route for both data sizes and both model sizes | The claim stays with 4,200 questions and the 400M pair. The two checks are shown: "the direction held" or "it did not". Score: right answers. The full-size runs use the setting that did best on average over both Ettin models, the same for both. If step 3 found no gap, the page only reports whether that is still so | With no gap at all, both checks agree with step 3 one time in four |
| 7 | [2](../checkpoints/02-test-sharp.md), [5](../checkpoints/05-route.md), [design](DESIGN.md) | A gap is claimed on "new sources" | The claim says "on these eight sources". An interval that also draws the sources at random is shown beside it. The made-up studies of page 2 get gaps that differ by source. Right answers decide which route wins; the other two scores are reported as their own results | If gaps vary by 3 to 8 points between sources and average zero, the rule still names a winner 12 to 37% of the time |

## Should be settled too

| | Page | Proposed |
|---|---|---|
| 8 | [1](../checkpoints/01-question-open.md) | A study with a matched pair, many kinds of question and three repeats is enough to stop and ask Patrick, even without confidence or consistency. If preprint 202612.0605 still cannot be read before step 3, Patrick decides whether to go on, and the paper says so |
| 9 | [2](../checkpoints/02-test-sharp.md) | Separate the cases. All eight sources have room: go on. Six or seven: propose a swap once, then go on with at least six. Fewer: stop. The 4B leads by less than 5, or too many false wins: find the cause and repeat. Use up to 500 set-aside questions per source instead of 100, and look again after the pilot |
| 10 | [3](../checkpoints/03-race-fair.md) | Look for a mistake if the encoder's lead on MultiNLI is more than 5 points away from the 3 its makers report, in either direction |
| 11 | [8](../checkpoints/08-carry.md), [design](DESIGN.md) | Say "our LLM recipe" and "on the open test". Three wins out of three are shown, not claimed, since luck does that 1 time in 8; fewer means we cannot tell. For the side study: a corrected interval over its six tests, all five repeats agree, and "away from home" means every category the model was not trained on |
| 12 | [9](../checkpoints/09-stranger.md) | A second reader checks every paper that our paper cites |

## A wrong number

[Page 4](../checkpoints/04-luck-small.md) says two more repeats raise the chance of finding a 3-point gap to 68–88% at a spread of 3. If all six repeats must agree, it is **65–80%**. Without them it is 52–71%.

## What it would cost

At most 8 more short runs (row 5) and more scoring (row 9). The rest is wording and analysis. The cap does not change.
