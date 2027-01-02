# Phase 1 handoff

Draft from main cb093a97cba105997e41e922ae41b349f5bab76e, 2027-01-02. Start with the [scope](records/decisions.md), [original goal](../plan/GOAL.md), [project rules](../AGENTS.md) and [current plan](phases/phase-1/PLAN.md).

**Verified so far.** The [targeted design review](phases/phase-1/checkpoints/01-design.md) supports local checks. The December preprint is readable in HTML. No reason to request its PDF for access. Prior unpushed edits were unavailable. Nothing has restored them.

**Local implementation.** [I03–I05](phases/phase-1/checkpoints/02-implementation.md) found differing wrapper defaults, traced 20 candidate wording files and checked complete teacher coverage on artificial records. Training-source eligibility, live token parity and a live adapter implementation remain open. No row access or model runs.

**Scoring.** [E05](phases/phase-1/checkpoints/03-evaluation.md) passed the hand-calculated example and ID checks. A stress case exposed an optimizer disagreement. Hold live calibration and consistency claims pending resolution.

**Feasibility.** [M02](phases/phase-1/checkpoints/04-measurement.md) reproduced the decision controls and showed why source scope matters. No real performance was measured.

**Next.** Independently review the [bounded diagnostic proposal](components/training.md), [measurement limitations](components/analysis.md) and Phase 1 decision. Preserve all gate numbers, the blind look and the one-opening rule. See the [ledger](records/runs.jsonl) before repeating work.

The old statement that the new study has no question sets remains accurate. Historical records are context only. No decision to execute model work has been recorded.
