# Phase 1 handoff

Draft from main cb093a97cba105997e41e922ae41b349f5bab76e, 2027-01-02. Start with the [scope](records/decisions.md), [original goal](../plan/GOAL.md), [project rules](../AGENTS.md) and [current plan](phases/phase-1/PLAN.md).

**Verified so far.** The [targeted design review](phases/phase-1/checkpoints/01-design.md) supports local checks. The December preprint is readable in HTML. No reason to request its PDF for access. Prior unpushed edits were unavailable. Nothing has restored them.

**Local implementation.** [I03–I05](phases/phase-1/checkpoints/02-implementation.md) found differing wrapper defaults, traced 20 candidate wording files and checked complete teacher coverage on artificial records. Training-source eligibility, live token parity and a live adapter implementation remain open. No row access or model runs.

**Scoring.** [E06](phases/phase-1/checkpoints/03-evaluation.md) passed the hand-calculated example and input identity checks. A stress case exposed an optimizer disagreement. Hold live calibration and consistency claims pending resolution.

**Feasibility.** [M02–M03](phases/phase-1/checkpoints/04-measurement.md) reproduced the decision controls and showed why source scope matters. [All 47 local checks](components/results.md) pass. No real performance was measured. The build guide puts task D before E/F while gate 02 needs E/F and gate 03 assesses D/G. Resolve the sequencing before any training.

**Next.** [Phase 1 review](phases/phase-1/REVIEW.md) recommends refinement. Wait for the owner to reconfirm the goal and provisional design. Only then request permission for original 01, the formal originality review. The [bounded diagnostic](components/training.md) remains a proposal after prerequisites. Preserve all formal gate numbers, the blind look and the one-opening rule. See the [ledger](records/runs.jsonl) before repeating work.

The old statement that the new study has no question sets remains accurate. Historical records are context only. No decision to execute model work has been recorded.
