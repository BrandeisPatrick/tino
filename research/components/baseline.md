# Comparators and controls

Only the two matched 400M Ettin routes answer the route question. Qwen3-0.6B-Base is a stronger decoder comparator and supports letter versus head tests. The three pooled choice comparisons must give each of the three models equal weight. A starting recipe for the headline is still [proposed](../../plan/proposals.md), awaiting a decision.

The [planned baselines](../../work/build.md) include untrained 0.6B, 1.7B and 4B models with four readouts chosen on home development, and four published models in their own formats after card checks. Test shared tasks at equal limits. Track overlaps and separate original from refitted temperature. These evaluations did not run.

Local controls cover uniform guessing, majority share on common semantic labels, a fixed first position, a fixed semantic answer and consistently wrong answers. See [control outcomes](metrics.md). Historical [rechecks](../../docs/review/tino_recheck.md) motivate duplicate detection and explicit denominators. They cannot certify this study or substitute for any practice run.
