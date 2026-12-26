# Manuscripts

Working papers with typeset and reflowable editions, source files and links to the experiments.

### [Teacher Targets and Temperature Scaling in a Small Decision Model](tino/paper.pdf)

**Tino · Working paper · December 2026**

Does a larger teacher improve a small model’s confidence estimates? Across three Mac runs per objective, adding teacher targets lowered raw calibration error from 12.82% to 4.51% on transfer-v4. After fitting one temperature per student, the means were 4.56% with labels alone and 5.24% with mixed targets. Neither training objective consistently won on accuracy. A separate replay of a 4B fallback still needs a fresh test.

[PDF](tino/paper.pdf) · [Reflowable text](tino/generated/paper.md) · [Source breakdown](tino/generated/sources.md) · [Reading guide and reproduction](tino/) · [Data and code](https://github.com/BrandeisPatrick/tino/tree/989f4081f122525f251e92ca4d1afd0282949ba8)

### [Can Model Replies Identify a Post-Training Method?](post-training/paper.pdf)

**OpenBench · Working paper · December 2026**

Which decisions can an auditor infer from replies? Two training histories can produce the same answers to every prompt. Under stronger assumptions we can distinguish rules for selecting answers. In simulations on 191 fixed pools, a probe identified rescue by a second grader in 973 of 1,024 trials. Changing how many replies a service considered caused 891 false rescue calls under a different rule. The paper gives both proofs, open-model controls and the limits of the evidence for Opus.

[PDF](post-training/paper.pdf) · [Reflowable text](post-training/generated/paper.md) · [Reading guide and reproduction](post-training/) · [Data and code](https://github.com/BrandeisPatrick/openbench/tree/c6ddc4e95d8cafe83faf0f03e2f7af2b3a39994f/experiments/probe)

### [Which Code Block Counts? Comparing Claude Opus 4.8 and 5](openbench/paper.pdf)

**OpenBench · Working paper · December 2026**

On the same sets of coding replies, selecting the first or last eligible block changed the measured gap between Opus 4.8 and 5 by 61.72 percentage points. The pooled ranking reversed when unlabeled blocks were eligible. Requiring a Python label removed that reversal. The study measures static function extraction.

[PDF](openbench/paper.pdf) · [Reflowable text](openbench/generated/paper.md) · [Figure values](openbench/generated/figures.md) · [Reading guide and reproduction](openbench/) · [Data](https://github.com/BrandeisPatrick/openbench/tree/3c0a593f7b65849259b8a034b45dea58163583d9/experiments/confirm)
