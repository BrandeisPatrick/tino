# Existing reviews, guides and benchmarks of decision models (to 27 December 2026)

## Can we still claim something they do not offer?

**Probably yes, but only for our own training experiments, and not in print yet.** We have full text for two of the eleven reviews, and only excerpts or citations for nine. No excerpt showed a review training decision models to compare recipes, but "not seen" is not "absent".

**Wording for the plan (safe now):**

> "Reviews of typed decision models already exist. In what we could read of them, we found none that runs its own controlled comparison of ways to train such a model."

**Wording for the paper (only after reading the nine):**

> "To our knowledge, none of the eleven reviews of typed decision models we found (search closed 27 December 2026) tests, with its own experiments, how training in one domain transfers to others. We train an encoder with a scoring head, a decoder with a scoring head, and the same decoder answering in words, at matched size and on equal amounts of data, from one domain or a mix. We test each on domains it was not trained on, with several seeds, and report calibration before and after temperature scaling."

**Do not claim:**

- **First survey.** Eleven exist.
- **First with a stated search, checklist or evidence grading.** Tang and Zheng have the first two, Sun a search, and Rafe and Das evidence grades and risk-of-bias ratings.
- **First review with its own benchmark.** CUHK-Shenzhen released JevLimit on 6 December; Rafe and Das have a companion benchmark.
- **First controlled test of a training choice.** Non-reviews did this: Small Heads (2611.15592, one seed), LLM-as-Jev (2610.02076, one seed) and *What Can't Jev Decide?* (2610.24929). The last trained Kev from base and post-trained Qwen3.5, three seeds each: 87.2% and 87.4% on real tasks at 4B, 90.1% for both at 9B.
- **First encoder against decoder, or narrow against mixed training.** See `enc_dec.md` (2610.33813) and `transfer.md` (2611.03755).

**Useful support.** Tang and Zheng ask for a similar ablation: matched-cost backbones untrained, fine-tuned ordinarily, and trained for calibration.

## Names resolved

REAL_JEV is the project site of 202611.2129, and JevLimit its benchmark. The title is now *Jev-Like Models in Decision Systems: A Survey and Benchmark*.

## Not checked

- **Blocked:** preprints.org (403) and the CUHK-Shenzhen repository. I fetched its README before GitHub's refusal appeared, then took nothing more. Its survey PDF and result tables are there, unread.
- **Not opened:** the SSRN paper, the Rafe and Das site, and the two GitHub drafts.
- **Benchmarks:** I searched PDF text for training, seeds and scaling, or read abstracts only. "None found" means that search found nothing.
- **Coverage:** 14 arXiv queries plus web search; other wording could be missed. No peer-reviewed review was found.

## Table

F = main text read in full; F* = read by another agent, some table bodies missing; E = excerpt, abstract, README or text search; N = not seen. None is known to be peer-reviewed.

| Paper | Authors, date | Papers covered | Search method | Own experiments (models, seeds) | Training choices on same data | One domain to another | Encoder vs decoder, equal size |
|---|---|---|---|---|---|---|---|
| **Reviews** | | | | | | | |
| [Typed Decision Models: An Early Evidence Audit and Evaluation Checklist](https://arxiv.org/abs/2609.32160) | Tang, Zheng; 26 Sep | 28 (F) | Yes: arXiv, terms and dates given, second checking pass (F) | None (F) | No; reports others' (F) | No (F) | No (F) |
| [The Hitchhiker's Guide to System 1 Models](https://arxiv.org/abs/2610.33775) | Roitman; 24 Oct | 190 references (F*) | None stated (F*) | None (F*) | No (F*) | No (F*) | No (F*) |
| [Deciding Without Generating](https://www.preprints.org/manuscript/202611.0760) | Sun; 6 Nov | 129 (E) | Yes: arXiv plus reference tracing, inclusion rules (E) | N | N | N | N |
| [Jev-Like Models and Decision Systems](https://www.preprints.org/manuscript/202611.2129) | Gao and 12 others; 20 Nov, benchmark added 6 Dec | 316 references (E) | N | Yes: JevLimit, 60 configurations, plus 48 on outside benchmarks (E); seeds N | N | N | N |
| [Toward Decision-Native Language Models](https://www.preprints.org/manuscript/202611.2369) | Li, Gao, Yu, Li, Yuan; 24 Nov | N | N | N | N | N | N |
| [A Survey of Jev-Style Decision Models](https://www.preprints.org/manuscript/202611.2945) | Han, Xu, Bao, Yang, Huang; 27 Nov | N | N | N | Reports others' (E); own N | N; calibration on new tasks is a future direction (E) | N |
| [Toward Composable Intelligence: A Research Roadmap for Jev](https://www.preprints.org/manuscript/202610.0404) | Wang and 5 others; about 7 Oct | N | N | N | N | N | N |
| [Jev and the Emergence of System One Decision Models: A Structured Review](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7729838) | Nazir; evidence to 2 Oct | N | N | N | N | N | N |
| [System One Decision Models: A Survey of the Typed Decision Contract](https://pozapas.github.io/system-one-models-survey/) | Rafe, Das; 29 Oct version, "under review" | N | N; cut-off 24 Sep, evidence ledger, risk of bias (E) | Yes, in the companion 2610.00346, below (E) | N | N | N |
| [Jev and Typed Decision Models: An Empirical Survey](https://github.com/Eurekaleo/awesome-jev-survey) | Luo; GitHub draft, cut-off 24 Sep | N | N | N | N | N | N |
| [Decisions, Not Tokens](https://github.com/youzizzz1028/Awesome-Jev) | Anonymous; GitHub draft, 21 Sep | N | N | N | N | N | N |
| **Near-reviews** | | | | | | | |
| [Decision Models: An Introduction and Capability Evaluation](https://arxiv.org/abs/2611.32368) | Zhang, Qi; 24 Nov | Not a review | n/a | 11 configurations, 1,000 cases; no training found (E) | None found (E) | None found (E) | None found (E) |
| [Judgement in the Age of Jev](https://arxiv.org/abs/2610.01231) (management perspective) | Hill; 1 Oct | N | N | None found (E) | None found (E) | None found (E) | None found (E) |
| [Jev in the Wild](https://arxiv.org/abs/2609.30216) | Ling, Xue, Ye; 24 Sep | 2,170 GitHub projects, not papers (E) | Project collection (E) | No model training found (E) | None found (E) | None found (E) | None found (E) |
| Informal guides: [Wolfe](https://cameronrwolfe.substack.com/p/decision-models), [Aman's primer](https://aman.ai/primers/jev/), [Leanpub book](https://leanpub.com/guide-to-decision-models) | 2026 | N | N | N | Wolfe reports the Kev team's LoRA and full-tuning results (E) | N | N |
| **General benchmarks** | | | | | | | |
| [Benchmarking System One decision models against trained classifiers](https://arxiv.org/abs/2610.00346) | Rafe, Das; 29 Sep | n/a | n/a | 8 decision checkpoints, 4 generative models, trained classifiers; training seeds N (E) | Released models against untuned backbones; raw against scaled temperature (E) | Calibration across tasks (E); training transfer none found (E) | None found (E) |
| [General Decision Models (JEVal)](https://arxiv.org/abs/2610.03935) | Duan and others; 2 Oct | n/a | n/a | 25 configurations; trains 4B (2 seeds) and 27B (1 to 3) (F*) | LoRA and full-rank within one point (F*) | N | N |
| [What Can't Jev Decide?](https://arxiv.org/abs/2610.24929) | Yang and others; 17 Oct | n/a | n/a | Jev and open models; trains Kev-4B and 9B, 3 seeds (E) | Base against post-trained: equal on real tasks, post-trained worse on synthetic logs (E) | None found (E) | None found (E) |
| [Swapping Typed Decision Models into 24 ACL-Venue Papers](https://arxiv.org/abs/2611.20191) | Šuppa, Kopčan; 15 Nov | 24 papers re-run | n/a | 46 test sets; encoders 3 seeds, LoRA 1 (E) | Same labels: encoders closed 59% of the gap, LoRA on a 27B 97% (E) | None found (E) | No: sizes differ (E) |
| [Evaluating and Benchmarking Jev](https://arxiv.org/abs/2609.37647) | Deußer and others; 29 Sep | n/a | n/a | 37 data sets; no training found (E) | None found (E) | None found (E) | None found (E) |
| [TypedBench](https://arxiv.org/abs/2610.11392) | Sharma and others; 8 Oct | n/a | n/a | Trains a DistilBERT baseline only (E); seeds N | None found (E) | None found (E) | None found (E) |
| [System1-Arena](https://arxiv.org/abs/2610.21244) | Chen and others; 15 Oct | n/a | n/a | 30 models; no training found (E) | None found (E) | None found (E) | None found (E) |
| [SO-Arena](https://arxiv.org/abs/2611.15777) | Li and others; 11 Nov | n/a | n/a | 21 models; no training found (E) | None found (E) | None found (E) | None found (E) |
| [JevBench (coherence)](https://arxiv.org/abs/2611.31533) | Feng; 23 Nov | n/a | n/a | 21 models; no training found (E) | None found (E) | None found (E) | None found (E) |
| [AS1Bench](https://arxiv.org/abs/2612.22634) | Shan and others; 14 Dec | n/a | n/a | 18 decision models and others; no training found (E) | None found (E) | None found (E) | None found (E) |
| **Narrower benchmarks, title or abstract only; all other facts N** | | | | | | | |
| Several topics or languages | | | | 2610.11978, 2610.17016, 2610.19118, 2611.01370, 2611.28924, 2611.29773, 2610.02293, 2611.10802, 2611.13843, 2611.33307 | | | |
| One field | | | | Medicine: 2609.34024, 2610.18529, 2610.36006, 2611.39842, 2612.05872, 2612.07479. Security and moderation: 2609.31142, 2609.33401, 2610.07953, 2612.07408, 2612.19660. Finance: 2611.38951. Tables: 2612.09765. Graphs: 2610.06354. Time series: 2610.33410. Code: 2610.33389. Places: 2612.01275. Privacy: 2610.23668. Theory of mind: 2610.18610. Agents: 2610.21412. Images: 2611.25435, 2611.26557 | | | |
