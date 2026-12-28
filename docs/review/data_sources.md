# Data check

Checked 27-28 December 2026 against Hugging Face cards, the Hub API, parquet row counts, GitHub clones and the kev-suites manifests (revision cc4bac80). Every row is in [data_check.json](data_check.json). "The plan" here is an earlier proposal; the current one is [PHASE3.md](../../plan/DESIGN.md).

## 1. Corrections to the plan

1. **assay-synthetic was built to raise our main test.** Its README reports results on Kev's transfer-v4: rule composition from 0.34-0.66 to 0.75-0.88, deadlines from 0.30 to 0.975. Leaving out only its date part is not enough. Drop it, or stop calling the rule questions in transfer-v4 unseen.
2. **VitaminC carries a BIG-bench canary.** All 200 rows read have a `big_bench_canary` field. The plan skips BIG-bench for that reason. Social IQa is also a BIG-bench task; I did not look for a canary in it.
3. **DynaSent comes from Yelp.** Its paper says round 1 sentences were harvested from the Yelp Academic Dataset; 187 of 200 round 2 rows start from a Yelp sentence. The plan treats Yelp's terms as unsettled.
4. **Aegis 2.0 has an Anthropic link that the list missed.** Its card says the prompts were extracted from Anthropic's HH-RLHF. It calls them human-written and takes no replies. No reply appeared in 200 rows. This needs a ruling.
5. **HelpSteer2: use single-turn rows only.** About 29% are multi-turn, and their earlier assistant turns came from a model fine-tuned partly on HH-RLHF.
6. **SQuAD 2.0: use the train split only.** Ten of the 160 QNLI items in transfer-v4 share text with the first 200 rows of its validation split.
7. **Binding is not a new test for models trained on decision-v7.** It uses the same generator as 1,680 of the training questions. `docs/PHASE2.md` lists it as never seen.
8. **transfer-r3 development is the same file as transfer-v4 development**, and transfer-v9 test contains all of transfer-v4 test. They are not independent results.
9. **Smaller row fixes.** procedural-typed-decisions now has 396,000 rows, not 286,000. Scienthoon has an origin page and an MIT licence. CLINC150's 59,275 counts three overlapping versions.

## 2. The 89 sets

- 88 exist. TypedBench is not seen.
- Two are gated: xLAM and WildGuardMix. Neither is marked train.
- Eleven have only a loading script on the main branch. Six are in the varied set: MASSIVE, QuAC, CosmosQA, Social IQa, DynaSent, TabFact. A converted copy of each loads if its commit is pinned.
- 63 rows need no change that affects the plan, 8 need a correction, 16 carry a flag or a change of use, 1 is the confirmed kev-suites claim, 1 is not seen.

## 3. The varied set

The groups add up to 15,576, and 27 sources are named. Both are right. BANKING77, BoolQ, DBpedia and MultiNLI are also in kev-suites, so the two training sets share four sources.

None of the 27 is tagged non-commercial. Fourteen have something to settle:

| Problem | Sources | Card's words |
|---|---|---|
| Share-alike | SNLI, SQuAD 2.0 | CC BY-SA 4.0 |
| Share-alike | BoolQ | "Creative Commons Share-Alike 3.0" |
| Share-alike | DBpedia | "Attribution-ShareAlike License and the GNU Free Documentation License" |
| Share-alike, canary | VitaminC | tag cc-by-sa-3.0 |
| Partly share-alike | MultiNLI | one fiction work; dropping the fiction genre removes it |
| Contradicts itself | Circa | text says Attribution 4.0, link goes to by-sa/4.0 |
| Research purpose stated | Aegis 2.0 | "CC-BY-4.0"; "intended for research purposes" |
| Source text unsettled | DynaSent | "Creative Commons Attribution 4.0"; Yelp text beneath |
| Section left blank | LEDGAR, UNFAIR-ToS | tag cc-by-4.0; "[More Information Needed]" |
| Thin | CosmosQA | "As reported via email ... CC BY 4.0" |
| Uploader's tag only | CFPB | tag apache-2.0; complaints come from a US agency |
| No tag | Social IQa | "CC-BY-4.0" in the text, no tag; BIG-bench task |

TabFact's card section is also blank, but its GitHub repository is MIT. The plan gives group totals, not counts per source, so I could not work out how many questions a removal would cost.

## 4. The kev-suites claims

**"States no licence" is right.** There is no card, tag or licence file. Its GitHub README says training sets "have their own licenses".

**"Six of ten" is right, with a nuance.** Four state nothing usable: TREC, IMDB, SST-5, and the Amazon copy, whose Apache tag has nothing behind it. Two point to terms that do not settle reuse: AG News ("any other non-commercial activity") and Yelp (a separate agreement, not seen).

| decision-v7 training questions | Choice | Yes/no | Score | Total |
|---|---|---|---|---|
| Six unsettled sources | 2,000 | 4,000 | 3,000 | 9,000 |
| BANKING77, BoolQ, DBpedia, MultiNLI | 3,000 | 1,000 | 0 | 4,000 |
| Made by code | 1,904 | 224 | 448 | 2,576 |
| All | 6,904 | 5,224 | 3,448 | 15,576 |

The six supply 58% of the questions and every score question that is not made by code.

## 5. Sources for the key ablation (my proposal)

| Domain | Choice | Yes/no | Score |
|---|---|---|---|
| A. Online comments, judged by people | GoEmotions: 36,308 single-label train rows (23,485 without neutral); HateXplain: 15,383 posts | Civil Comments: 1,804,874 (12 of 200 toxic, so balance) | Measuring Hate Speech: 39,565 comments, ten ordered ratings each |
| B. Does the text support it? | MultiNLI without fiction: 392,702 before the cut (fiction was 35 of 200) | TabFact: 92,283; QuAC "can it be answered": 83,568 | None native. Recast other MultiNLI items as contradicts, silent, supports |
| C. Rules computed by code | procedural-typed-decisions: 360,000 rows, about 3.5 questions each | same source; RuleTaker: 480,152 | same source |
| Mix | One third from each of A, B and C | same | same |

Each domain can supply 4,000 questions of mixed type. **The weak spot is score in B**: it is a recast, not a real scale. Either accept that and say so, or report score apart.

Rules that make the comparison fair:

- Same total and same shares of each question type in every arm. Otherwise domain and question type cannot be told apart.
- Similar numbers of options per choice question.
- No BoolQ, SQuAD, SNLI or VitaminC, so no training set is licensed share-alike. QuAC and TabFact still quote Wikipedia.
- Split Measuring Hate Speech by comment, not by row.

**Tests never trained on:**

| Test domain | Sources (test split) | Types |
|---|---|---|
| D. Service and shopping | BANKING77 3,080; MASSIVE 2,974; CLINC150 5,500; Amazon ESCI, US English | Choice; ESCI's four grades can serve as a score |
| E. Contracts and law | LEDGAR 10,000; UNFAIR-ToS; CaseHOLD 3,600; ContractNLI | Choice, yes/no |
| F. Exam knowledge | Public trio, MMLU, MMLU-Pro, SciQ | Choice |
| Score check | HelpSteer2 validation, 1,038 rows, five 0-4 ratings | Score |

The mix has seen A, B and C, so compare it with the single-domain arms only on D, E and F. Models already trained on decision-v7 have seen BANKING77's train split; new ones here would not.

## 6. Overlap with the existing suites

I compared 8-word runs in up to 200 rows per set with every suite question. This is a sample, not a full search.

| Suite | Sources | Overlap with candidates |
|---|---|---|
| transfer-v4, transfer-v9 | MMLU, emotion, TweetEval offensive, QNLI, PAWS, SciQ, code-made rules; v9 adds MMLU-Pro and unanswerable items | SQuAD validation (text). Same Wikipedia origin as QNLI and PAWS: BoolQ, QuAC, TabFact, VitaminC, DBpedia |
| transfer-r3 | The same families without MMLU-Pro | Same |
| Public trio | ARC, OpenBookQA, CommonsenseQA | None found |
| SemIf | 252 written items | None found; its rule items resemble domain C |
| Binding | 560 items made by code | Same generator as decision-v7; same skill as domain C |

Shared skill matters more than shared text. Split each suite's score by nearness:

| Test questions | Near A | Near C | Near neither |
|---|---|---|---|
| transfer-v4 (764) | 196 | 176 | 392 |
| transfer-v9 (1,264) | 236 | 396 | 632 |
| transfer-r3 (1,260) | 280 | 420 | 560 |

"Neither" still includes QNLI and PAWS, which are close to B. transfer-v4 has only 40 score questions in its test split, too few for a claim about scores.

## 7. Not checked

- Overlap beyond 200 rows per set. Run a full search on the final training files.
- The Yelp agreement and the US complaint agency's site.
- TypedBench, and the files behind the two gates.
- Row counts for P3, FLAN, LegalBench, jev-bench and DecisionRobust (taken from cards or left out).
- The exact number of MultiNLI rows without fiction.
