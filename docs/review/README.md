# Evidence review, first pass (December 27–28, 2026)

What the literature says about training small decision models, checked against the papers themselves, and a recheck of Tino's own numbers. It feeds the plan in [plan/DESIGN.md](../../plan/DESIGN.md). One reader checked each paper and one coder graded it, both of them AI agents. A second reader has not gone over it, so treat the grades as provisional.

| File | What it holds |
|---|---|
| [papers.json](papers.json) | 119 papers: what each one shows, model, supervision, data, controls, seeds, calibration, cost, limits, and a grade |
| [evidence_strength.md](evidence_strength.md) | The grades by training choice, and where papers agree or conflict |
| [closest_studies.json](closest_studies.json) | Ten closest studies against eight design features, with quotes |
| [newest_work.md](newest_work.md) | Search for competing work up to December 27 |
| [existing_reviews.md](existing_reviews.md) | Eleven reviews of decision models that already exist; two were read in full |
| [transfer_literature.md](transfer_literature.md), [encoder_decoder_literature.md](encoder_decoder_literature.md) | Notes on the two questions behind the main experiment |
| [data_sources.md](data_sources.md), [data_provenance.md](data_provenance.md) | Licences, overlaps and authorship of 89 data sets |
| [data_check.json](data_check.json) | The same 89 data sets, one record each |
| [tino_recheck.md](tino_recheck.md) | Every headline number of Tino recomputed, and the setup checks |

**Result of the paper check.** Of 119 recorded claims, 61 were right, 56 needed a correction (mostly scope: one seed, one size, or too strong a word), one was unsupported and one page could not be opened.

**Strength of the evidence.** 104 of the 119 papers train a model, and 41 of those repeat it three times or more. Size, starting model and asking a bigger model have no comparison that is both fair and repeated.

**Not checked.** Papers known only from abstracts or excerpts are marked in the files. The search of new work screened titles, and a title can hide a relevant test.
