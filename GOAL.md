# Goal

**Approved by Patrick on December 28, 2026: "Approve, don't start". Not started.** Only Patrick changes this page. The full plan is [docs/PHASE3.md](docs/PHASE3.md).

- **Question:** which makes the better small decision model, an ordinary LLM (a decoder) turned into one, or an encoder trained directly? And how good a one can we build?
- **Result we want:** a paper with a controlled comparison and the evidence review inside, and our own recipe.
- **Readers:** researchers. The bar is a conference paper.
- **In scope:** the two routes; four choices (adapter or full tuning, right answers or a quarter from a bigger model, 10 or 22 sources, scoring options directly or by letter); up to three fixes; a side study of whether one category carries over, next to ordinary LLMs.
- **Out of scope:** the other proposed methods, paid commercial models, and anything Claude wrote as training text.
- **Success:** on the locked test, our recipe gives more right answers than our starting recipe, without losing on confidence or consistency. If it does not win, the paper reports the comparison and says the plain recipe is enough.
- **Stop:** the projected cost passes the approved cap, no starting setting avoids collapse, or someone publishes the same comparison first.
- **Budget:** step 1 is free. Later steps have a cap that Patrick knows; it is not kept in this public repository. Each step needs its own word from Patrick.
