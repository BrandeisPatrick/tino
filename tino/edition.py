"""Create the reflowable paper from the same paragraphs and aggregate exhibits."""
from __future__ import annotations

import argparse
import re

from exhibits import E, OUT, generate, write_or_check

ROOT = OUT.parent
REPO = "https://github.com/BrandeisPatrick/tino"
BLOB = f"{REPO}/blob/{E['archive']}"
RUNS = f"{REPO}/tree/{E['archive']}/runs"


def make_edition():
    refs = (ROOT / "references.tex").read_text().splitlines()
    numbers = {k: i for i, k in enumerate(re.findall(
        r"\\bibitem\{([^}]+)\}", "\n".join(refs)), 1)}
    art = generate()
    section = subsection = 0
    item = None
    counts = {"tab": 0, "fig": 0}
    appendix = False
    out = []

    def prose(s):
        s = re.sub(r"\\src\{([^}]+)\}\{([^}]+)\}", rf"[\2]({BLOB}/\1)", s)
        s = re.sub(r"\\emph\{([^}]+)\}", r"*\1*", s)
        s = re.sub(r"\\href\{([^}]+)\}\{([^}]+)\}", r"[\2](\1)", s)
        s = re.sub(r"\\lead\{([^}]+)\}", r"**\1**", s)
        s = re.sub(r"\\cite\{([^}]+)\}", lambda m: "[" + ", ".join(
            str(numbers[k]) for k in m[1].split(",")) + "]", s)
        s = re.sub(r"(?<=\d)--(?=\d)", "–", s)
        return s.replace(r"\%", "%").replace(r"\,/\,", "/").replace("~", " ")

    for line in (ROOT / "body.tex").read_text().splitlines():
        if not line or line in (r"\end{summary}", r"\clearpage"):
            continue
        if m := re.fullmatch(r"\\headline\{(.*)\}", line):
            out.extend(["# " + m[1].replace(r"\\", " "),
                        "**Tino · Working paper · December 2026**",
                        f"[PDF](../paper.pdf) · [Run archive]({RUNS}) · "
                        f"[Study plan]({BLOB}/docs/PHASE2.md) · "
                        f"[Paired comparisons]({BLOB}/docs/seed_compare.json) · "
                        f"[Cascade code]({BLOB}/scripts/insights.py)"])
        elif line == r"\begin{summary}":
            out.append("## Abstract")
        elif line == r"\appendix":
            appendix = True
        elif m := re.fullmatch(r"\\section\{(.*)\}", line):
            section += 1
            subsection = 0
            out.append(f"## {'A' if appendix else section}. {m[1]}")
        elif m := re.fullmatch(r"\\subsection\{(.*)\}", line):
            subsection += 1
            out.append(f"### {section}.{subsection} {m[1]}")
        elif m := re.fullmatch(r"\\(fig|tab)art\{(\w+)\}\{(.*)\}", line):
            kind, key, caption = m.groups()
            counts[kind] += 1
            name = "Figure" if kind == "fig" else "Table"
            if key == "calibration":
                caption = ("Expected calibration error (ECE, 15 bins) on transfer-v4. Lower is better. "
                           "Run columns follow Table 4. Seeds are 0, 1, 2 except for cloud labels, "
                           "which use 0, 1, 1. Means give each run equal weight.")
            if key == "gaps":
                caption = ("Source gaps after scaling, averaged over three Mac seeds. Positive values "
                           "mean overconfidence. Group counts use the benchmark’s identifiers. "
                           "The final three rows test logical composition. Gaps are in percentage points (pp).")
            out.extend([f"**{name} {counts[kind]}.** " + prose(caption), art.pop(key)[1]])
            if key == "gaps":
                out.append("[Full source breakdown before and after scaling](sources.md)")
            if key == "cascade":
                out.append("[Per-run thresholds, correct answers and calls](replay.md)")
        elif line == r"\[":
            out.append("$$")
        elif line == r"\]":
            out[-1] += "\n$$"
        elif out and out[-1] == "$$":
            out[-1] += "\n" + line.strip()
        else:
            out.append(prose(line))

    out.append("## References")
    for line in refs:
        if not line or line.startswith((r"\begin", r"\end", r"\setlength", r"\smallskip")):
            continue
        if m := re.fullmatch(r"\\bibitem\{([^}]+)\}", line):
            item = numbers[m[1]]
        elif m := re.fullmatch(r"\\subsection\*\{(.*)\}", line):
            out.append("## " + m[1])
        elif item:
            out.append(f"[{item}] " + prose(line))
            item = None
        else:
            out.append(prose(line))
    text = "\n\n".join(out) + "\n"
    if art or item or re.search(r"\\(?:begin|end|section|cite|href|lead|src|tabart|figart)\b", text):
        raise ValueError("Check source layout, references and exhibits")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    write_or_check(OUT / "paper.md", make_edition(), parser.parse_args().check)
