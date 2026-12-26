"""Generate printable vector figures, TeX table rows and their text equivalents."""
import argparse
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent / "generated"
E = json.loads((OUT / "evidence.json").read_text())
V4 = "transfer-v4"
MAIN = ["label", "mixed", "cloud-label", "cloud-mixed"]
TITLES = ["Mac, labels", "Mac, mixed", "Cloud, labels", "Cloud, mixed"]
MODES = ("raw", "calibrated")
CASCADE = {"quarter": "0.6B, 0.25", "mixed": "0.6B, 0.50",
           "larger-label": "1.7B, 0", "larger-mixed": "1.7B, 0.50"}
SOURCES = {
    "mmlu": "MMLU", "sciq": "SciQ", "emotion": "Emotion",
    "paws": "PAWS", "qnli": "QNLI", "tweet_offensive": "Offensive tweet",
    "contrastive_authorization": "Authorization", "contrastive_deadline": "Deadline",
    "composition_final_combination": "Combination",
    "composition_final_negation": "Negation",
    "composition_final_exception": "Exception",
}


def ids(group):
    return E["cohorts"][group]


def runs(group):
    return [E["runs"][r] for r in ids(group)]


def metric(group, field, mode="raw", suite=V4, scale=100):
    return scale * mean(r["tests"][suite][mode][field] for r in runs(group))


def source(group, name, field, mode="calibrated"):
    data = [E["v4_by_source"][rid][mode][name] for rid in ids(group)]
    if field == "accuracy":
        return 100 * mean(v["correct"]/v["n"] for v in data)
    return 100 * mean(v[field] for v in data)


def mdtable(header, data):
    rows = [header, ["---"] + ["---:"]*(len(header)-1)] + data
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def texrows(data, breaks):
    out = []
    for i, row in enumerate(data):
        if i in breaks:
            out.append(r"\midrule")
        out.append(" & ".join(str(v) for v in row) + r" \\")
    return "\n".join(out)


def xy(x, y):
    return f"({x:.3f},{y:.3f})"


class Plot:
    """A tight 440 bp plotting area. Positive y points downward."""
    def __init__(self):
        self.lines = [r"\begin{tikzpicture}[x=1bp,y=-1bp,every node/.style="
                      r"{inner sep=0pt,font=\sffamily\fontsize{9.4}{11}\selectfont,text=ink}]"]

    def text(self, x, y, label, anchor="center"):
        self.lines.append(r"\node[anchor=" + anchor + "] at " + xy(x, y) + " {" + label + "};")

    def line(self, x, y, x2, y2, style="gridline,line width=.43bp"):
        self.lines.append(r"\draw[" + style + "] " + xy(x, y) + "--" + xy(x2, y2) + ";")

    def mark(self, x, y, mixed, radius=2.4):
        if mixed:
            self.lines.append(r"\draw[rust,fill=white,line width=1.1bp] " +
                              xy(x-radius, y-radius) + " rectangle " + xy(x+radius, y+radius) + ";")
        else:
            self.lines.append(r"\fill[navy] " + xy(x, y) + f" circle ({radius+.4}bp);")

    def finish(self):
        return "\n".join(self.lines + [r"\end{tikzpicture}"])


def calibration():
    plot = Plot()
    data = []
    heights = [37, 60, 89, 112]
    plot.text(1, 6, r"\textbf{Training}", "west")
    plot.line(0, 17, 439, 17, "ink,line width=.55bp")
    plot.line(0, 74.5, 439, 74.5)
    for i, y in enumerate(heights):
        if i % 2 == 0:
            plot.text(1, y+11.5, r"\textbf{" + ("Mac" if i == 0 else "Cloud") + "}", "west")
        plot.text(39, y, ("Labels", "Mixed")[i % 2], "west")
    for m, (mode, label, left) in enumerate(zip(MODES, ("Raw ECE (%)", "Scaled ECE (%)"), (84, 270))):
        plot.text(left+64, 6, r"\textbf{" + label.replace("%", r"\%") + "}")
        plot.text(left+165, 6, r"\textbf{Mean}", "east")
        for x in range(0, 21, 5):
            plot.line(left+6.35*x, 24, left+6.35*x, 124)
            plot.text(left+6.35*x, 134, str(x))
        for i, (group, y) in enumerate(zip(MAIN, heights)):
            vals = [100*r["tests"][V4][mode]["ece"] for r in runs(group)]
            for v, dy in zip(vals, (-6, 0, 6)):
                plot.mark(left + 6.35*v, y+dy, i % 2, 2.05)
            plot.text(left + 165, y, f"{mean(vals):.2f}", "east")
            data.append([TITLES[i], ("Raw", "Scaled")[m]] + [f"{v:.2f}" for v in vals + [mean(vals)]])
    return plot.finish(), mdtable(["Setting", "ECE (%)", "Run 1", "Run 2", "Run 3", "Mean"], data)


def gaps():
    plot = Plot()
    rows = []
    def axis(v):
        return 202 + 3.31*v
    for x, label, anchor in ((1, "Source", "west"), (112, "Items", "east"), (149, "Groups", "east")):
        plot.text(x, 6, r"\textbf{" + label + "}", anchor)
    plot.text(268, 6, r"\textbf{Confidence minus accuracy (pp)}")
    plot.mark(373, 6, False)
    plot.mark(412, 6, True, 2.1)
    plot.text(379, 6, "Labels", "west")
    plot.text(418, 6, "Mixed", "west")
    plot.line(0, 17, 441, 17, "ink,line width=.55bp")
    for i in range(-10, 51, 10):
        style = "ink,line width=.7bp" if i == 0 else "gridline,line width=.43bp"
        plot.line(axis(i), 22, axis(i), 245, style)
        plot.text(axis(i), 256, f"{i:+}" if i else "0")
    for i, (src, label) in enumerate(SOURCES.items()):
        y = 31 + i*20 + (4 if i >= 6 else 0) + (4 if i >= 8 else 0)
        if i in (6, 8):
            plot.line(0, y-12, 441, y-12)
        n = E["v4_by_source"][ids("label")[0]]["raw"][src]["n"]
        g = E["split_metadata"][V4]["groups_per_source"][src]
        plot.text(1, y, label, "west")
        plot.text(112, y, str(n), "east")
        plot.text(149, y, str(g), "east")
        values = [source(group, src, "gap") for group in ("label", "mixed")]
        for j, val in enumerate(values):
            plot.mark(axis(val), y + (3.4 if j else -3.4), j, 2.35)
            plot.text((402, 441)[j], y, f"{val:+.1f}", "east")
        rows.append([label, n, g] + [f"{v:+.1f}" for v in values])
    return plot.finish(), mdtable(["Source", "Items", "Groups", "Labels (pp)", "Mixed (pp)"], rows)


def tables():
    result = {}
    header = ["Setting", "Acc. (%)", "Conf. raw (%)", "Conf. scaled (%)", "Log loss raw", "Log loss scaled",
              "Brier raw", "Brier scaled"]
    rows = []
    for group, title in zip(MAIN, TITLES):
        rows.append([title, f"{metric(group, 'accuracy'):.2f}"] +
                    [f"{metric(group, 'mean_confidence', m):.2f}" for m in MODES] +
                    [f"{metric(group, k, m, scale=1):.3f}" for k in ("nll", "brier") for m in MODES])
    result["scores"] = (texrows(rows, {2}), mdtable(header, rows))
    header = ["Teacher weight", "Seeds", "Acc. v7 (%)", "Acc. v4 (%)", "Acc. v9 (%)", "Mean T",
              "v4 ECE raw (%)", "v4 ECE scaled (%)"]
    rows = []
    for group in ("label", "quarter", "mixed", "three-quarter", "teacher", "unsoftened"):
        members = runs(group)
        label = f"{members[0]['teacher_weight']:.2f}" if group != "unsoftened" else "0.50, unsoftened"
        rows.append([label, len(members)] +
                    [f"{metric(group, 'accuracy', suite=s):.2f}" for s in ("decision-v7", V4, "transfer-v9")] +
                    [f"{mean(m['temperature'] for m in members):.2f}"] +
                    [f"{metric(group, 'ece', m):.2f}" for m in MODES])
    result["weights"] = (texrows(rows, {5}), mdtable(header, rows))
    rows = []
    for group, title in CASCADE.items():
        row = [title, len(ids(group))]
        for suite in (V4, "decision-v7"):
            entries = [E["replay"][rid][suite] for rid in ids(group)]
            a, b, c = [100*mean(x[field]/x["n"] for x in entries)
                       for field in ("student", "cascade", "calls")]
            if suite == V4:
                row += [f"{a:.2f}", f"{b:.2f}"]
            row += [f"{b-a:+.2f}", f"{c:.2f}"]
        rows.append(row)
    header = ["Student, weight", "Seeds", "v4 alone (%)", "v4 gated (%)", "v4 change (pp)", "v4 calls (%)",
              "v7 change (pp)", "v7 calls (%)"]
    result["cascade"] = (texrows(rows, {2}), mdtable(header, rows))
    rows = []
    for group, title in zip(MAIN, TITLES):
        for rec in runs(group):
            temp = rec["temperature"]
            e = rec["tests"][V4]
            hits = round(e["raw"]["accuracy"]*764)
            if group in MAIN[:2]:
                start = "MLX"
            elif rec["external_start"]:
                start = "MLX, redraw"
            else:
                start = "Torch, redraw" if rec["cloud_redraw"] else "Torch"
            rows.append([title, rec["seed"], start, rec["step"], hits, f"{temp:.3f}"] +
                        [f"{100*e[m]['ece']:.2f}" for m in MODES])
    header = ["Setting", "Seed", "Start", "Best step", "Correct", "T", "Raw", "Scaled"]
    result["runs"] = (texrows(rows, {3, 6, 9}), mdtable(header, rows))
    return result


def generate():
    return {"calibration": calibration(), "gaps": gaps(), **tables()}


def detail():
    output = ["# Confidence and accuracy by source", "",
              "Each row averages three Mac runs on the same transfer-v4 questions. "
              "Accuracy and confidence are percentages. Gaps are mean confidence minus accuracy in "
              "percentage points. Raw and scaled predictions have the same top choice.", ""]
    for group, title in (("label", "Labels"), ("mixed", "Mixed targets")):
        rows = []
        for src, name in SOURCES.items():
            counts = E["v4_by_source"][ids(group)[0]]["raw"][src]["n"]
            row = [name, counts, f"{source(group, src, 'accuracy'):.2f}"]
            for mode in MODES:
                row += [f"{source(group, src, 'confidence', mode):.2f}",
                        f"{source(group, src, 'gap', mode):+.2f}"]
            rows.append(row)
        output.extend(["## " + title, "", mdtable(["Source", "Items", "Accuracy", "Raw confidence",
                        "Raw gap", "Scaled confidence", "Scaled gap"], rows), ""])
    output.extend(["## Aggregation by run", "",
                   "The absolute source gap gives each source weight proportional to its question count. "
                   "Take the absolute value of each source’s signed gap **within a run**, then average "
                   "over sources with those weights, then over runs. Opposite signs across runs can cancel "
                   "in the first two tables, so taking absolute values in those tables gives a different result. "
                   "The last column gives the signed deadline gap after scaling. All values are percentage points.", ""])
    rows = []
    for group, title in zip(MAIN[:2], TITLES[:2]):
        values = []
        for rid in ids(group):
            stats = E["v4_by_source"][rid]
            row = []
            for mode in MODES:
                cells = stats[mode].values()
                row.append(100 * sum(abs(c["gap"]) * c["n"] for c in cells) / sum(c["n"] for c in cells))
            row.append(100 * stats["calibrated"]["contrastive_deadline"]["gap"])
            rows.append([title, E["runs"][rid]["seed"]] + [f"{x:.2f}" for x in row])
            values.append(row)
        rows.append([title, "**Mean**"] + [f"**{mean(v):.2f}**" for v in zip(*values)])
    output.extend([mdtable(["Setting", "Seed", "Raw absolute", "Scaled absolute", "Scaled deadline"], rows),
                   "", "[Back to the paper](paper.md)", ""])
    return "\n".join(output)


def replay_detail():
    output = ["# Exploratory 4B fallback", "",
              "These are counts from existing saved predictions at each run’s recorded settings. "
              "The teacher weight in training and the log probability weight at inference are distinct. "
              "The gate compares the student’s largest scaled probability with the threshold. "
              "Below it the teacher contributes if it can score every option. "
              "Calls count those eligible decisions. Alone and gated count correct choices.", ""]
    for suite in (V4, "decision-v7"):
        ref = E["teacher_test"][suite]
        output.extend(["## " + suite, "",
                       f"The teacher alone got {ref['correct']} of {ref['eligible']} eligible questions right "
                       f"out of {ref['total']} total questions.", ""])
        rows = []
        for group, title in CASCADE.items():
            for rid in ids(group):
                a = E["replay"][rid][suite]
                rows.append([title, E["runs"][rid]["seed"], f"{a['weight']:.2f}", f"{a['gate']:.2f}",
                             a["student"], a["cascade"], a["calls"], f"{100*a['calls']/a['n']:.2f}"])
        output.extend([mdtable(["Size, training weight", "Seed", "Inference weight", "Gate", "Alone",
                                "Gated", "Calls", "Calls (%)"], rows), ""])
    output.extend(["[Back to the paper](paper.md) · [Run IDs and aggregate counts](evidence.json)", ""])
    return "\n".join(output)


def write_or_check(path, content, check):
    if check:
        if path.read_text() != content:
            raise SystemExit(f"Regenerate {path.name}")
    else:
        path.write_text(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, (tex, md) in generate().items():
        write_or_check(OUT / (name + ".tex"), tex + "\n", args.check)
    write_or_check(OUT / "sources.md", detail(), args.check)
    write_or_check(OUT / "replay.md", replay_detail(), args.check)
