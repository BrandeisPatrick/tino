#!/usr/bin/env python
"""Render the README figures from the tracked run records.

Inputs, all in the repository: docs/results.json (written by scripts/collect_results.py), the
per-run logs under runs/<id>/ (train_log.jsonl, evals.jsonl, resources.jsonl, config.json,
provenance.json), the per-question prediction files under runs/<id>/predictions/, and the
zero-shot evaluation in runs/20261023-185358-think-eval/final.json. No network, no weights and
no MLX: it runs on any machine with matplotlib and numpy.

Outputs, in images/: one SVG per figure for the README (charts draw their text as paths, so
they look the same everywhere; the banner and the diagram are hand-written SVG with real text),
a PNG at twice the size of each for a quick look, and stats.json with every number that appears
in a figure, keyed by figure, with the run ids it came from. The README text quotes stats.json.

    uv run --no-project --with matplotlib --with numpy python scripts/readme_figures.py

The PNG copies of the two hand-written SVGs (banner, diagram) need Node with Playwright's
Chromium; without them the script says so and leaves those PNGs as they were.

Colours and per-model slots come from scripts/figures.py, so README and paper figures agree.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import rcParams  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images"

# Ink, chrome and the per-model slots, as in scripts/figures.py (copied, not imported: importing
# it would re-point matplotlib's settings at the paper's transparent background).
INK = "#1b1b1b"
INK2 = "#5c5b57"
MUTED = "#8a8882"
GRID = "#e3e2dc"
AXIS = "#c4c3bb"
SURFACE = "#ffffff"
TINT = "#f3f2ee"
TEACHER = "#6f6d67"
C = {
    "adapter": "#2a78d6",
    "finetuned": "#eb6834",
    "distil": "#1baf7a",
    "distil_a1": "#eda100",
    "adapter_post": "#e87ba4",
    "thinking": "#6250d6",
}
# Slots for the models the paper figures do not draw. The 1.7B adapter takes the paper's free
# purple; the generative runs take the pink of the post-trained adapter, which the README omits.
C["adapter_17"] = C["thinking"]
C["gen"] = C["adapter_post"]

# 850 px is GitHub's README column. Matplotlib writes SVG sizes in points (1 pt = 4/3 px), so
# a figure 8.85 inches wide is about 850 px; PNGs at 192 dpi are twice that.
WIDTH_IN = 850 * 0.75 / 72
PNG_DPI = 192
FONT_STACK = ("-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', "
              "'Microsoft YaHei', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei', Helvetica, Arial, sans-serif")

rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Inter", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 9.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "xtick.major.size": 3, "ytick.major.size": 0, "xtick.major.width": 0.8,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.grid": False,
    "legend.frameon": False,
    "svg.fonttype": "path", "svg.hashsalt": "tino",
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})

RESULTS = json.load(open(ROOT / "docs" / "results.json"))
ALL_RUNS = sorted(RESULTS["runs"], key=lambda r: r["id"])
BY_ID = {r["id"]: r for r in ALL_RUNS}
THINK_ID = "20261023-185358-think-eval"
THINK = json.load(open(ROOT / "runs" / THINK_ID / "final.json"))
RELEASED_ID = "20261023-085627-tino-adapter"

SPLITS = [
    ("decision-v7/test", "Trained sources", "decision-v7 test"),
    ("transfer-v4/test", "New sources", "transfer-v4 test"),
    ("transfer-v9/test", "Hardest", "transfer-v9 test"),
]
KEV_BAR = {"decision-v7/test": 0.808, "transfer-v4/test": 0.642}  # Kev-0.6B model card, as in figures.py

STATS: dict[str, dict] = {}

# The one example the banner and the diagram show: a real output of the released tino-distil.
# Unlike every other number here, these are constants typed in from one inference run, not read
# from the run records. Reproduce with the README's quick-start snippet.
EXAMPLE = {
    "state": "Customer message: I was charged twice for the same order. Please reverse one of the charges today.",
    "question": "What is this message about?",
    "type": "choice",
    "probabilities": {"billing": 0.6871, "shipping": 0.0601, "account": 0.0491, "technical": 0.2036},
}
EXAMPLE_STATS = {
    "status": "measured: a real model output, not illustrative",
    "state": EXAMPLE["state"], "question": EXAMPLE["question"], "question_type": EXAMPLE["type"],
    "options_in_order": list(EXAMPLE["probabilities"]),
    "option_probabilities": EXAMPLE["probabilities"],
    "shown_as": {k: f"{v:.2f}" for k, v in EXAMPLE["probabilities"].items()},
    "model": "BrandeisPatrick/tino-distil", "hub_revision": "59598ad8", "calibrated": True,
    "how": 'Decider.load("BrandeisPatrick/tino-distil", revision="59598ad8"), calibrated output',
    "run_on": "2026-12-02, MLX 0.32.3, Linux CPU",
    "provenance_note": "constants typed into scripts/readme_figures.py from that one inference run "
                       "(reproducible with the README quick-start snippet); every other number in "
                       "images/stats.json is read by the script from the run records",
}


def full_data_seeds(base: str) -> list[dict]:
    """Every finished full-data seed of a recipe: run names `base` and `base-s<k>`.

    Excludes smoke runs, subset runs (train_limit set, the 4k and 1k ablations have their own
    names anyway), runs that were stopped or aborted, and runs flagged as collapsed."""
    pat = re.compile(rf"^{re.escape(base)}(-s\d+)?$")
    runs = [r for r in ALL_RUNS if pat.match(r["name"]) and not r.get("smoke") and r.get("kind") == "training"
            and r["status"] == "finished" and not r.get("collapsed") and r.get("train_limit") is None]
    return sorted(runs, key=lambda r: r.get("seed", 0))


def teacher_run() -> dict:
    runs = [r for r in ALL_RUNS if r["name"] == "teacher-qwen3-4b" and r["status"] == "finished" and not r["smoke"]]
    return runs[-1]


# key: (run-name base, row label, short description, colour)
RECIPES = {
    "finetuned": ("tino-finetuned", "tino-finetuned · 0.6B", "full fine-tune, gold labels", C["finetuned"]),
    "adapter": ("tino-adapter", "tino-adapter · 0.6B", "LoRA adapter, gold labels", C["adapter"]),
    "distil": ("tino-distil", "tino-distil · 0.6B", "adapter, half gold, half teacher", C["distil"]),
    "distil_a1": ("tino-distil-a1", "tino-distil-a1 · 0.6B", "adapter, teacher labels only", C["distil_a1"]),
    "adapter_17": ("tino-adapter-1.7b", "adapter · 1.7B", "LoRA adapter, gold labels", C["adapter_17"]),
    "gen": ("tino-gen", "generative · 0.6B", "LoRA adapter, writes the answer", C["gen"]),
    "gen_17": ("tino-gen-1.7b", "generative · 1.7B", "LoRA adapter, writes the answer", C["gen"]),
}
SEEDS = {k: full_data_seeds(v[0]) for k, v in RECIPES.items()}


def metric(run, split, key="acc"):
    m = run.get("metrics", {}).get(split)
    return None if m is None else m.get(key)


def ids(runs):
    return [r["id"] for r in runs]


def rnd(x, nd=4):
    return None if x is None else round(float(x), nd)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.12, metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", dpi=PNG_DPI, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", name)


def preds(run, split):
    path = ROOT / run["dir"] / "predictions" / (split.replace("/", "--") + ".jsonl.gz")
    if not path.exists():
        return None
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def chosen(rows):
    """Per question: (correct, raw probability of the chosen option)."""
    out = []
    for r in rows:
        z = np.asarray(r["logits"], dtype=float)
        p = np.exp(z - z.max())
        p /= p.sum()
        out.append((int(int(p.argmax()) == int(r["label"])), float(p.max())))
    return out


def title_block(fig, title, subtitle, y=1.0):
    fig.text(0.0, y, title, ha="left", va="bottom", fontsize=12.5, fontweight="bold", color=INK,
             transform=fig.transFigure)
    if subtitle:
        fig.text(0.0, y - 0.005, subtitle, ha="left", va="top", fontsize=9.5, color=INK2, transform=fig.transFigure)


def dot_axis(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def jsonl(path):
    return [json.loads(line) for line in open(path)]


# ----------------------------------------------------------------------------- banner
def banner_numbers():
    r = BY_ID[RELEASED_ID]
    n = {
        "train_minutes": r["train_minutes"],
        "train_hours": round(r["train_minutes"] / 60, 1),
        "peak_gb": round(r["peak_gb"], 1),
        "weights_mb": r["weights_mb"],
        # The same run answers at different speeds on different splits (question and option lengths
        # differ), so the tile shows the range over its test splits.
        "ms_by_split": {sp: metric(r, sp, "ms") for sp, _, _ in SPLITS if metric(r, sp, "ms") is not None},
        "machine_memory_gb": json.load(open(ROOT / r["dir"] / "provenance.json"))["environment"]["memory_gb"],
        "chip": json.load(open(ROOT / r["dir"] / "provenance.json"))["environment"]["chip"],
        "runs": [r["id"]],
    }
    return n


TAGLINE = "Train your own decision model on a Mac mini"
DESCRIPTION = "a state and a question in, a calibrated probability per option out, in one forward pass"
TILE_LABELS = ["training time", "peak training memory", "adapter file", "per question"]
REPO = "github.com/BrandeisPatrick/tino"


def tile_values(n):
    """(value, unit) for the four stat tiles, from banner_numbers()."""
    return [(f"{n['train_hours']:.1f}", "h"), (f"{n['peak_gb']:.1f}", "GB"), (f"{n['weights_mb']}", "MB"),
            (f"{min(n['ms_by_split'].values())}–{max(n['ms_by_split'].values())}", "ms")]


def banner(lang="en"):
    n = banner_numbers()
    W, H = 1200, 360
    if lang == "zh":
        tagline = "在 Mac mini 上训练你自己的决策模型"
        labels = ["训练时间", "训练峰值内存", "适配器大小", "每题耗时"]
        foot = f"{n['chip']} · {n['machine_memory_gb']} GB 统一内存 · MLX"
        sub = "决策模型：输入状态与问题，一次前向计算，输出每个选项的校准概率"
    else:
        tagline = TAGLINE
        labels = TILE_LABELS
        foot = f"{n['chip']} · {n['machine_memory_gb']} GB unified memory · MLX"
        sub = DESCRIPTION
    values = tile_values(n)
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="{FONT_STACK}" role="img" aria-label="tino: {tagline}">',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>']
    # Wordmark and tagline
    p.append(f'<text x="60" y="122" font-size="96" font-weight="700" fill="{INK}" letter-spacing="-2">tino</text>')
    p.append(f'<text x="62" y="168" font-size="30" font-weight="600" fill="{INK}">{tagline}</text>')
    p.append(f'<text x="62" y="200" font-size="17" fill="{INK2}">{sub}</text>')
    # The motif, top right: the real output of tino-distil on the README's example request.
    ox, oy = 930, 44
    for i, (opt, v) in enumerate(EXAMPLE["probabilities"].items()):
        y = oy + i * 28
        p.append(f'<text x="{ox}" y="{y + 13}" font-size="15" fill="{INK2}" text-anchor="end">{opt}</text>')
        p.append(f'<rect x="{ox + 10}" y="{y}" width="160" height="16" rx="4" fill="{TINT}"/>')
        p.append(f'<rect x="{ox + 10}" y="{y}" width="{160 * v:.1f}" height="16" rx="4" fill="{C["adapter"]}"/>')
        p.append(f'<text x="{ox + 180}" y="{y + 13}" font-size="15" fill="{INK2}">{v:.2f}</text>')
    # Stat tiles
    tw, gap, ty, th = 255, 20, 228, 92
    for i, ((val, unit), lab) in enumerate(zip(values, labels)):
        x = 60 + i * (tw + gap)
        p.append(f'<rect x="{x}" y="{ty}" width="{tw}" height="{th}" rx="12" fill="{TINT}"/>')
        p.append(f'<rect x="{x}" y="{ty + 18}" width="4" height="{th - 36}" rx="2" fill="{C["adapter"]}"/>')
        p.append(f'<text x="{x + 24}" y="{ty + 50}" fill="{INK}"><tspan font-size="40" font-weight="700">{val}</tspan>'
                 f'<tspan font-size="22" font-weight="600" fill="{INK2}" dx="6">{unit}</tspan></text>')
        p.append(f'<text x="{x + 24}" y="{ty + 78}" font-size="17" fill="{INK2}">{lab}</text>')
    p.append(f'<text x="60" y="{ty + th + 30}" font-size="15" fill="{MUTED}">{foot}</text>')
    p.append("</svg>")
    name = "banner" if lang == "en" else "banner-zh"
    (OUT / f"{name}.svg").write_text("\n".join(p) + "\n", encoding="utf-8")
    print("wrote", name)
    if lang == "en":
        STATS["banner"] = {
            "source": "released tino-adapter, seed 0",
            "training_time_hours": n["train_hours"], "training_time_minutes": n["train_minutes"],
            "peak_training_memory_gb": n["peak_gb"], "adapter_file_mb": n["weights_mb"],
            "ms_per_question_range": [min(n["ms_by_split"].values()), max(n["ms_by_split"].values())],
            "ms_per_question_by_test_split": n["ms_by_split"],
            "ms_note": "same run, timed on each test split; the speed figure uses decision-v7/test",
            "chip": n["chip"], "machine_memory_gb": n["machine_memory_gb"],
            "probability_motif": EXAMPLE_STATS,
            "runs": n["runs"],
        }


# ----------------------------------------------------------------------------- social images
def social(kind):
    """The banner's content laid out for a LinkedIn post (square) or GitHub's social preview (landscape)."""
    n = banner_numbers()
    values = tile_values(n)
    foot = f"{n['chip']} · {n['machine_memory_gb']} GB unified memory · MLX"
    p = []

    def t(x, y, s, size, color=INK, weight="400", anchor="start", extra=""):
        p.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                 f'text-anchor="{anchor}"{extra}>{s}</text>')

    def motif(label_right, y0, step, bar_w, bar_h, size, caption_size):
        for i, (opt, v) in enumerate(EXAMPLE["probabilities"].items()):
            y = y0 + i * step
            base = y + bar_h / 2 + size * 0.36
            t(label_right, base, opt, size, INK2, anchor="end")
            p.append(f'<rect x="{label_right + 16}" y="{y}" width="{bar_w}" height="{bar_h}" rx="6" fill="{TINT}"/>')
            p.append(f'<rect x="{label_right + 16}" y="{y}" width="{bar_w * v:.1f}" height="{bar_h}" rx="6" '
                     f'fill="{C["adapter"]}"/>')
            t(label_right + 32 + bar_w, base, f"{v:.2f}", size, INK2)
        return y0 + 3 * step + bar_h

    def tile(x, y, w, h, val, unit, label_lines, vsize, usize, lsize, pad):
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{TINT}"/>')
        p.append(f'<rect x="{x}" y="{y + 22}" width="6" height="{h - 44}" rx="3" fill="{C["adapter"]}"/>')
        vy = y + pad + vsize * 0.78
        p.append(f'<text x="{x + pad}" y="{vy:.0f}" fill="{INK}"><tspan font-size="{vsize}" font-weight="700">{val}'
                 f'</tspan><tspan font-size="{usize}" font-weight="600" fill="{INK2}" dx="8">{unit}</tspan></text>')
        for j, line in enumerate(label_lines):
            t(x + pad, vy + lsize * 1.45 + j * lsize * 1.2, line, lsize, INK2)

    if kind == "square":
        W, H, M = 1200, 1200, 80
        # Few words, large type: wordmark, the real output, the tagline, four tiles, the URL.
        t(M - 6, 262, "tino", 210, weight="700", extra=' letter-spacing="-5"')
        motif(W - M - 34 - 260 - 72, 86, 56, 260, 32, 32, 28)
        words = TAGLINE.split(" ")
        t(M, 430, " ".join(words[:5]), 64, weight="700")
        t(M, 506, " ".join(words[5:]), 64, weight="700")
        tw, th, gap, ty = (W - 2 * M - 28) / 2, 196, 28, 588
        for i, ((val, unit), lab) in enumerate(zip(values, TILE_LABELS)):
            tile(M + (i % 2) * (tw + gap), ty + (i // 2) * (th + gap), tw, th, val, unit, [lab], 80, 42, 34, 40)
        t(W - M, H - M, REPO, 30, INK2, weight="600", anchor="end")
        name = "social-square"
    else:
        W, H, M = 1280, 640, 64          # GitHub crops link cards; everything sits inside 40 px, most inside 64
        t(M - 3, 168, "tino", 140, weight="700", extra=' letter-spacing="-3"')
        bottom = motif(W - M - 26 - 220 - 62, 48, 38, 220, 24, 26, 24)
        t(W - M, bottom + 34, "real output of tino-distil", 24, MUTED, anchor="end")
        t(M, 286, TAGLINE, 48, weight="700")
        t(M, 330, DESCRIPTION, 26, INK2)
        tw, th, gap, ty = (W - 2 * M - 3 * 20) / 4, 152, 20, 368
        labels = [["training time"], ["peak training", "memory"], ["adapter file"], ["per question"]]
        assert [" ".join(x) for x in labels] == TILE_LABELS
        for i, ((val, unit), lab) in enumerate(zip(values, labels)):
            tile(M + i * (tw + gap), ty, tw, th, val, unit, lab, 46, 26, 24, 26)
        t(M, H - 48, foot, 24, MUTED)
        t(W - M, H - 48, REPO, 24, INK2, weight="600", anchor="end")
        name = "social"
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="{FONT_STACK}" role="img" aria-label="tino: {TAGLINE}">',
            f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>']
    (OUT / f"{name}.svg").write_text("\n".join(head + p + ["</svg>"]) + "\n", encoding="utf-8")
    print("wrote", name)
    STATS[name] = {
        "size_px": [W, H], "purpose": "LinkedIn post image" if kind == "square" else "GitHub social preview",
        "numbers": "the banner's: see banner (stat tiles) and banner.probability_motif (the four probabilities)",
        "tiles": {lab: f"{v} {u}" for (v, u), lab in zip(values, TILE_LABELS)},
        "probabilities_shown": {k: f"{v:.2f}" for k, v in EXAMPLE["probabilities"].items()},
        "runs": n["runs"],
    }


# ----------------------------------------------------------------------------- how it works
def how_it_works():
    W, H = 1000, 436
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="{FONT_STACK}" role="img" aria-label="How a decision model works">',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
         '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
         f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK2}"/></marker></defs>']

    def t(x, y, s, size=15, color=INK, weight="400", anchor="start", extra=""):
        p.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                 f'text-anchor="{anchor}"{extra}>{s}</text>')

    def chip(x, y, w, h=34, fill=TINT, stroke="none"):
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}"/>')

    def tag(x, y, s):
        t(x, y, s, size=12, color=MUTED, weight="600", extra=' letter-spacing="1"')

    # Column 1: the input
    tag(24, 30, "IN: A STATE AND A TYPED QUESTION")
    chip(24, 44, 392, 100)
    t(38, 66, "state", size=13, color=MUTED)
    t(38, 90, "Customer message: I was charged twice for", size=14.5)
    t(38, 112, "the same order. Please reverse one of the", size=14.5)
    t(38, 134, "charges today.", size=14.5)
    # question with its type
    chip(24, 156, 392, 62)
    t(38, 178, "question", size=13, color=MUTED)
    p.append(f'<rect x="102" y="166" width="58" height="18" rx="9" fill="{SURFACE}" stroke="{AXIS}"/>')
    t(131, 179, "choice", size=11.5, color=INK2, anchor="middle")
    t(38, 204, EXAMPLE["question"], size=14.5)
    # options
    t(38, 246, "options", size=13, color=MUTED)
    ox = 24
    widths = {"billing": 62, "shipping": 74, "account": 70, "technical": 82}
    for opt in EXAMPLE["probabilities"]:
        w = widths[opt]
        chip(ox, 256, w)
        t(ox + w / 2, 278, opt, size=14, anchor="middle")
        ox += w + 8
    chip(ox, 256, 416 - ox, fill=SURFACE, stroke=INK2)
    t((ox + 416) / 2, 278, "decide", size=14, anchor="middle", weight="600")
    t(24, 320, "Question types: choice, score, yes / no.", size=13, color=INK2)
    t(24, 340, "Every option is written into the input row.", size=13, color=INK2)

    # Column 2: the model
    p.append(f'<line x1="424" y1="181" x2="468" y2="181" stroke="{INK2}" stroke-width="1.5" marker-end="url(#ah)"/>')
    tag(478, 30, "ONE FORWARD PASS")
    p.append(f'<rect x="478" y="44" width="220" height="168" rx="10" fill="{SURFACE}" stroke="{INK2}" stroke-width="1.2"/>')
    t(494, 74, "Qwen3 backbone", size=16, weight="700")
    t(494, 96, "0.6B or 1.7B", size=14, color=INK2)
    t(494, 118, "+ LoRA adapter", size=14, color=INK2)
    for i in range(6):
        p.append(f'<rect x="{494 + i * 33}" y="140" width="26" height="54" rx="4" fill="{TINT}"/>')
    t(588, 230, "reads the whole row once", size=13, color=INK2, anchor="middle")
    p.append(f'<line x1="588" y1="240" x2="588" y2="262" stroke="{INK2}" stroke-width="1.5" marker-end="url(#ah)"/>')
    p.append(f'<rect x="478" y="266" width="220" height="74" rx="10" fill="{SURFACE}" stroke="{INK2}" stroke-width="1.2"/>')
    t(494, 294, "Pointer head", size=16, weight="700")
    t(494, 316, "scores each option against", size=13, color=INK2)
    t(494, 333, "the decide position", size=13, color=INK2)

    # Column 3: the output
    p.append(f'<path d="M706 303 H730 V147 H748" fill="none" stroke="{INK2}" stroke-width="1.5" marker-end="url(#ah)"/>')
    p.append(f'<path d="M760 58 H754 V236 H760" fill="none" stroke="{AXIS}" stroke-width="1.5"/>')
    tag(766, 30, "OUT: PROBABILITIES")
    for i, (opt, v) in enumerate(EXAMPLE["probabilities"].items()):
        y = 72 + i * 46
        t(766, y, opt, size=14.5)
        p.append(f'<rect x="766" y="{y + 10}" width="170" height="14" rx="4" fill="{TINT}"/>')
        p.append(f'<rect x="766" y="{y + 10}" width="{170 * v:.1f}" height="14" rx="4" fill="{C["adapter"]}"/>')
        t(946, y + 22, f"{v:.2f}", size=14.5, color=INK2)
    t(766, 266, "one per option, summing to 1,", size=13, color=INK2)
    t(766, 284, "calibrated", size=13, color=INK2)
    t(766, 304, "real output of tino-distil", size=12, color=MUTED)

    # Bottom strip: what does not happen
    p.append(f'<line x1="24" y1="368" x2="{W - 24}" y2="368" stroke="{GRID}" stroke-width="1"/>')
    t(24, 396, "No generated text.", size=15, weight="700")
    t(170, 396, "A chat model writes its answer token by token, and the text is then parsed back to an option.",
      size=13.5, color=INK2)
    t(170, 417, "A decision model reads every option in one pass and returns their probabilities directly.",
      size=13.5, color=INK2)
    p.append("</svg>")
    (OUT / "how-it-works.svg").write_text("\n".join(p) + "\n", encoding="utf-8")
    print("wrote how-it-works")
    STATS["how-it-works"] = {
        "example_output": EXAMPLE_STATS,
        "note": "the boxes and arrows are a schematic; the request and its probabilities are a real output",
        "runs": [],
    }


# ----------------------------------------------------------------------------- training
def training():
    run = BY_ID[RELEASED_ID]
    d = ROOT / run["dir"]
    cfg = json.load(open(d / "config.json"))
    prov = json.load(open(d / "provenance.json"))
    log_every = cfg["log_every"]
    log = jsonl(d / "train_log.jsonl")
    evals = jsonl(d / "evals.jsonl")
    res = jsonl(d / "resources.jsonl")
    step_min = {r["step"]: r["elapsed_min"] for r in log}
    steps_sorted = sorted(step_min)

    def minutes(step):
        if step in step_min:
            return step_min[step]
        return float(np.interp(step, steps_sorted, [step_min[s] for s in steps_sorted]))

    # A log line averages the steps since the previous one. The last line covers the epoch's
    # single leftover step, so it is one batch, not an average; it is left out of the curve.
    full, partial = [], []
    prev = 0
    for r in log:
        (full if r["step"] - prev == log_every else partial).append(r)
        prev = r["step"]
    x = np.array([r["elapsed_min"] for r in full])
    loss = np.array([r["loss"] for r in full])
    k = 5
    smooth = np.convolve(loss, np.ones(k) / k, mode="valid")
    xs = x[k - 1:]

    mem_total = prov["environment"]["memory_gb"]
    pause, abort = cfg["guard"]["pause_free_pct"], cfg["guard"]["abort_free_pct"]
    rx = np.array([minutes(r["step"]) for r in res])
    mlx = np.array([r["mlx_peak_gb"] for r in res])
    ev_x = [minutes(e["step"]) for e in evals]
    ev_y = [e["accuracy"] for e in evals]
    best = max(evals, key=lambda e: (e["accuracy"], e["step"]))
    assert best["step"] == run["best_step"], (best["step"], run["best_step"])

    fig, (a, b, c) = plt.subplots(3, 1, figsize=(WIDTH_IN, 6.4), sharex=True,
                                  gridspec_kw={"height_ratios": [1.15, 0.9, 1.25], "hspace": 0.42})
    color = C["adapter"]
    a.plot(x, loss, color=color, lw=1, alpha=0.3, solid_joinstyle="round")
    a.plot(xs, smooth, color=color, lw=2, solid_joinstyle="round", solid_capstyle="round")
    a.set_ylim(0, max(loss) * 1.08)
    a.yaxis.set_major_locator(MultipleLocator(0.5))
    a.grid(axis="y")
    a.set_axisbelow(True)
    a.set_title("Training loss", loc="left", fontsize=10.5)
    a.text(1.0, 0.97, f"every {log_every} steps (faint), {k * log_every}-step average (bold)",
           transform=a.transAxes, ha="right", va="top", fontsize=8.5, color=MUTED)

    b.plot(ev_x, ev_y, color=color, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, zorder=3)
    bx, by = minutes(best["step"]), best["accuracy"]
    b.scatter([bx], [by], s=170, facecolors="none", edgecolors=INK, linewidth=1.3, zorder=4)
    b.annotate(f"selected checkpoint\nstep {best['step']:,}, {by:.3f}", (bx, by), xytext=(-14, -8),
               textcoords="offset points", ha="right", va="top", fontsize=8.5, color=INK2)
    b.annotate(f"first check {ev_y[0]:.3f}", (ev_x[0], ev_y[0]), xytext=(9, 0), textcoords="offset points",
               ha="left", va="center", fontsize=8.5, color=INK2)
    b.set_ylim(min(ev_y) - 0.04, max(ev_y) + 0.03)
    b.yaxis.set_major_locator(MultipleLocator(0.04))
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    b.grid(axis="y")
    b.set_axisbelow(True)
    b.set_title(f"Development accuracy (trained sources, n = {evals[0]['n']:,})", loc="left", fontsize=10.5)

    free = np.array([r["free_pct"] for r in res])
    c.axhspan(0, pause, color=TINT, lw=0, zorder=0)
    c.axhline(abort, color="#c8463c", lw=1.1)
    c.axhline(pause, color="#d68a00", lw=1.1)
    c.text(1.0, abort, f"guard aborts the run: {abort}% free", transform=c.get_yaxis_transform(), ha="right",
           va="bottom", fontsize=8.5, color=INK2)
    c.text(1.0, pause, f"guard pauses the run: {pause}% free", transform=c.get_yaxis_transform(), ha="right",
           va="bottom", fontsize=8.5, color=INK2)
    c.step(rx, free, where="post", color=color, lw=1.8)
    c.annotate(f"lowest: {free.min()}% free", (rx[int(free.argmin())], free.min()), xytext=(0, -6),
               textcoords="offset points", ha="center", va="top", fontsize=8.5, color=INK2)
    c.text(0.01, 0.97, f"the training job's own MLX peak: {mlx.max():.2f} GB of the Mac's {mem_total} GB",
           transform=c.transAxes, ha="left", va="top", fontsize=8.5, color=INK2)
    c.set_ylim(0, 100)
    c.set_yticks([0, 25, 50, 75, 100])
    c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    c.grid(axis="y")
    c.set_axisbelow(True)
    c.set_title("Free memory on the Mac (all apps)", loc="left", fontsize=10.5)
    c.set_xlim(0, run["train_minutes"])
    c.xaxis.set_major_locator(MultipleLocator(30))
    c.set_xlabel(f"Minutes since the run started  ·  2 epochs, {log[-1]['step']:,} steps, "
                 f"{run['train_minutes']} min including the final evaluation")
    save_with_left_title(fig, a, "training", "One training run on the Mac",
                         f"tino-adapter, seed 0: Qwen3-0.6B-Base with a rank-16 LoRA adapter, "
                         f"{prov['environment']['chip']}, {mem_total} GB")
    STATS["training"] = {
        "run": run["id"],
        "train_minutes": run["train_minutes"], "steps": log[-1]["step"], "log_every_steps": log_every,
        "loss_first_logged": rnd(loss[0]), "loss_last_full_window": rnd(loss[-1]),
        "loss_smoothed_last": rnd(smooth[-1]), "smoothing_window_lines": k,
        "loss_lines_left_out": [{"step": r["step"], "loss": rnd(r["loss"]),
                                 "why": "covers a single leftover step, not a full logging window"} for r in partial],
        "dev_accuracy_first": {"step": evals[0]["step"], "acc": rnd(evals[0]["accuracy"])},
        "dev_accuracy_selected": {"step": best["step"], "acc": rnd(best["accuracy"]),
                                  "minutes": rnd(minutes(best["step"]), 1)},
        "dev_checks": len(evals),
        "mlx_peak_gb": rnd(mlx.max(), 2),
        "min_free_pct": min(r["free_pct"] for r in res),
        "guard_pause_free_pct": pause, "guard_abort_free_pct": abort,
        "machine_memory_gb": mem_total,
        "note": "free memory is resources.jsonl free_pct, the measure the guard acts on; x positions of evals and resource samples come from the elapsed minutes of the same step "
                "in train_log.jsonl",
        "runs": [run["id"]],
    }


# ----------------------------------------------------------------------------- cost
def cost():
    keys = ["adapter", "finetuned", "distil", "adapter_17"]
    names = {"adapter": "Adapter · 0.6B", "finetuned": "Full fine-tune · 0.6B",
             "distil": "Distilled adapter · 0.6B", "adapter_17": "Adapter · 1.7B"}
    panels = [
        ("Training time", "train_minutes", lambda v: v / 60, "{:.1f} h", None),
        ("Peak training memory", "peak_gb", lambda v: v, "{:.2f} GB", 16),
        ("Published file", "weights_mb", lambda v: v, "{:,.0f} MB", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.5), gridspec_kw={"wspace": 0.12})
    ys = np.arange(len(keys))[::-1]
    stats = {"averaged_over": "every finished full-data seed of each recipe; smoke runs, 4k/1k ablations, "
                              "collapsed, stopped and aborted runs excluded",
             "recipes": {}, "missing": []}
    for k in keys:
        stats["recipes"][names[k]] = {"run_name_base": RECIPES[k][0], "runs": ids(SEEDS[k])}
    for i, (ax, (title, field, f, fmt, cap)) in enumerate(zip(axes, panels)):
        top = 0
        for y, k in zip(ys, keys):
            vals = [r[field] for r in SEEDS[k] if r.get(field) is not None]
            src = [r["id"] for r in SEEDS[k] if r.get(field) is not None]
            entry = stats["recipes"][names[k]]
            if not vals:
                ax.text(0, y, "  not published", va="center", ha="left", fontsize=8.5, color=MUTED)
                stats["missing"].append({"recipe": names[k], "field": field,
                                         "why": "no seed of this recipe was published, so no file size is recorded"})
                entry[field] = None
                continue
            v = f(float(np.mean(vals)))
            top = max(top, v)
            ax.barh(y, v, height=0.56, color=RECIPES[k][3], zorder=2)
            ax.text(v, y, "  " + fmt.format(v), va="center", ha="left", fontsize=9, color=INK)
            entry[field] = {"mean": rnd(np.mean(vals), 3), "shown": rnd(v, 2), "per_seed": vals, "runs": src}
        if cap:
            ax.axvline(cap, color=INK2, lw=0.9, zorder=1)
            ax.annotate(f"{cap} GB Mac mini", (cap, ys[0] + 0.62), xytext=(-5, 0), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.5, color=INK2)
            ax.set_xlim(0, cap * 1.02)
        else:
            ax.set_xlim(0, top * 1.45)
        ax.set_ylim(-0.6, len(keys) - 0.2)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xticks([])
        for s in ("bottom", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(ys)
        ax.set_yticklabels([names[k] for k in keys] if i == 0 else [], fontsize=9.5, color=INK)
    save_with_left_title(fig, axes[0], "cost", "What a recipe costs to train",
                         f"Mean of every finished full-data seed ({len(SEEDS['adapter'])} per recipe); "
                         "2 epochs over the same training questions")
    STATS["cost"] = stats


# ----------------------------------------------------------------------------- accuracy
def accuracy():
    keys = ["finetuned", "adapter", "distil", "distil_a1", "adapter_17"]
    teacher = teacher_run()
    labels = [f"{RECIPES[k][1]}\n{RECIPES[k][2]}" for k in keys] + ["Qwen3-4B-Instruct\nteacher, zero-shot"]
    n = len(labels)
    ys = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 4.1), sharey=True, gridspec_kw={"wspace": 0.16})
    stats = {"rows": {}, "teacher": {"run": teacher["id"]}, "kev_0.6b_reference": KEV_BAR,
             "kev_source": "Kev-0.6B model card (reference line, as in paper/figures/fig2-accuracy)",
             "seeds": "every finished full-data seed of each recipe"}
    for k in keys:
        stats["rows"][RECIPES[k][1]] = {"runs": ids(SEEDS[k])}
    for ax, (split, title, sub) in zip(axes, SPLITS):
        nq = metric(SEEDS["adapter"][0], split, "n")
        ax.set_title(title, loc="left", pad=16, fontsize=10.5)
        ax.text(0, 1.015, f"{sub}, n = {nq:,}", transform=ax.transAxes, fontsize=8.5, color=INK2, ha="left",
                va="bottom")
        xs_all = []
        for y, k in zip(ys, keys):
            color = RECIPES[k][3]
            vals = [metric(r, split) for r in SEEDS[k]]
            xs_all += vals
            ax.plot([min(vals), max(vals)], [y, y], color=color, lw=2.2, solid_capstyle="round", zorder=2)
            ax.scatter(vals, [y] * len(vals), s=38, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3)
            m = float(np.mean(vals))
            ax.annotate(f"{m:.3f}", (max(vals), y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK2)
            stats["rows"][RECIPES[k][1]][split] = {"mean": rnd(m), "per_seed": vals}
        tv = metric(teacher, split)
        xs_all.append(tv)
        ax.scatter([tv], [ys[-1]], s=40, marker="D", color=TEACHER, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        tn = metric(teacher, split, "n")
        note = f"\nscored on {tn:,} of {nq:,}" if tn != nq else ""
        ax.annotate(f"{tv:.3f}{note}", (tv, ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK2, linespacing=1.3, zorder=5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.0) if note else None)
        stats["teacher"][split] = {"acc": tv, "n": tn, "split_n": nq}
        if tn != nq:
            stats["teacher"][split]["note"] = (f"scored on {tn} of {nq} questions; questions with more than 26 "
                                               "options have no teacher label (lettered answers)")
        if split in KEV_BAR:
            ax.axvline(KEV_BAR[split], color=AXIS, lw=1, zorder=1)
            ax.text(KEV_BAR[split], -0.95, f"Kev-0.6B\n{KEV_BAR[split]:.3f}", ha="center", va="center",
                    fontsize=8, color=MUTED, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
        lo, hi = min(xs_all), max(xs_all)
        ax.set_xlim(lo - 0.02, hi + 0.055)
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        dot_axis(ax)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=9)
    for tl in axes[0].get_yticklabels():
        tl.set_color(INK)
    axes[0].set_ylim(-1.55, n - 0.5)
    axes[1].set_xlabel("Test accuracy. Dots are seeds; the number is their mean.")
    save_with_left_title(fig, axes[0], "accuracy", "Test accuracy",
                         "Every finished full-data seed of each recipe; the grey line is Kev-0.6B as reported on its model card")
    STATS["accuracy"] = stats


def save_with_left_title(fig, ax0, name, title, subtitle):
    """Set the title and subtitle above everything drawn, flush with the leftmost label, then save."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    left = min(ax.get_tightbbox(r).x0 for ax in fig.axes)
    top = max(ax.get_tightbbox(r).y1 for ax in fig.axes)
    pt = fig.dpi / 72
    inv = fig.transFigure.inverted()
    x0, y_sub = inv.transform((left, top + 8 * pt))
    _, y_title = inv.transform((left, top + 8 * pt + 17 * pt))
    fig.text(x0, y_title, title, ha="left", va="bottom", fontsize=12.5, fontweight="bold")
    fig.text(x0, y_sub, subtitle, ha="left", va="bottom", fontsize=9.5, color=INK2)
    save(fig, name)


# ----------------------------------------------------------------------------- calibration
def calibration():
    split = "transfer-v4/test"
    pairs = [("adapter", "tino-adapter: gold labels"), ("distil", "tino-distil: half gold, half teacher")]
    fig, ax = plt.subplots(figsize=(WIDTH_IN * 0.72, 4.6))
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.9, zorder=1)
    edges = np.linspace(0, 1, 11)
    min_bin = 25
    stats = {"split": split, "probabilities": "raw softmax over the options, no temperature",
             "binning": f"10 equal-width bins of the chosen option's confidence; bins with fewer than {min_bin} "
                        "questions (pooled over seeds) are not drawn", "models": {}}
    for k, label in pairs:
        conf, cor = [], []
        for r in SEEDS[k]:
            rows = preds(r, split)
            assert rows is not None, r["id"]
            for c_, cf in chosen(rows):
                cor.append(c_)
                conf.append(cf)
        conf, cor = np.array(conf), np.array(cor)
        xs, ys, ns = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= min_bin:
                xs.append(conf[m].mean())
                ys.append(cor[m].mean())
                ns.append(int(m.sum()))
        color = RECIPES[k][3]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=6.5, mec=SURFACE, mew=1.5, solid_joinstyle="round",
                zorder=3)
        ece_seeds = [metric(r, split, "ece_raw") for r in SEEDS[k]]
        temps = [r["temperature"] for r in SEEDS[k]]
        ece = float(np.mean(ece_seeds))
        stats["models"][RECIPES[k][0]] = {
            "label": label, "runs": ids(SEEDS[k]), "questions_pooled": int(len(conf)),
            "ece_raw_mean": rnd(ece), "ece_raw_per_seed": ece_seeds,
            "fitted_temperature_per_seed": temps, "fitted_temperature_mean": rnd(np.mean(temps), 2),
            "accuracy_pooled": rnd(cor.mean()), "mean_confidence_pooled": rnd(conf.mean()),
            "bins": [{"confidence": rnd(a_), "accuracy": rnd(b_), "n": c_} for a_, b_, c_ in zip(xs, ys, ns)],
        }
        stats["models"][RECIPES[k][0]]["_label_xy"] = (xs, ys, ece, label, color)
    # Direct labels, placed in empty corners with a thin leader to the curve.
    xs, ys, ece, label, color = stats["models"]["tino-distil"].pop("_label_xy")
    ax.annotate(f"{label}\nraw ECE {ece:.3f}", (xs[1], ys[1]), xytext=(0.22, 0.68), textcoords="data",
                ha="left", va="bottom", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=color, lw=1, shrinkA=2, shrinkB=5))
    xs, ys, ece, label, color = stats["models"]["tino-adapter"].pop("_label_xy")
    ax.annotate(f"{label}\nraw ECE {ece:.3f}", (xs[-3], ys[-3]), xytext=(0.6, 0.43), textcoords="data",
                ha="left", va="top", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=color, lw=1, shrinkA=2, shrinkB=5))
    ax.text(0.98, 0.215, "diagonal: perfectly calibrated\nbelow it: over-confident", ha="right", va="bottom",
            fontsize=8.5, color=MUTED)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid()
    ax.set_axisbelow(True)
    ax.set_xlabel("Confidence in the chosen option (raw, no temperature)")
    ax.set_ylabel("Share answered correctly")
    nseed = len(SEEDS["adapter"])
    save_with_left_title(fig, ax, "calibration", "Distillation gives calibrated probabilities",
                         f"New sources (transfer-v4 test), {nseed} seeds pooled per model")
    STATS["calibration"] = stats


# ----------------------------------------------------------------------------- speed
def speed():
    split = "decision-v7/test"
    teacher = teacher_run()
    think = THINK["models"]["qwen3-4b-instruct"]
    pts = {}
    for k in ("adapter", "adapter_17", "gen", "gen_17"):
        runs = SEEDS[k]
        pts[k] = {"acc": float(np.mean([metric(r, split) for r in runs])),
                  "sec": float(np.mean([metric(r, split, "ms") for r in runs])) / 1000,
                  "per_seed": [{"run": r["id"], "seed": r["seed"], "acc": metric(r, split),
                                "sec": metric(r, split, "ms") / 1000} for r in runs],
                  "runs": ids(runs)}
    stable = [s for s in pts["gen_17"]["per_seed"] if s["seed"] == 0][0]
    diverged = [s for s in pts["gen_17"]["per_seed"] if s["seed"] != 0]
    t_acc, t_sec = metric(teacher, split), think["sec_per_question"]

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.3))
    style = {"adapter": (C["adapter"], "o", 90), "adapter_17": (C["adapter_17"], "o", 150),
             "gen": (C["gen"], "s", 80), "gen_17": (C["gen"], "s", 130)}
    label = {"adapter": "decision · 0.6B", "adapter_17": "decision · 1.7B",
             "gen": "generative · 0.6B", "gen_17": "generative · 1.7B, 2 seeds"}
    # Pair each size: writing the answer -> deciding.
    for g, dkey in (("gen", "adapter"), ("gen_17", "adapter_17")):
        ax.annotate("", xy=(pts[dkey]["sec"], pts[dkey]["acc"]), xytext=(pts[g]["sec"], pts[g]["acc"]),
                    arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=1.2, shrinkA=9, shrinkB=10,
                                    mutation_scale=11), zorder=1)
    for k, (color, mk, s) in style.items():
        ax.scatter([pts[k]["sec"]], [pts[k]["acc"]], s=s, marker=mk, color=color, edgecolor=SURFACE,
                   linewidth=1.8, zorder=4)
    ax.plot([stable["sec"], pts["gen_17"]["sec"]], [stable["acc"], pts["gen_17"]["acc"]], color=C["gen"], lw=1,
            alpha=0.5, zorder=2)
    ax.scatter([stable["sec"]], [stable["acc"]], s=110, marker="s", facecolor=SURFACE, edgecolor=C["gen"],
               linewidth=1.6, zorder=4)
    ax.scatter([t_sec], [t_acc], s=70, marker="D", color=TEACHER, edgecolor=SURFACE, linewidth=1.5, zorder=4)

    def lab(x, y, s, dx, dy, ha="left", va="center"):
        ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=9, color=INK)

    lab(pts["adapter"]["sec"], pts["adapter"]["acc"],
        f"decision · 0.6B\n{pts['adapter']['acc']:.3f}, {pts['adapter']['sec']:.2f} s", 0, -14, "center", "top")
    lab(pts["adapter_17"]["sec"], pts["adapter_17"]["acc"],
        f"decision · 1.7B   {pts['adapter_17']['acc']:.3f}, {pts['adapter_17']['sec']:.2f} s", -12, 0, "right")
    lab(pts["gen"]["sec"], pts["gen"]["acc"],
        f"generative · 0.6B\n{pts['gen']['acc']:.3f}, {pts['gen']['sec']:.2f} s", -10, -3, "right", "top")
    lab(pts["gen_17"]["sec"], pts["gen_17"]["acc"],
        f"generative · 1.7B, mean of 2 seeds\n{pts['gen_17']['acc']:.3f}, {pts['gen_17']['sec']:.2f} s", 12, 0, "left")
    lab(stable["sec"], stable["acc"],
        f"seed 0 alone {stable['acc']:.3f}\n(seed 1 diverged in training)", 12, 0, "left")
    t_nq = sum(v["n"] for v in think["suites"].values())
    lab(t_sec, t_acc, f"Qwen3-4B teacher, zero-shot\n{t_acc:.3f}, {t_sec:.2f} s", 0, -10, "center", "top")
    ax.annotate(f"time from a {t_nq}-question check", (t_sec, t_acc), xytext=(0, -37), textcoords="offset points",
                ha="center", va="top", fontsize=8, color=MUTED)
    r06 = pts["gen"]["sec"] / pts["adapter"]["sec"]
    r17 = pts["gen_17"]["sec"] / pts["adapter_17"]["sec"]
    for g, dkey, r in (("gen", "adapter", r06), ("gen_17", "adapter_17", r17)):
        mx = float(np.sqrt(pts[g]["sec"] * pts[dkey]["sec"]))
        my = (pts[g]["acc"] + pts[dkey]["acc"]) / 2
        lead = 100 * (pts[dkey]["acc"] - pts[g]["acc"])
        ax.annotate(f"{r:.1f}× faster\n+{lead:.1f} pts", (mx, my), xytext=(6, 6), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.045, 1.6)
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.75, 0.855)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.grid()
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Seconds per question on the M4 (log scale)")
    ax.set_ylabel("Test accuracy, trained sources")
    save_with_left_title(fig, ax, "speed", "Deciding in one pass beats writing the answer",
                         "Trained sources (decision-v7 test), seeds averaged. Arrows join the same base size: "
                         "writing the answer → deciding")
    STATS["speed"] = {
        "split": split,
        "points": {label[k]: {"acc": rnd(v["acc"]), "sec_per_question": rnd(v["sec"]), "per_seed": v["per_seed"],
                              "runs": v["runs"]} for k, v in pts.items()},
        "generative_1.7b_stable_seed": {"acc": stable["acc"], "sec_per_question": stable["sec"], "run": stable["run"]},
        "generative_1.7b_diverged_seeds": diverged,
        "teacher": {"acc": t_acc, "acc_run": teacher["id"], "acc_n": metric(teacher, split, "n"),
                    "sec_per_question": rnd(t_sec), "sec_run": THINK_ID, "sec_questions": t_nq,
                    "sec_note": "measured on the 200-question development subset of the zero-shot evaluation "
                                "(direct answering); the labelling run records no per-question time"},
        "speedup_writing_to_deciding": {"0.6B": rnd(r06, 2), "1.7B": rnd(r17, 2)},
        "lead_points_deciding_over_writing": {"0.6B": rnd(100 * (pts["adapter"]["acc"] - pts["gen"]["acc"]), 2),
                                              "1.7B": rnd(100 * (pts["adapter_17"]["acc"] - pts["gen_17"]["acc"]), 2),
                                              "1.7B_vs_stable_seed": rnd(100 * (pts["adapter_17"]["acc"]
                                                                                - stable["acc"]), 2)},
        "generative_accuracy": "the written answer, parsed back to an option; an answer naming no option is wrong",
        "runs": sorted({i for v in pts.values() for i in v["runs"]} | {teacher["id"], THINK_ID}),
    }


# ----------------------------------------------------------------------------- PNG copies of hand-written SVGs
RENDER_JS = """
const { chromium } = require('playwright');
(async () => {
  const jobs = JSON.parse(process.argv[2]);
  const b = await chromium.launch();
  for (const [inp, out, w, h, scale] of jobs) {
    const p = await b.newPage({ deviceScaleFactor: scale, viewport: { width: w, height: h } });
    await p.goto('file://' + inp);
    await (await p.$('svg')).screenshot({ path: out });
    await p.close();
  }
  await b.close();
})().catch(e => { console.error(e.message); process.exit(1); });
"""


def render_hand_svgs(names, scale=2):
    node = shutil.which("node")
    if node is None:
        print("node not found: PNG copies of", ", ".join(names), "not refreshed", file=sys.stderr)
        return
    jobs = []
    for n in names:
        svg = (OUT / f"{n}.svg").read_text()
        w, h = (int(float(v)) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups())
        jobs.append([str(OUT / f"{n}.svg"), str(OUT / f"{n}.png"), w, h, scale])
    with tempfile.TemporaryDirectory() as tmp:
        js = Path(tmp) / "render.js"
        js.write_text(RENDER_JS)
        res = subprocess.run([node, str(js), json.dumps(jobs)], capture_output=True, text=True)
    if res.returncode != 0:
        print("could not render PNG copies with Playwright:", res.stderr.strip(), file=sys.stderr)
    else:
        print("rendered PNG copies of", ", ".join(names))


# ----------------------------------------------------------------------------- LinkedIn post images
# Four square images, 1200 x 1200 px, one message each, read in a phone feed: nothing under 28 px.
# The cover is images/social-square.png; the three charts are drawn by matplotlib at 72 dpi, so one
# point is one pixel. They carry lessons 1 to 3 of the post, in order. PNG only.
SOC = OUT / "social"
SQ, MG = 1200, 80
SOC_STATS: dict[str, dict] = {}
SLIDE_RC = {"xtick.labelsize": 28, "ytick.labelsize": 28, "axes.labelsize": 28, "font.size": 28,
            "xtick.major.size": 6, "xtick.major.pad": 8, "ytick.major.pad": 10, "axes.linewidth": 1.2,
            "grid.linewidth": 1.2}


def _fy(px):
    return 1 - px / SQ


def _ax(fig, left, top, width, height):
    return fig.add_axes([left / SQ, 1 - (top + height) / SQ, width / SQ, height / SQ])


def _wrap(text, width):
    import textwrap
    return "\n".join(textwrap.wrap(text, width))


def slide(headline, takeaway, wrap=52, subtitle=None):
    """A blank slide with headline, takeaway (or none) and footer. Returns (fig, top, bottom) of the free middle."""
    fig = plt.figure(figsize=(SQ / 72, SQ / 72), dpi=72)
    lines = headline.split("\n")
    fig.text(MG / SQ, _fy(MG), headline, fontsize=60, fontweight="bold", va="top", ha="left", color=INK,
             linespacing=1.12)
    take_bottom = SQ - MG - 28 - 46
    nt = 0
    if takeaway:
        take = _wrap(takeaway, wrap)
        nt = take.count("\n") + 1
        fig.text(MG / SQ, _fy(take_bottom), take, fontsize=34, va="bottom", ha="left", color=INK, linespacing=1.3)
    if subtitle:
        fig.text(MG / SQ, _fy(MG + len(lines) * 68 + 16), subtitle, fontsize=32, va="top", ha="left", color=INK2)
    fig.text(1 - MG / SQ, _fy(SQ - MG), REPO, fontsize=30, fontweight="semibold", va="baseline", ha="right",
             color=INK2)
    top = MG + len(lines) * 68 + (100 if subtitle else 60)
    bottom = take_bottom - nt * 45 - 56 if takeaway else SQ - MG - 28 - 40
    return fig, top, bottom


def save_slide(fig, name):
    SOC.mkdir(parents=True, exist_ok=True)
    fig.savefig(SOC / f"{name}.png", dpi=72, facecolor=SURFACE)
    plt.close(fig)
    print("wrote social/" + name)


def slide_adapter():
    """Adapter against full fine-tune at 0.6B: the same accuracy in a far smaller file."""
    ad, ft = SEEDS["adapter"], SEEDS["finetuned"]
    acc_rows = [("accuracy, trained", "decision-v7/test"), ("accuracy, new", "transfer-v4/test")]
    acc = {sp: (float(np.mean([metric(r, sp) for r in ad])), float(np.mean([metric(r, sp) for r in ft])))
           for _, sp in acc_rows}
    gaps = {sp: 100 * (a - f) for sp, (a, f) in acc.items()}
    # The headline says "matches": stop if the adapter trails by more than about a point anywhere.
    assert min(gaps.values()) > -1.0, gaps
    mb_ad = [r["weights_mb"] for r in ad if r.get("weights_mb")]
    mb_ft = [r["weights_mb"] for r in ft if r.get("weights_mb")]
    size = (float(np.mean(mb_ad)), float(np.mean(mb_ft)))
    ratio = size[1] / size[0]
    shown_ratio = int(round(ratio, -1)) if ratio >= 20 else int(round(ratio))
    take = f"Same accuracy in a file about {shown_ratio} times smaller."

    def fmt_mb(v):
        return f"{v / 1000:.1f} GB" if v >= 1000 else f"{v:.0f} MB"

    with plt.rc_context(SLIDE_RC):
        fig, top, bottom = slide("A 43 MB adapter matches\nfull fine-tuning", take, wrap=60)
        # Two rounded panels in the cover's tile style. Top: accuracy on new questions as two tracks on a
        # 0-to-1 scale, like the cover's probability motif. Bottom: file size as two squares with AREA
        # proportional to the published file size (sides scale with the square root), centred as one group.
        from matplotlib.patches import FancyBboxPatch
        from matplotlib.transforms import IdentityTransform
        px = IdentityTransform()          # at 72 dpi, display units are image pixels (origin bottom left)

        def box(x0, y_top, w_, h_, c, r):
            fig.patches.append(FancyBboxPatch((x0, SQ - y_top - h_), w_, h_, boxstyle=f"round,pad=0,rounding_size={r}",
                                              transform=px, facecolor=c, edgecolor="none"))

        def label(x, y, text, size, weight="normal", color=INK, va="center_baseline", ha="left"):
            fig.text(x / SQ, _fy(y), text, fontsize=size, fontweight=weight, va=va, ha=ha, color=color)

        head_bottom, take_top, gap, pad = 224, 998, 38, 32     # visual edges of the headline and takeaway
        w_panel = SQ - 2 * MG
        h_acc = 236
        h_size = take_top - head_bottom - 3 * gap - h_acc
        y_acc = head_bottom + gap
        y_size = y_acc + h_acc + gap

        # accuracy panel
        box(MG, y_acc, w_panel, h_acc, TINT, 16)
        label(MG + pad, y_acc + pad + 14, "accuracy on new questions", 30, color=INK2)
        name_w, val_w, track_h = 230, 120, 40
        tx0 = MG + pad + name_w
        tw = w_panel - 2 * pad - name_w - val_w
        shown_acc = acc["transfer-v4/test"]
        for i, ((nm, c), v) in enumerate(zip((("adapter", C["adapter"]), ("full fine-tune", C["finetuned"])),
                                             shown_acc)):
            yc = y_acc + 112 + i * 66
            label(MG + pad, yc, nm, 34)
            box(tx0, yc - track_h / 2, tw, track_h, SURFACE, 10)
            box(tx0, yc - track_h / 2, tw * v, track_h, c, 10)
            label(MG + w_panel - pad, yc, f"{v:.3f}", 36, "bold", ha="right")

        # file-size panel
        box(MG, y_size, w_panel, h_size, TINT, 16)
        label(MG + pad, y_size + pad + 14, "file size", 30, color=INK2)
        big = h_size - 2 * pad - 10
        small = big * (size[0] / size[1]) ** 0.5
        lab_w, g_lab, g_sq = 150, 20, 36
        group = lab_w + g_lab + small + g_sq + big
        gx = MG + (w_panel - group) / 2
        base = y_size + h_size - pad - 5
        sx = gx + lab_w + g_lab
        bx = sx + small + g_sq
        r_big = big * 0.035
        box(sx, base - small, small, small, C["adapter"], r_big * small / big)
        box(bx, base - big, big, big, C["finetuned"], r_big)
        label(sx - g_lab, base - 46, "adapter", 34, ha="right", va="baseline")
        label(sx - g_lab, base - 4, fmt_mb(size[0]), 36, "bold", ha="right", va="baseline")
        label(bx + 30, base - big + 30, "full fine-tune", 34, color=SURFACE, va="top")
        label(bx + 30, base - big + 78, fmt_mb(size[1]), 38, "bold", SURFACE, va="top")
        save_slide(fig, "extra-adapter")
    box_px = {"adapter": round(small, 1), "full fine-tune": round(big, 1)}
    SOC_STATS["extra-adapter"] = {
        "takeaway": take,
        "accuracy_mean": {sp: {"adapter": rnd(a), "full fine-tune": rnd(f), "adapter_minus_finetune_points":
                               rnd(gaps[sp], 2)} for sp, (a, f) in acc.items()},
        "shown": {"accuracy": {"split": "transfer-v4/test", "values": {"adapter": rnd(shown_acc[0]),
                                                                       "full fine-tune": rnd(shown_acc[1])},
                               "scale": "bars on one scale from 0"},
                  "file_size": "two squares, area proportional to file size (side ~ square root)"},
        "square_side_px": box_px, "square_area_ratio": rnd((big / small) ** 2, 2),
        "checked_not_shown": "decision-v7/test accuracy: checked with transfer-v4/test before the word "
                             "'matches' is used, not drawn",
        "published_file_mb": {"adapter": size[0], "full fine-tune": size[1],
                              "shown": [fmt_mb(size[0]), fmt_mb(size[1])],
                              "runs": {"adapter": [r["id"] for r in ad if r.get("weights_mb")],
                                       "full fine-tune": [r["id"] for r in ft if r.get("weights_mb")]}},
        "size_ratio": rnd(ratio, 2), "size_ratio_shown": shown_ratio,
        "runs": {"adapter": ids(ad), "full fine-tune": ids(ft)}}


def slide_seeds():
    split = "transfer-v4/test"
    keys = ["finetuned", "adapter", "distil", "distil_a1"]
    names = {"finetuned": "Full fine-tune", "adapter": "Adapter", "distil": "Distilled",
             "distil_a1": "Teacher only"}
    per = {k: [metric(r, split) for r in SEEDS[k]] for k in keys}
    means = {k: float(np.mean(v)) for k, v in per.items()}
    spreads = {k: 100 * (max(v) - min(v)) for k, v in per.items()}
    kmax = max(spreads, key=spreads.get)
    gap = 100 * (max(means.values()) - min(means.values()))
    take = f"Same recipe, different seed: up to {spreads[kmax]:.0f} points apart."
    with plt.rc_context(SLIDE_RC):
        fig, top, bottom = slide("The seed moves accuracy\nmore than the method", take, wrap=60)
        ax = _ax(fig, MG + 230, top + 60, SQ - 2 * MG - 230 - 10, bottom - top - 120)
        ys = np.arange(len(keys))[::-1]
        for y, k in zip(ys, keys):
            c = RECIPES[k][3]
            v = per[k]
            ax.plot([min(v), max(v)], [y, y], color=c, lw=4, alpha=0.45, solid_capstyle="round", zorder=2)
            ax.scatter(v, [y] * len(v), s=560, color=c, edgecolor=SURFACE, linewidth=3, zorder=3)
            ax.plot([means[k]] * 2, [y - 0.22, y + 0.22], color=INK, lw=3, zorder=4)
            ax.text(means[k], y + 0.3, f"{means[k]:.3f}", ha="center", va="bottom", fontsize=30, color=INK2)
        ax.set_yticks(ys)
        ax.set_yticklabels([names[k] for k in keys], fontsize=32, color=INK)
        ax.set_ylim(-0.6, len(keys) - 0.25)
        lo = min(min(v) for v in per.values())
        hi = max(max(v) for v in per.values())
        ax.set_xlim(lo - 0.012, hi + 0.012)
        ax.xaxis.set_major_locator(MultipleLocator(0.02))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        dot_axis(ax)
        ax.text(0, 1.03, "accuracy on new questions, one dot per seed", transform=ax.transAxes, fontsize=30,
                color=INK2, va="bottom", ha="left")
        save_slide(fig, "extra-seeds")
    SOC_STATS["extra-seeds"] = {"takeaway": take, "split": split,
                             "per_seed": {names[k]: per[k] for k in keys},
                             "mean": {names[k]: rnd(means[k]) for k in keys},
                             "seed_spread_points": {names[k]: rnd(spreads[k], 2) for k in keys},
                             "largest_spread": {"recipe": names[kmax], "points": rnd(spreads[kmax], 2)},
                             "largest_gap_between_means_points": rnd(gap, 2),
                             "runs": {names[k]: ids(SEEDS[k]) for k in keys}}


def slide_calibration():
    cal = STATS["calibration"]["models"]
    a_, d_ = cal["tino-adapter"], cal["tino-distil"]
    take = (f"Raw calibration error on new sources: {a_['ece_raw_mean']:.3f} with gold labels, "
            f"{d_['ece_raw_mean']:.3f} with half teacher labels.")
    with plt.rc_context(SLIDE_RC):
        fig, top, bottom = slide("Distillation makes the\nprobabilities trustworthy", take)
        side = min(bottom - top - 90, SQ - 2 * MG - 110)
        ax = _ax(fig, (SQ - side) / 2 + 45, top + 10, side, side)   # centred; the shift makes room for the y label
        ax.plot([0, 1], [0, 1], color=INK2, lw=1.5, zorder=1)
        for key, m, lab, xy in (("adapter", a_, "gold labels", (0.66, 0.31)),
                                ("distil", d_, "half teacher", (0.26, 0.72))):
            xs = [b["confidence"] for b in m["bins"]]
            ys = [b["accuracy"] for b in m["bins"]]
            c = RECIPES[key][3]
            ax.plot(xs, ys, color=c, lw=5, marker="o", ms=16, mec=SURFACE, mew=3, zorder=3)
            ax.text(*xy, f"{lab}\nECE {m['ece_raw_mean']:.3f}", fontsize=30, color=INK, va="center", ha="left",
                    linespacing=1.2)
            ax.plot([xy[0] - 0.035, xy[0] - 0.01], [xy[1], xy[1]], color=c, lw=5, solid_capstyle="round")
        ax.text(0.22, 0.975, "on the diagonal: calibrated", ha="left", va="top", fontsize=28, color=MUTED)
        ax.set_xlim(0.2, 1)
        ax.set_ylim(0.2, 1)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
        ax.grid()
        ax.set_axisbelow(True)
        ax.set_xlabel("confidence", fontsize=28, color=INK2)
        ax.set_ylabel("share correct", fontsize=28, color=INK2)
        save_slide(fig, "extra-calibration")
    SOC_STATS["extra-calibration"] = {
        "takeaway": take, "split": STATS["calibration"]["split"], "from": "the calibration figure's numbers",
        "ece_raw_mean": {"tino-adapter": a_["ece_raw_mean"], "tino-distil": d_["ece_raw_mean"]},
        "runs": {"tino-adapter": a_["runs"], "tino-distil": d_["runs"]}}


# Panel system shared by the post images: rounded tint panels in the cover's tile style, a grey label at
# each panel's top left, names regular, values bold, bars as a light track with a rounded coloured fill.
# Coordinates are image pixels from the top left; at 72 dpi a matplotlib display unit is one pixel.
HEAD_BOTTOM, TAKE_TOP, PGAP, PPAD = 224, 998, 38, 32     # visual edges of the headline and the takeaway


def _px():
    from matplotlib.transforms import IdentityTransform
    return IdentityTransform()


def pbox(fig, x, y_top, w, h, color, r=16, z=0):
    from matplotlib.patches import FancyBboxPatch
    r = min(r, w / 2, h / 2)
    fig.patches.append(FancyBboxPatch((x, SQ - y_top - h), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                      transform=_px(), facecolor=color, edgecolor="none", zorder=z))


def ptext(fig, x, y, text, size, weight="normal", color=INK, va="center_baseline", ha="left"):
    return fig.text(x / SQ, _fy(y), text, fontsize=size, fontweight=weight, va=va, ha=ha, color=color)


def text_width(fig, text, size, weight="normal"):
    t = fig.text(0, 0, text, fontsize=size, fontweight=weight)
    w = t.get_window_extent(renderer=fig.canvas.get_renderer()).width
    t.remove()
    return w


def ptrack(fig, x, yc, w, h, frac, color):
    pbox(fig, x, yc - h / 2, w, h, SURFACE, r=h / 3.5)
    if frac > 0:
        pbox(fig, x, yc - h / 2, max(w * frac, h), h, color, r=h / 3.5)


def stack(heights, top=HEAD_BOTTOM + PGAP, gap=PGAP):
    """y positions for panels of the given heights, stacked from top with even gaps."""
    out, y = [], top
    for h in heights:
        out.append((y, h))
        y += h + gap
    return out


def panel(fig, y, h, label, note=None):
    pbox(fig, MG, y, SQ - 2 * MG, h, TINT, z=-1)            # behind any axes drawn on top
    ptext(fig, MG + PPAD, y + PPAD + 14, label, 30, color=INK2)
    if note:
        ptext(fig, MG + PPAD + text_width(fig, label, 30) + 18, y + PPAD + 14, note, 28, color=MUTED)


def bar_rows(fig, y_first, pitch, rows, track_h, name_w, val_w, scale, fmt, desc=None):
    """rows: (name, value, colour). Name left, track on [0, scale], bold value right-aligned in one column."""
    x0 = MG + PPAD + name_w
    w = SQ - 2 * MG - 2 * PPAD - name_w - val_w
    for i, (nm, v, c) in enumerate(rows):
        yc = y_first + i * pitch
        ptext(fig, MG + PPAD, yc, nm, 34)
        ptrack(fig, x0, yc, w, track_h, v / scale, c)
        ptext(fig, SQ - MG - PPAD, yc, fmt(v), 36, "bold", ha="right")
        if desc:
            ptext(fig, MG + PPAD, yc + track_h / 2 + 12, desc[i], 28, color=INK2, va="top")


def slide_training():
    """The README training figure as a square: loss, accuracy and free memory in three panels, one time axis."""
    run = BY_ID[RELEASED_ID]
    d = ROOT / run["dir"]
    log_every = json.load(open(d / "config.json"))["log_every"]
    log = jsonl(d / "train_log.jsonl")
    evals = jsonl(d / "evals.jsonl")
    res = jsonl(d / "resources.jsonl")
    step_min = {r["step"]: r["elapsed_min"] for r in log}
    full, prev = [], 0
    for r in log:                       # the last line covers one leftover step, not a full window
        if r["step"] - prev == log_every:
            full.append(r)
        prev = r["step"]
    x = np.array([r["elapsed_min"] for r in full])
    loss = np.array([r["loss"] for r in full])
    k = 5
    sm = np.convolve(loss, np.ones(k) / k, mode="valid")
    ex = [step_min[e["step"]] for e in evals]
    ey = [e["accuracy"] for e in evals]
    best = max(evals, key=lambda e: (e["accuracy"], e["step"]))
    bx, by = step_min[best["step"]], best["accuracy"]
    rx = np.array([step_min[r["step"]] for r in res])
    free = np.array([r["free_pct"] for r in res])
    blue = C["adapter"]
    with plt.rc_context(dict(SLIDE_RC, **{"xtick.labelsize": 28, "ytick.labelsize": 28})):
        fig, _, _ = slide("One training run on a Mac mini", None)
        axis_room = 56                                   # the shared time axis under the last panel
        top = MG + 68 + PGAP                              # one-line headline
        h = (SQ - MG - 40 - axis_room - top - 2 * PGAP) / 3
        axes = []
        for (y, hh), label in zip(stack([h] * 3, top=top), ["training loss", "accuracy", "free memory"]):
            panel(fig, y, hh, label)
            ax = _ax(fig, MG + PPAD + 78, y + PPAD + 64, SQ - 2 * MG - 2 * PPAD - 78 - 10, hh - PPAD - 64 - 26)
            ax.set_facecolor("none")
            for s_ in ax.spines.values():
                s_.set_visible(False)
            ax.tick_params(length=0, colors=INK2)
            ax.grid(axis="y", color=SURFACE, lw=2.5)
            ax.set_axisbelow(True)
            ax.set_xlim(-2, run["train_minutes"] + 2)
            ax.set_xticks([0, 60, 120, 180])
            axes.append(ax)
        a, b, c = axes
        a.plot(x, loss, color=blue, lw=2, alpha=0.25, solid_capstyle="round")
        a.plot(x[k - 1:], sm, color=blue, lw=5, solid_capstyle="round", solid_joinstyle="round")
        a.set_ylim(0, 1.7)
        a.set_yticks([0.5, 1.5])
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

        b.plot(ex, ey, color=blue, lw=5, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        b.scatter(ex, ey, s=170, color=blue, edgecolor=TINT, lw=3, zorder=3)
        b.annotate(f"{by:.3f}", (bx, by), xytext=(-4, -20), textcoords="offset points", ha="right", va="top",
                   fontsize=32, fontweight="bold", color=INK)
        b.annotate(f"{ey[0]:.3f}", (ex[0], ey[0]), xytext=(20, -2), textcoords="offset points", ha="left",
                   va="center", fontsize=32, fontweight="bold", color=INK)
        b.set_ylim(0.66, 0.82)
        b.set_yticks([0.70, 0.80])
        b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))

        c.step(rx, free, where="post", color=blue, lw=4, solid_capstyle="round")
        c.text(1, 0.04, f"never under {free.min()}%", transform=c.transAxes, ha="right", va="bottom",
               fontsize=32, fontweight="bold", color=INK)
        c.set_ylim(0, 100)
        c.set_yticks([0, 50, 100])
        c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        a.set_xticklabels([])
        b.set_xticklabels([])
        c.tick_params(axis="x", pad=26 + 16)             # tick labels sit just under the panel, not inside it
        c.set_xticklabels(["0", "60", "120", "180 minutes"])
        save_slide(fig, "02-training")
    SOC_STATS["02-training"] = {
        "run": run["id"], "train_minutes": run["train_minutes"],
        "panels": ["training loss", "accuracy", "free memory"],
        "loss": f"{k * log_every}-step average bold, per-{log_every}-step line faint",
        "loss_lines_left_out": [r["step"] for r in log if r not in full],
        "accuracy_labels": {"first": {"step": evals[0]["step"], "acc": rnd(ey[0]), "shown": f"{ey[0]:.3f}"},
                            "kept": {"step": best["step"], "acc": rnd(by), "shown": f"{by:.3f}"}},
        "accuracy_split": "decision-v7/development", "min_free_pct": int(free.min()),
        "runs": [run["id"]]}


def slide_types():
    """The four recipes: accuracy on new questions and the published file size."""
    keys = ["finetuned", "adapter", "distil", "distil_a1"]
    names = {"finetuned": "full fine-tune", "adapter": "adapter", "distil": "distilled",
             "distil_a1": "teacher only"}
    desc = {"finetuned": "retrain the whole model", "adapter": "train a small add-on",
            "distil": "learn from labels and a bigger model", "distil_a1": "learn from the bigger model alone"}
    split = "transfer-v4/test"
    acc = {k: float(np.mean([metric(r, split) for r in SEEDS[k]])) for k in keys}
    size_runs = {k: [r for r in SEEDS[k] if r.get("weights_mb")] for k in keys}
    size = {k: float(np.mean([r["weights_mb"] for r in size_runs[k]])) for k in keys}
    smallest = min(size.values())
    n_small = sum(1 for v in size.values() if v == smallest)
    words = {1: "One", 2: "Two", 3: "Three", 4: "All four"}
    take = (f"{words[n_small]} of the {len(keys)} fit in a {smallest:.0f} MB file." if n_small < len(keys)
            else f"All {len(keys)} fit in a {smallest:.0f} MB file.")
    take = take.replace(" 4 ", " four ")

    def fmt_mb(v):
        return f"{v / 1000:.1f} GB" if v >= 1000 else f"{v:.0f} MB"

    with plt.rc_context(SLIDE_RC):
        fig, _, _ = slide("Four ways to train\na decision model", take, wrap=60)
        pitch, first, track_h = 90, 104, 38
        h_acc = first + (len(keys) - 1) * pitch + track_h / 2 + 12 + 30 + PPAD
        h_size = TAKE_TOP - HEAD_BOTTOM - 3 * PGAP - h_acc
        (ya, ha), (ys, hs) = stack([h_acc, h_size])
        panel(fig, ya, ha, "accuracy on new questions")
        bar_rows(fig, ya + first, pitch, [(names[k], acc[k], RECIPES[k][3]) for k in keys],
                 track_h, 250, 120, 1.0, lambda v: f"{v:.3f}", desc=[desc[k] for k in keys])
        panel(fig, ys, hs, "file size")
        big_k = max(size, key=size.get)
        big = hs - 2 * PPAD
        base = ys + hs - PPAD
        sides = {k: big * (size[k] / size[big_k]) ** 0.5 for k in keys}
        # The small squares with their name and size to the right, then the big square at the right edge
        # with its name and size to its left; bottoms on one baseline. The panel label sits at the top left,
        # clear of the low items.
        big_k = max(size, key=size.get)
        order = [k for k in keys if k != big_k] + [big_k]
        tws = {k: max(text_width(fig, names[k], 28), text_width(fig, fmt_mb(size[k]), 32, "bold")) for k in keys}
        g_in, g_items = 14, 44
        group = sum(sides[k] + g_in + tws[k] for k in order) + g_items * (len(order) - 1)
        x = SQ - MG - PPAD - group
        for k in order:
            if k == big_k:
                tx = x + tws[k]
                ptext(fig, tx, base - 42, names[k], 28, color=INK2, va="baseline", ha="right")
                ptext(fig, tx, base - 2, fmt_mb(size[k]), 32, "bold", va="baseline", ha="right")
                pbox(fig, tx + g_in, base - sides[k], sides[k], sides[k], RECIPES[k][3], r=sides[k] * 0.04)
            else:
                pbox(fig, x, base - sides[k], sides[k], sides[k], RECIPES[k][3], r=max(sides[k] * 0.04, 2))
                tx = x + sides[k] + g_in
                ptext(fig, tx, base - 42, names[k], 28, color=INK2, va="baseline")
                ptext(fig, tx, base - 2, fmt_mb(size[k]), 32, "bold", va="baseline")
            x += sides[k] + g_in + tws[k] + g_items
        save_slide(fig, "03-types")
    SOC_STATS["03-types"] = {
        "takeaway": take, "accuracy_split": split, "accuracy_scale": "tracks from 0 to 1",
        "accuracy_mean": {names[k]: rnd(acc[k]) for k in keys},
        "accuracy_per_seed": {names[k]: [metric(r, split) for r in SEEDS[k]] for k in keys},
        "descriptors": {names[k]: desc[k] for k in keys},
        "published_file_mb": {names[k]: size[k] for k in keys},
        "file_size_runs": {names[k]: ids(size_runs[k]) for k in keys},
        "squares": "area proportional to file size (side ~ square root)",
        "square_side_px": {names[k]: round(sides[k], 1) for k in keys},
        "note": "no 'same accuracy' claim: teacher only is about 5 points lower on trained sources",
        "trained_sources_mean_not_shown": {names[k]: rnd(np.mean([metric(r, 'decision-v7/test') for r in SEEDS[k]]))
                                           for k in keys},
        "runs": {names[k]: ids(SEEDS[k]) for k in keys}}


def slide_speed():
    """0.6B only: deciding against writing the answer, accuracy and seconds per question."""
    sp = STATS["speed"]
    P = sp["points"]
    d6, g6 = P["decision · 0.6B"], P["generative · 0.6B"]
    lead = sp["lead_points_deciding_over_writing"]["0.6B"]
    fast = sp["speedup_writing_to_deciding"]["0.6B"]
    take = f"At 0.6B: {lead:.0f} points more accurate, {fast:.1f}× faster."
    rows = [("decide", d6, C["adapter"]), ("write", g6, C["gen"])]
    sec_scale = math.ceil(max(d6["sec_per_question"], g6["sec_per_question"]) * 10) / 10
    with plt.rc_context(SLIDE_RC):
        fig, _, _ = slide("Deciding beats writing\nthe answer", take, wrap=60)
        h = (TAKE_TOP - HEAD_BOTTOM - 3 * PGAP) / 2
        (ya, ha), (ys, hs) = stack([h, h])
        pitch, track_h = 92, 52
        first = PPAD + 44 + (h - PPAD - 44 - PPAD - pitch) / 2      # centre the two rows below the label
        panel(fig, ya, ha, "accuracy")
        bar_rows(fig, ya + first, pitch, [(n, p_["acc"], c) for n, p_, c in rows], track_h, 160, 120, 1.0,
                 lambda v: f"{v:.3f}")
        panel(fig, ys, hs, "seconds per question", note="shorter is better")
        bar_rows(fig, ys + first, pitch, [(n, p_["sec_per_question"], c) for n, p_, c in rows], track_h, 160, 120,
                 sec_scale, lambda v: f"{v:.2f} s")
        save_slide(fig, "04-speed")
    SOC_STATS["04-speed"] = {
        "takeaway": take, "split": sp["split"], "from": "the speed figure's numbers, 0.6B only",
        "decide": {"acc": d6["acc"], "sec_per_question": d6["sec_per_question"], "runs": d6["runs"]},
        "write": {"acc": g6["acc"], "sec_per_question": g6["sec_per_question"], "runs": g6["runs"]},
        "seconds_scale": [0, sec_scale], "lead_points_0.6B": lead, "times_faster_0.6B": fast}


def social_post():
    SOC.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / "social-square.png", SOC / "01-cover.png")   # the cover is the same image
    print("wrote social/01-cover")
    slide_training()
    slide_types()
    slide_speed()
    slide_adapter()
    slide_seeds()
    slide_calibration()
    STATS["social"] = {"post_images": sorted(p_.name for p_ in SOC.glob("[0-9][0-9]-*.png")),
                       "extra_images": sorted(p_.name for p_ in SOC.glob("extra-*.png")), "size_px": [SQ, SQ],
                       "01-cover": "same image as images/social-square.png", **SOC_STATS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    banner("en")
    banner("zh")
    how_it_works()
    training()
    cost()
    accuracy()
    calibration()
    speed()
    social("square")
    social("landscape")
    render_hand_svgs(["banner", "banner-zh", "how-it-works"])
    render_hand_svgs(["social-square", "social"], scale=1)   # posted as-is: exact pixel sizes
    social_post()
    STATS["_about"] = {"generated_by": "scripts/readme_figures.py", "from": "docs/results.json and runs/",
                       "results_generated": RESULTS["summary"].get("generated")}
    (OUT / "stats.json").write_text(json.dumps(STATS, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote stats.json")


if __name__ == "__main__":
    main()
