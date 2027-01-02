"""Feasibility arithmetic for the draft. Descriptive checks only, no blind or real data."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import product
import json
import math
from statistics import fmean, median

import numpy as np

from .phase1_manifest import ROOT, PAIR, manifest
from .phase1_pair import parameter_counts


@dataclass(frozen=True)
class Recipe:
    model: str
    tune: str
    target: str
    pool: int
    answer: str


def grid():
    return tuple(Recipe(model, tune, target, pool, answer)
                 for model, tune, target, pool in
                 product(("encoder", "decoder", "qwen"), ("adapter", "full"), ("gold", "quarter"), (10, 22))
                 for answer in (("head", "letters") if model == "qwen" else ("head",)))


def model_mean(values):
    """One value per recipe in one complete repeat. Equal models, not equal cells."""
    if set(values) != set(grid()) or any(not math.isfinite(x) for x in values.values()):
        raise ValueError("incomplete or invalid recipe grid")
    groups = defaultdict(list)
    for recipe, value in values.items():
        groups[recipe.model].append(value)
    return fmean(fmean(group) for group in groups.values())


def allocation():
    recipes = grid()
    counts = Counter(r.model for r in recipes)
    matched = Counter((r.tune, r.target, r.pool, r.answer) for r in recipes if r.model in {"encoder", "decoder"})
    if set(matched.values()) != {2} or len(set(recipes)) != 32:
        raise ValueError("unpaired grid")
    choices = len({(r.model, r.tune, r.answer) for r in recipes})
    short = dict(pilot=choices*3*2 + 3*4 + 4, main=4*len(recipes), fixes=3*8,
                 other_encoders=2*4, smaller_pair=2*8, side=4*5*4)
    full = dict(followup_pair=2*5, finalists=2*(3+3+7), starting_recipe=10, larger=2*3)
    s, f = sum(short.values()), sum(full.values())
    return dict(short=short, full=full, short_total=s, full_total=f, total=s+f,
                one_pass_question_slots=4200*s + 15576*f, practice_slots_separate=4*4200,
                main_per_repeat=dict(counts), matched_pairs_at_look=2*len(matched),
                matched_family_runs_at_look=4*len(matched), all_runs_at_look=2*len(recipes),
                direct_repeats_per_start=4, training_combinations=choices)


def static_resources():
    """Tensor storage assuming fp32 body and two fp32 Adam moments. No peak-memory prediction."""
    data = manifest()
    files = json.loads((ROOT / "research/artifacts/pair-files.json").read_text())
    versions = {m["repo"]: m["revision"] for m in data["models"]}
    for repo in PAIR:
        rec = files[repo]
        if rec["revision"] != versions[repo] or rec["reserved"] != {f"[unused{i}]": 50285+i for i in range(5)}:
            raise ValueError("model inventory changed")
    a, b = (files[repo] for repo in PAIR)
    if (a["files"]["tokenizer.json"] != b["files"]["tokenizer.json"] or
            a["files"]["special_tokens_map.json"] != b["files"]["special_tokens_map.json"]):
        raise ValueError("recheck shared tokenizer assumption")
    params = parameter_counts()
    d, f, layers, vocab = 1024, 2624, params["layers"], 50368
    # Embeddings, 4 attention and 3 MLP projections per layer. Embedding/final
    # norms plus all MLP norms and all but the first attention norm. No LM head.
    body = d*vocab + layers*(4*d*d + 3*d*f) + (2*layers+1)*d
    return dict(body_parameters_each=body, fp32_body_bytes=4*body,
                fp32_body_and_trainable_state_bytes=4*body+params["fp32_params_grad_two_moments_bytes"],
                pair_binary_metadata_bytes=sum(r["files"]["pytorch_model.bin"]["bytes"] for r in (a, b)),
                different_tokenizer_wrappers=a["wrapper_sha256"] != b["wrapper_sha256"],
                probe_slots_per_pass=2*32, probe_token_upper_bound_per_pass=2*32*1024)


def _numeric(values, shape):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("invalid, missing or nonnumeric summary")
    return x.astype(float)


def illustrative_spread(repeats):
    """One synthetic two-block diagnostic, matched-family cells only, in points.

    Input is 16 aligned rows of two repeats per recipe, assumed anonymous.
    Returns only pooled within-recipe spread. No identity or blind-system guarantee.
    """
    x = _numeric(repeats, (16, 2))
    if x.min() < 0 or x.max() > 100:
        raise ValueError("accuracy outside range")
    return math.sqrt(float(np.mean((x[:, 0] - x[:, 1])**2))/2)


def collapse_flags(home_points):
    """Input is one specified model/data group in percentage points. Strictly over 20 below median."""
    if not home_points:
        raise ValueError("missing home group")
    _numeric(home_points, (len(home_points),))
    x = [Decimal(str(v)) for v in home_points]
    if min(x) < 0 or max(x) > 100:
        raise ValueError("invalid home accuracy")
    center = median(x)
    return tuple(center - v > 20 for v in x)


def pilot_case(spread, cap_relation, stable_start, clean, middle_rate):
    """Check hypothetical pilot conditions without using or storing financial figures."""
    if spread is not None and (type(spread) not in (float, int) or not math.isfinite(spread) or spread < 0):
        raise ValueError("invalid spread")
    if cap_relation == "over" or stable_start is False or (spread is not None and spread > 3.5):
        return "stop"
    if (spread is None or cap_relation != "under" or stable_start is not True or
            type(clean) is not int or clean < 12 or middle_rate is not True or spread == 2.5):
        return "hold"
    return "propose_revision" if spread > 2.5 else "seek_authorization"


@dataclass(frozen=True)
class Example:
    by_repeat_source: tuple  # Four repeats x eight synthetic sources, advantage in points
    corrected95: tuple
    interval90: tuple
    both_guess: bool = False


def classify(example):
    """Illustrate one accuracy contrast given intervals. Does not estimate the intervals."""
    x = _numeric(example.by_repeat_source, (4, 8))
    l95, h95 = _numeric(example.corrected95, (2,))
    l90, h90 = _numeric(example.interval90, (2,))
    est = float(x.mean())
    if (np.max(abs(x)) > 100 or not l95 <= l90 <= est <= h90 <= h95 or
            type(example.both_guess) is not bool):
        raise ValueError("inconsistent example")
    direction = int(np.sign(est))
    per_source = x.mean(axis=0)
    checks = [*x.mean(axis=1), *((per_source.sum()-per_source)/7),
              per_source[:4].mean(), per_source[4:].mean()]
    gap = (l95 > 0 or h95 < 0) and all(v*direction > 0 for v in checks)
    equivalent = l90 > -2 and h90 < 2 and not example.both_guess
    if (gap and equivalent) or l90 == -2 or h90 == 2:
        status = "hold"
    elif gap:
        status = "directional"
    elif equivalent:
        status = "equivalent"
    else:
        status = "inconclusive"
    return status, direction


def stability(excluding, including):
    if excluding is None or including is None:
        return "hold"
    a, b = classify(excluding), classify(including)
    return a[0] if a == b else "hold"
