"""Offline scoring reference for synthetic fixtures. Does not open any data or model."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from statistics import fmean

import numpy as np

from .metrics import fit_temperature, softmax
from .phase1_pair import Item, disjoint, index, item_identity, ordered_values


@dataclass(frozen=True)
class Source:
    n: int
    # Only declare a class inventory when the same labels really do mean the same thing.
    classes: tuple = ()
    balanced_accuracy: bool = False

    def __post_init__(self):
        if type(self.n) is not int or self.n < 1 or type(self.balanced_accuracy) is not bool:
            raise ValueError("invalid source denominator")
        if (self.classes or self.balanced_accuracy) and (
                len(self.classes) < 2 or len(set(self.classes)) != len(self.classes)):
            raise ValueError("missing or ambiguous semantic classes")


@dataclass(frozen=True)
class Prediction:
    item: Item                 # Frozen canonical item, independently supplied in the draw
    order: tuple               # Display order of semantic IDs at prediction time
    scores: tuple              # (semantic ID, logit) pairs


def _validated(rows, expected, probes):
    planned = {}
    for uid, item in expected.items():
        planned[uid, item.keys] = item
    for uid, orders in probes.items():
        if uid not in expected:
            raise ValueError("probe outside draw")
        item = expected[uid]
        if len(orders) != (1 if len(item.keys) == 2 else 2):
            raise ValueError("wrong number of additional orders")
        for order in orders:
            if len(order) != len(item.keys) or set(order) != set(item.keys) or (uid, order) in planned:
                raise ValueError("invalid or duplicate planned order")
            planned[uid, order] = item
    result = {}
    for row in rows:
        key = row.item.uid, row.order
        if key in result or planned.get(key) != row.item:
            raise ValueError("unplanned, repeated or altered prediction")
        logits = ordered_values(row.order, row.scores)
        if logits.count(max(logits)) != 1:
            raise ValueError("tied top score requires a tie policy")
        result[key] = dict(logits=logits, label=row.order.index(row.item.gold),
                           choice=row.order[logits.index(max(logits))])
    if result.keys() != planned.keys():
        raise ValueError("incomplete predictions")
    return result


def temperature_audit(calibration):
    """Compare the existing NLL fit with a derivative root using unclipped likelihood.

    The existing search uses 0.1 to 25. Boundary optima and disagreements are
    flagged for review. These are engineering checks, not a new scientific rule.
    """
    def slope(beta):
        def derivative(p):
            z = np.asarray(p["logits"], dtype=np.float64)
            return float(np.dot(softmax(z - z.max(), 1/beta), z - z[p["label"]]))
        return fmean(derivative(p) for p in calibration)

    def nll(t):
        def loss(p):
            z = np.asarray(p["logits"], dtype=np.float64)
            return float(np.logaddexp.reduce((z - z[p["label"]])/t))
        return fmean(loss(p) for p in calibration)

    lo, hi = 1/25, 1/0.1
    if not slope(lo) < 0 < slope(hi):
        raise ValueError("no identified interior temperature in the legacy range")
    for _ in range(60):
        mid = (lo + hi) / 2
        if slope(mid) > 0:
            hi = mid
        else:
            lo = mid
    reference = 2/(lo + hi)
    legacy = fit_temperature(calibration)
    if not all(math.isfinite(i) for i in (legacy, reference, nll(legacy), nll(reference))):
        raise ValueError("invalid fit")
    return dict(legacy=float(legacy), independent=reference,
                uncapped_nll_legacy=nll(legacy), uncapped_nll_independent=nll(reference),
                agree=bool(abs(legacy-reference) < 1e-5))


def _temperature(calibration):
    check = temperature_audit(calibration)
    if not check["agree"]:
        raise ValueError("temperature optimizers disagree")
    return check["legacy"], check["independent"]


def _probability_scores(preds, temperature):
    brier, bins = [], defaultdict(list)
    edges = np.linspace(0, 1, 16)
    for p in preds:
        prob = softmax(p["logits"], temperature)
        if not np.isfinite(prob).all() or not math.isclose(float(prob.sum()), 1):
            raise ValueError("invalid probabilities")
        y = p["label"]
        brier.append(math.fsum((float(v) - int(j == y)) ** 2 for j, v in enumerate(prob)))
        conf = float(prob.max())
        bucket = int(np.searchsorted(edges, conf, side="left"))
        # Softmax can round distinct logits to equal probabilities.
        bins[bucket].append(int(np.argmax(p["logits"]) == y) - conf)
    return {"brier": fmean(brier), "ece": math.fsum(abs(math.fsum(x)) for x in bins.values()) / len(preds)}


def _by_source(items, results, spec, probes, temperature):
    preds = [results[it.uid, it.keys] for it in items]
    correct = [int(p["choice"] == it.gold) for it, p in zip(items, preds)]
    raw = _probability_scores(preds, 1)
    scaled = _probability_scores(preds, temperature)
    score = dict(n=len(items), accuracy=fmean(correct), raw_brier=raw["brier"],
                 brier=scaled["brier"], raw_ece=raw["ece"], ece=scaled["ece"],
                 guess=fmean(1/len(it.keys) for it in items))
    if spec.classes:
        if any(set(item.keys) != set(spec.classes) for item in items):
            raise ValueError("unexpected class inventory")
        counts = Counter(item.gold for item in items)
        if set(counts) != set(spec.classes):
            raise ValueError("missing class in evaluation")
        hits = Counter(it.gold for it, ok in zip(items, correct) if ok)
        score["balanced_accuracy"] = fmean(hits[k]/counts[k] for k in spec.classes)
        score["commonest_raw"] = max(counts.values()) / len(items)
        choices = {results[item.uid, order]["choice"] for item in items
                   for order in (item.keys, *probes.get(item.uid, ()))}
        score["constant_class"] = len(choices) == 1
    score["right"] = score["balanced_accuracy"] if spec.balanced_accuracy else score["accuracy"]
    all_right, changed = [], []
    for it in items:
        if it.uid in probes:
            choices = [results[it.uid, order]["choice"] for order in (it.keys, *probes[it.uid])]
            all_right.append(int(all(k == it.gold for k in choices)))
            changed.append(int(len(set(choices)) > 1))
    score["n_probed"] = len(all_right)
    score["always_first"] = all(results[it.uid, o]["choice"] == o[0]
                                for it in items for o in (it.keys, *probes.get(it.uid, ())))
    if all_right:
        subset = [it for it in items if it.uid in probes]
        choices = [(results[it.uid, o]["choice"], o[0]) for it in subset for o in (it.keys, *probes[it.uid])]
        score["probe_always_first"] = all(k == first for k, first in choices)
        if spec.classes:
            score["probe_constant_class"] = len({k for k, _ in choices}) == 1
        score["right_every_order"], score["changed"] = fmean(all_right), fmean(changed)
    return score


def plan_digest(training, calibration, evaluation, home_counts, sources, probes):
    """Record independently before receiving predictions. Keep real digests in approved storage."""
    metadata = {"training": [item_identity(i) for i in training],
                "calibration": sorted(item_identity(i) for i in calibration),
                "evaluation": sorted(item_identity(i) for i in evaluation),
                "home_counts": home_counts, "sources": {k: asdict(v) for k, v in sources.items()},
                "probes": probes}
    return sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def score_run(training, calibration, evaluation, fit_rows, rows, *, home_counts, sources, probes,
              expected_training_ids, expected_probe_ids, expected_calibration_ids, expected_evaluation_ids,
              expected_digest):
    """One temperature on home-only calibration, source-macro metrics on a distinct draw.

    All expected IDs, sources, counts, semantics and planned permutations must be
    supplied outside the prediction stream. This function cannot certify their origin.
    """
    training, calibration, evaluation = tuple(training), tuple(calibration), tuple(evaluation)
    disjoint(training, calibration, evaluation)
    if tuple(it.uid for it in training) != expected_training_ids:
        raise ValueError("different training draw")
    if frozenset(probes) != expected_probe_ids or not isinstance(expected_probe_ids, frozenset):
        raise ValueError("different probes")
    fit, test = index(calibration), index(evaluation)
    for actual, ids in ((fit, expected_calibration_ids), (test, expected_evaluation_ids)):
        if not isinstance(ids, frozenset) or frozenset(actual) != ids:
            raise ValueError("different calibration or evaluation inventory")
    if set(home_counts) != {it.source for it in training} or set(home_counts) & set(sources):
        raise ValueError("source leakage or missing home source")
    if not all(type(n) is int and n > 0 for n in home_counts.values()):
        raise ValueError("invalid calibration denominator")
    if dict(Counter(it.source for it in calibration)) != home_counts:
        raise ValueError("wrong calibration sources or counts")
    if dict(Counter(it.source for it in evaluation)) != {s: spec.n for s, spec in sources.items()}:
        raise ValueError("wrong evaluation sources or counts")
    fit_results = _validated(fit_rows, fit, {})
    results = _validated(rows, test, probes)
    if plan_digest(training, calibration, evaluation, home_counts, sources, probes) != expected_digest:
        raise ValueError("frozen contents, source policy or probe orders changed")
    temperature, reference = _temperature([fit_results[it.uid, it.keys] for it in calibration])
    groups = defaultdict(list)
    for it in evaluation:
        groups[it.source].append(it)
    scores = {s: _by_source(groups[s], results, spec, probes, temperature) for s, spec in sources.items()}
    metrics = ["right", "accuracy", "guess", "raw_brier", "brier", "raw_ece", "ece"]
    if probes:
        if any(not score["n_probed"] for score in scores.values()):
            raise ValueError("incomplete probe coverage across sources")
        metrics += ["right_every_order", "changed"]
    macro = {metric: fmean(score[metric] for score in scores.values()) for metric in metrics}
    return dict(temperature=temperature, independent_temperature=reference,
                n_calibration=len(fit), n_evaluation=len(test), n_probed=len(probes),
                sources=scores, macro=macro)
