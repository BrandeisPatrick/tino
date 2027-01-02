"""Synthetic scoring controls with analytic targets. No data or model access."""
import json
from math import log

from tino.phase1_pair import Item, normalized_fingerprints
from tino.phase1_scores import Prediction, score_run, Source, temperature_audit, plan_digest


def numeric_item(n, source, gold="0", k=2):
    content, shingles = normalized_fingerprints(" ".join(str(20*n+j) for j in range(15)))
    return Item(str(n), str(n), source, str(n),
                tuple((str(i), f"{n}/{i}") for i in range(k)), gold, content, shingles)


def predict(item, order=None, best="0"):
    return Prediction(item, item.keys if order is None else order,
                      tuple((key, log(9) if key == best else 0.0) for key in item.keys))


def case():
    home = [numeric_item(0, "0")]
    fit = [numeric_item(i, "0", str(int(i == 4))) for i in range(1, 5)]
    test = [numeric_item(i, "1", str(int(i == 8))) for i in range(5, 9)]
    probes = {it.uid: (it.keys[::-1],) for it in test}
    home_counts, sources = {"0": 4}, {"1": Source(4, ("0", "1"), True)}
    frozen = plan_digest(home, fit, test, home_counts, sources, probes)
    return dict(training=home, calibration=fit, evaluation=test, fit_rows=[predict(it) for it in fit],
                rows=[predict(it, order) for it in test for order in (it.keys, it.keys[::-1])],
                home_counts=home_counts, sources=sources, probes=probes, expected_digest=frozen,
                expected_training_ids=("0",), expected_probe_ids=frozenset({"5", "6", "7", "8"}),
                expected_calibration_ids=frozenset({"1", "2", "3", "4"}),
                expected_evaluation_ids=frozenset({"5", "6", "7", "8"}))


def controls():
    problem = case()
    scores = score_run(**problem)
    first = [predict(p.item, p.order, p.order[0]) for p in problem["rows"]]
    wrong = [predict(p.item, p.order, "1" if p.item.gold == "0" else "0") for p in problem["rows"]]
    extreme = [dict(logits=(10.0, 0.0), label=0)] * 200 + [dict(logits=(100.0, 0.0), label=1)]
    return dict(scope="synthetic only", constant_semantic_choice=scores,
                saturation_check=temperature_audit(extreme),
                first_position=score_run(**dict(problem, rows=first))["macro"],
                consistently_wrong=score_run(**dict(problem, rows=wrong))["macro"])


if __name__ == "__main__":
    print(json.dumps(controls(), indent=2, sort_keys=True, allow_nan=False))
