"""Independent arithmetic, semantic identity and denominator checks."""
from dataclasses import replace
from itertools import permutations
import math
import unittest

from scripts.phase1_oracle import case, controls, numeric_item, predict
from tino.metrics import summarize
from tino.phase1_scores import Prediction, score_run, Source, plan_digest


def freeze_fixture(x):
    x["expected_digest"] = plan_digest(*(x[k] for k in ("training", "calibration", "evaluation",
                                                        "home_counts", "sources", "probes")))


class Calibration(unittest.TestCase):
    def test_near_ties_use_logit_winner_for_ece(self):
        x = case()
        items = [numeric_item(i, "2") for i in (10, 11)]
        rows = [Prediction(it, it.keys, (("0", 0.0), ("1", gap))) for it, gap in zip(items, (1e-18, -1e-18))]
        x.update(evaluation=items, sources={"2": Source(2)}, probes={}, expected_probe_ids=frozenset(), rows=rows)
        x["expected_evaluation_ids"] = frozenset({"10", "11"})
        freeze_fixture(x)
        scores = score_run(**x)["macro"]
        self.assertEqual((scores["accuracy"], scores["raw_ece"], scores["ece"]), (0.5, 0.0, 0.0))

    def test_legacy_saturation_flagged(self):
        check = controls()["saturation_check"]
        # At beta = ln(19)/10 the 200 moderate correct answers offset a
        # badly wrong outlier up to its exp(-100 beta) residual.
        self.assertLess(abs(check["independent"] - 10/math.log(19)), 1e-5)
        self.assertFalse(check["agree"])
        self.assertGreater(check["uncapped_nll_legacy"], check["uncapped_nll_independent"])
        x = case()
        x["calibration"] = [numeric_item(i, "0", str(int(i == 300))) for i in range(100, 301)]
        x["fit_rows"] = [Prediction(i, i.keys, (("0", 100 if i.gold == "1" else 10), ("1", 0)))
                         for i in x["calibration"]]
        x["home_counts"] = {"0": 201}
        x["expected_calibration_ids"] = frozenset(map(str, range(100, 301)))
        freeze_fixture(x)
        with self.assertRaisesRegex(ValueError, "optimizers disagree"):
            score_run(**x)

    def test_every_order_as_canonical(self):
        x = case()
        for k in (2, 3, 4):
            original = numeric_item(14, "2", gold="1", k=k)
            for ordered_options in permutations(original.options):
                item = replace(original, options=ordered_options)
                orders = [item.keys[j:]+item.keys[:j] for j in range(min(3, k))]
                x.update(evaluation=[item], sources={"2": Source(1)}, probes={item.uid: tuple(orders[1:])},
                         expected_probe_ids=frozenset({"14"}), expected_evaluation_ids=frozenset({"14"}),
                         rows=[predict(item, order, "1") for order in orders])
                freeze_fixture(x)
                expected = score_run(**x)["macro"]
                self.assertEqual((expected["accuracy"], expected["right_every_order"], expected["changed"]), (1, 1, 0))

    def test_oracle(self):
        report = controls()["constant_semantic_choice"]
        self.assertEqual((report["n_calibration"], report["n_evaluation"], report["n_probed"]), (4, 4, 4))
        for t in (report["temperature"], report["independent_temperature"]):
            self.assertLess(abs(t - 2), 1e-5)
        # Four binary trials. P(correct class 0) is 3/4, while raw p is 9/10.
        expected = dict(raw_brier=0.42, brier=0.375, raw_ece=0.15, ece=0, accuracy=0.75,
                        right=0.5, guess=0.5, changed=0, right_every_order=0.75)
        for key, value in expected.items():
            self.assertLess(abs(report["macro"][key] - value), 1e-5, key)
        self.assertTrue(report["sources"]["1"]["constant_class"])
        self.assertEqual(report["sources"]["1"]["commonest_raw"], 0.75)
        ref = summarize([dict(logits=(math.log(9), 0), label=x, qtype="0") for x in (0, 0, 0, 1)], T=2)
        self.assertAlmostEqual(ref["brier"], report["macro"]["brier"], places=7)

    def test_wrong_and_position_controls(self):
        report = controls()
        first, wrong = report["first_position"], report["consistently_wrong"]
        self.assertEqual((first["right_every_order"], first["changed"]), (0, 1))
        self.assertEqual((wrong["right_every_order"], wrong["changed"]), (0, 0))
        self.assertEqual(wrong["accuracy"], 0)
        self.assertGreater(wrong["raw_brier"], first["raw_brier"])
        problem = case()
        problem["rows"] = [predict(p.item, p.order, p.order[0]) for p in problem["rows"]]
        result = score_run(**problem)["sources"]["1"]
        self.assertTrue(result["always_first"])
        self.assertFalse(result["constant_class"])

    def test_multiclass(self):
        x = case()
        item = numeric_item(10, "2", k=3)
        orders = (item.keys, ("1", "0", "2"), ("2", "1", "0"))
        values = tuple(zip(item.keys, map(math.log, (0.5, 0.3, 0.2))))
        x.update(evaluation=[item], sources={"2": Source(1)}, probes={item.uid: orders[1:]},
                 expected_probe_ids=frozenset({"10"}), expected_evaluation_ids=frozenset({"10"}),
                 rows=[Prediction(item, order, values[::-1]) for order in orders])
        freeze_fixture(x)
        result = score_run(**x)["macro"]
        self.assertAlmostEqual(result["raw_brier"], 0.38)
        self.assertAlmostEqual(result["raw_ece"], 0.5)
        self.assertEqual((result["right_every_order"], result["changed"]), (1, 0))
        x["rows"][-1] = predict(item, orders[-1], "1")
        result = score_run(**x)["macro"]
        self.assertEqual((result["accuracy"], result["right_every_order"], result["changed"]), (1, 0, 1))

    def test_macro_unequal_size(self):
        x = case()
        item = numeric_item(12, "2", gold="1")
        x["evaluation"].append(item)
        x["sources"]["2"] = Source(1)
        x["probes"][item.uid] = (item.keys[::-1],)
        x["expected_probe_ids"] = frozenset({"5", "6", "7", "8", "12"})
        x["expected_evaluation_ids"] = frozenset({"5", "6", "7", "8", "12"})
        x["rows"].extend([predict(item), predict(item, item.keys[::-1])])
        freeze_fixture(x)
        y = score_run(**x)
        self.assertEqual(y["macro"]["accuracy"], 0.375)
        self.assertEqual(y["macro"]["right"], 0.25)
        self.assertEqual(y["macro"]["right_every_order"], 0.375)
        self.assertAlmostEqual(y["macro"]["raw_brier"], (0.42+1.62)/2)
        self.assertNotEqual(y["macro"]["accuracy"], 3/5)
        self.assertAlmostEqual(y["temperature"], 2, places=5)

    def test_subset_without_denominator_change(self):
        problem = case()
        problem["probes"] = {"8": (("1", "0"),)}
        problem["expected_probe_ids"] = frozenset({"8"})
        problem["rows"] = [p for p in problem["rows"] if p.item.uid == "8" or p.order == p.item.keys]
        freeze_fixture(problem)
        report = score_run(**problem)
        self.assertEqual((report["n_probed"], report["n_evaluation"]), (1, 4))
        self.assertEqual(report["macro"]["accuracy"], 0.75)
        self.assertEqual(report["macro"]["right_every_order"], 0)
        problem["rows"][0] = predict(problem["rows"][0].item, best="1")
        flags = score_run(**problem)["sources"]["1"]
        self.assertTrue(flags["probe_constant_class"])
        self.assertFalse(flags["constant_class"])
        problem["rows"][-1] = predict(problem["rows"][-1].item, ("1", "0"), "1")
        flags = score_run(**problem)["sources"]["1"]
        self.assertTrue(flags["probe_always_first"])
        self.assertFalse(flags["always_first"])
        problem["probes"] = {}
        problem["expected_probe_ids"] = frozenset()
        freeze_fixture(problem)
        problem["rows"] = [p for p in problem["rows"] if p.order == p.item.keys]
        result = score_run(**problem)
        self.assertNotIn("right_every_order", result["macro"])
        self.assertFalse(result["sources"]["1"]["always_first"])
        self.assertNotIn("probe_always_first", result["sources"]["1"])

    def test_independent_of_record_order_and_shift(self):
        x = case()
        expected = score_run(**x)
        x["rows"].reverse()
        x["fit_rows"].reverse()
        self.assertEqual(score_run(**x), expected)
        for field in ("fit_rows", "rows"):
            x[field] = [replace(p, scores=tuple((k, v + 37) for k, v in p.scores)) for p in x[field]]
        shifted = score_run(**x)
        self.assertLess(abs(shifted["temperature"] - expected["temperature"]), 1e-5)
        self.assertLess(abs(shifted["macro"]["brier"] - expected["macro"]["brier"]), 1e-5)


class RejectInvalid(unittest.TestCase):
    def test_frozen_content_with_same_ids(self):
        for name, rows in (("training", None), ("calibration", "fit_rows"), ("evaluation", "rows")):
            x = case()
            first = x[name][0]
            swapped = replace(first, prompt="0000")
            x[name][0] = swapped
            if rows:
                x[rows] = [replace(p, item=swapped) if p.item == first else p for p in x[rows]]
            with self.assertRaisesRegex(ValueError, "frozen"):
                score_run(**x)
        x = case()
        with self.assertRaisesRegex(ValueError, "frozen"):
            score_run(**dict(x, sources={"1": Source(4, ("0", "1"), False)}))

    def test_changed_valid_probe_order(self):
        x = case()
        i = numeric_item(12, "2", k=3)
        a, b, c = ("1", "2", "0"), ("2", "1", "0"), ("0", "2", "1")
        x.update(evaluation=[i], sources={"2": Source(1)}, probes={"12": (a, b)},
                 expected_probe_ids=frozenset({"12"}), expected_evaluation_ids=frozenset({"12"}))
        freeze_fixture(x)
        x.update(probes={"12": (a, c)}, rows=[predict(i, o) for o in (i.keys, a, c)])
        with self.assertRaisesRegex(ValueError, "frozen"):
            score_run(**x)

    def test_substitution_with_identical_denominators(self):
        for field, predictions in (("calibration", "fit_rows"), ("evaluation", "rows")):
            x = case()
            item = replace(x[field][0], uid="999")
            x[predictions] = [replace(p, item=item) if p.item == x[field][0] else p for p in x[predictions]]
            x[field][0] = item
            with self.assertRaisesRegex(ValueError, "inventory"):
                score_run(**x)

    def test_omitted_training_and_probe_ids(self):
        x = case()
        with self.assertRaisesRegex(ValueError, "training draw"):
            score_run(**dict(x, expected_training_ids=("0", "55")))
        x["rows"] = [r for r in x["rows"] if r.order == r.item.keys]
        with self.assertRaisesRegex(ValueError, "different probes"):
            score_run(**dict(x, probes={}))

    def test_denominators(self):
        x = case()
        for field in ("rows", "fit_rows", "calibration", "training", "evaluation"):
            for bad in (x[field][:-1], x[field] + [x[field][0]], []):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    score_run(**dict(x, **{field: bad}))
        for bad in (dict(home_counts={"1": 4}), dict(home_counts={"0": 2}), dict(sources={"1": Source(3)}),
                    dict(sources={}), dict(probes={}), dict(probes={"99": (("1", "0"),)})):
            with self.assertRaises(ValueError):
                score_run(**dict(x, **bad))

    def test_ties_and_incomplete_choices(self):
        x = case()
        for field in ("rows", "fit_rows"):
            for values in ((("0", 0), ("1", 0)), (("0", 0), ("1", math.inf)), (("0", math.nan), ("1", 1)),
                           (("0", 1),), (("0", 1), ("0", 2)), (("0", 2), ("1", 0), ("2", 4))):
                bad = [replace(x[field][0], scores=values)] + x[field][1:]
                with self.subTest(field=field), self.assertRaises(ValueError):
                    score_run(**dict(x, **{field: bad}))

    def test_missing_class_and_wrong_semantics(self):
        with self.assertRaises(ValueError):
            Source(3, (), True)
        x = case()
        for classes in (("0", "1", "2"), ("1", "2")):
            with self.assertRaises(ValueError):
                score_run(**dict(x, sources={"1": Source(4, classes, True)}))
        altered = [replace(i, gold="0") for i in x["evaluation"]]
        x["evaluation"] = altered
        freeze_fixture(x)
        with self.assertRaisesRegex(ValueError, "missing class"):
            score_run(**dict(x, evaluation=altered,
                             rows=[predict(i, order) for i in altered for order in (i.keys, i.keys[::-1])]))

    def test_leaked_evidence(self):
        x = case()
        for field in ("training", "evaluation"):
            for feature in ("uid", "document", "content", "shingles"):
                item = replace(x[field][0], **{feature: getattr(x["calibration"][0], feature)})
                with self.assertRaisesRegex(ValueError, "overlapping splits"):
                    score_run(**dict(x, **{field: [item] + x[field][1:]}))
        with self.assertRaisesRegex(ValueError, "source leakage"):
            score_run(**dict(x, sources={"0": Source(4)}))
        with self.assertRaisesRegex(ValueError, "altered"):
            score_run(**dict(x, rows=[replace(x["rows"][0], item=x["calibration"][0])] + x["rows"][1:]))

    def test_boundary_fit(self):
        x = case()
        for consistent in (True, False):
            changed = [predict(i, best=i.gold if consistent else str(1-int(i.gold))) for i in x["calibration"]]
            with self.assertRaisesRegex(ValueError, "interior"):
                score_run(**dict(x, fit_rows=changed))

    def test_incomplete_probes(self):
        x = case()
        for orders in ((), (("0", "1"),), (("1", "0"), ("1", "0")), (("1", "1"),), (("1", "2"),)):
            with self.assertRaises(ValueError):
                score_run(**dict(x, probes={"5": orders}, expected_probe_ids=frozenset({"5"})))
        item = numeric_item(12, "2")
        x["evaluation"].append(item)
        x["sources"]["2"] = Source(1)
        x["rows"].append(predict(item))
        x["expected_evaluation_ids"] = frozenset({"5", "6", "7", "8", "12"})
        freeze_fixture(x)
        with self.assertRaisesRegex(ValueError, "coverage"):
            score_run(**x)
