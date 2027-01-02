"""Deterministic controls only. The declared sensitivity draw is a separate command."""
from dataclasses import replace
import math
import unittest

import numpy as np

from scripts.phase1_measure import decisions, scalar, wilson, HALF_WIDTH
from tino.phase1_measurement import (allocation, classify, collapse_flags, Example, grid, illustrative_spread,
                                     model_mean, pilot_case, stability, static_resources)


def example(x, wide, narrow, both_guess=False):
    return Example(((x,)*8,)*4, wide, narrow, both_guess)


class Design(unittest.TestCase):
    def test_ledger_counts(self):
        a = allocation()
        self.assertEqual((a["short_total"], a["full_total"], a["total"]), (320, 52, 372))
        self.assertEqual((a["one_pass_question_slots"], a["practice_slots_separate"]), (2153952, 16800))
        self.assertEqual((a["training_combinations"], a["direct_repeats_per_start"]), (8, 4))
        self.assertEqual(a["main_per_repeat"], {"encoder": 8, "decoder": 8, "qwen": 16})
        self.assertEqual((a["all_runs_at_look"], a["matched_family_runs_at_look"], a["matched_pairs_at_look"]),
                         (64, 32, 16))
        self.assertEqual((a["short"]["pilot"], a["short"]["main"]), (64, 128))

    def test_crossing_and_equal_weight(self):
        cells = grid()
        self.assertEqual(len(set(cells)), 32)
        for encoder in (r for r in cells if r.model == "encoder"):
            self.assertIn(replace(encoder, model="decoder"), cells)
        for key, levels in (("pool", (10, 22)), ("target", ("gold", "quarter")), ("tune", ("adapter", "full"))):
            for value in levels:
                by_level = [r for r in cells if getattr(r, key) == value]
                self.assertEqual(len(by_level), 16)
                self.assertEqual([sum(r.model == m for r in by_level) for m in ("encoder", "decoder", "qwen")],
                                 [4, 4, 8])
        qwen = {r: float(r.model == "qwen") for r in cells}
        self.assertEqual(model_mean(qwen), 1/3)
        self.assertEqual(sum(qwen.values())/len(cells), 1/2)
        qwen.pop(cells[0])
        with self.assertRaises(ValueError):
            model_mean(qwen)

    def test_static_resources(self):
        x = static_resources()
        self.assertEqual(x["body_parameters_each"], 394781696)
        self.assertEqual(x["fp32_body_and_trainable_state_bytes"], 1717350400)
        self.assertEqual(x["pair_binary_metadata_bytes"], 3167169340)
        self.assertTrue(x["different_tokenizer_wrappers"])
        self.assertEqual(x["probe_token_upper_bound_per_pass"], 65536)

    def test_blind_statistic_returns_only_spread(self):
        pairs = [[40+i, 42+i] for i in range(16)]
        v = illustrative_spread(pairs)
        self.assertIsInstance(v, float)
        self.assertAlmostEqual(v, math.sqrt(2))
        self.assertEqual(v, illustrative_spread([[b+1, a+1] for a, b in reversed(pairs)]))
        for bad in (pairs[:15], pairs+pairs, [[40, math.nan]]*16, [[1, -2]]*16):
            with self.assertRaises(ValueError):
                illustrative_spread(bad)


class Boundaries(unittest.TestCase):
    def test_collapse_strictly_more_than_twenty(self):
        self.assertEqual(collapse_flags([50.1, 70.1, 70.1]), (False, False, False))
        self.assertEqual(collapse_flags([50.09, 70.1, 70.1]), (True, False, False))
        self.assertEqual(collapse_flags([50, 68, 74, 92]), (True, False, False, False))
        for bad in ([], [71, math.nan], [78, None], [101], [-1]):
            with self.assertRaises(ValueError):
                collapse_flags(bad)

    def test_pilot_boundaries(self):
        args = dict(spread=1.72, cap_relation="under", stable_start=True, clean=12, middle_rate=True)
        self.assertEqual(pilot_case(**args), "seek_authorization")
        for x, label in ((2.5, "hold"), (2.51, "propose_revision"), (3.5, "propose_revision"), (3.51, "stop")):
            self.assertEqual(pilot_case(**dict(args, spread=x)), label)
        for field in (dict(clean=11), dict(middle_rate=False), dict(stable_start=None), dict(cap_relation="equal"),
                      dict(spread=None), dict(clean=None)):
            self.assertEqual(pilot_case(**dict(args, **field)), "hold")
        for field in (dict(stable_start=False), dict(cap_relation="over"), dict(spread=5, clean=None)):
            self.assertEqual(pilot_case(**dict(args, **field)), "stop")

    def test_clear_and_overlap(self):
        for side in (-1, 1):
            good = example(side*3, (3*side-2, 3*side+2), (3*side-1, 3*side+1))
            self.assertEqual(classify(good), ("directional", side))
        for x, label in ((example(0, (-4, 4), (-1, 1)), "equivalent"),
                         (example(0, (-4, 4), (-1, 1), True), "inconclusive"),
                         (example(1, (0, 4), (0.25, 3)), "inconclusive"),
                         (example(1, (0.2, 1.9), (0.5, 1.5)), "hold"),
                         (example(0, (-4, 4), (-2, 1)), "hold")):
            self.assertEqual(classify(x)[0], label)
        with self.assertRaisesRegex(ValueError, "inconsistent example"):
            classify(example(1, (0, 4), (-0.5, 3)))  # Non-nested control

    def test_sign_failures(self):
        good = example(3, (0.25, 12), (0.5, 11))
        for bad in (((-1,)*8,) + ((5,)*8,)*3, ((0,)*8,) + ((5,)*8,)*3,
                    ((-1,)*4 + (7,)*4,)*4, ((20, -1, -1, -1, 1, 1, 1, 0),)*4):
            self.assertEqual(classify(replace(good, by_repeat_source=bad))[0], "inconclusive")
        for changed in (dict(by_repeat_source=((3,)*8,)*3), dict(interval90=(4, 3)), dict(both_guess=None)):
            with self.assertRaises(ValueError):
                classify(replace(good, **changed))

    def test_collapse_sensitivity(self):
        a = example(3, (1, 5), (2.2, 4))
        self.assertEqual(stability(a, a), "directional")
        for b in (None, example(-3, (-5, -1), (-4, -2.2)), example(2.1, (-1, 5), (0, 4))):
            self.assertEqual(stability(a, b), "hold")
        self.assertEqual(stability(example(0.5, (-2, 2), (-1, 1)), example(-0.5, (-2, 2), (-1, 1))), "hold")


class Synthetic(unittest.TestCase):
    def test_wilson(self):
        self.assertEqual(wilson(0, 1000)["interval95"], [0.0, 0.003827])
        self.assertEqual(wilson(500, 1000)["interval95"], [0.46907, 0.53093])
        with self.assertRaises(ValueError):
            wilson(2, 1)

    def test_trigger_signs(self):
        for advantage, outcome in ((-5, -1), (0, 0), (5, 1)):
            y = np.full((4, 1, 8), advantage)
            self.assertEqual(decisions(y).tolist(), [outcome])
            self.assertEqual(scalar(y[:, 0, :].tolist()), outcome)
        self.assertEqual(decisions(np.full((4, 1, 8), HALF_WIDTH)).tolist(), [0])
        for values in ([25, -1, -1, -1, 1, 1, 1, 0], [-1]*4+[9]*4):
            y = np.array([[values]]*4)
            self.assertEqual(decisions(y).tolist(), [0])
        y = np.array([[[10]*8]]*3 + [[[-1]*8]])
        self.assertEqual(decisions(y).tolist(), [0])
