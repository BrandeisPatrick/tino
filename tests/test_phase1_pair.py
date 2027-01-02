"""All fixtures in this file are artificial. No examples, tokenizers or model states."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

import numpy as np

from tino.format import Encoder
from tino.phase1_manifest import audit, manifest, ROOT, PAIR, training_pins
from tino.phase1_pair import (Item, disjoint, grouped_update, metadata_check, normalized_fingerprints,
                              paired_draw, parameter_counts, teacher_batch, teacher_revision, TeacherRecord, teacher_vector,
                              token_mask, validate_lengths)


def fixture(n, size=3):
    content, shingles = normalized_fingerprints(" ".join(str(100*n+i) for i in range(15)))
    return Item(str(n), str(n), "s", str(n),
                tuple((str(i), f"{n}/{i}") for i in range(size)), "0", content, shingles)


class Inventory(unittest.TestCase):
    def test_scope(self):
        d = manifest()
        report = audit(d)
        self.assertEqual(report["roles"], dict(usual10=10, varied22=22, open_test=8, locked_test=8))
        self.assertEqual((report["sources"], report["training_sources"], report["training_pins"]), (44, 28, 27))
        self.assertEqual(report["all_manifest_rights"]["unclear"], 10)
        self.assertEqual(report["all_historical_rights"]["unclear"], 9)
        self.assertEqual(report["historical_adjustments"], ["PAWS"])
        self.assertEqual(report["training_rights"], {"free": 13, "share-alike": 4, "unclear": 7, "none stated": 4})
        self.assertEqual(report["eligibility"], "unverified")
        self.assertEqual(report["required_human_inspections"], 132)
        self.assertNotIn("github:", str(training_pins(d)))
        self.assertEqual({s["repo"] for s in d["sources"] if "locked_test" in s["roles"]}
                         & {r for r, _ in training_pins(d)}, {"coastalcph/lex_glue"})

    def test_corrupt_manifest(self):
        for field in (dict(roles=["usual10", "locked_test"]), dict(roles=["usual10", "usual10"]),
                      dict(revision="main"), dict(repo="github:a/b"), dict(name="TREC"), dict(licence_stated="cc-by-nc")):
            d = manifest()
            d["sources"][0].update(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit(d)
        d = manifest()
        lex = [s for s in d["sources"] if s["repo"] == "coastalcph/lex_glue"]
        lex[1]["part"] = lex[0]["part"]
        with self.assertRaises(ValueError):
            audit(d)

    def test_snapshot_invalidated(self):
        snapshot = json.loads((ROOT / "research/artifacts/public-pins.json").read_text())
        for change in (lambda x: x["training_revisions"].pop(),
                       lambda x: x["training_revisions"][0].update(status="mismatch"),
                       lambda x: x["pair"][PAIR[0]].update(config_sha256="0" * 64),
                       lambda x: x["pair"][PAIR[0]]["fields"].update(is_causal=True),
                       lambda x: x["pair"][PAIR[1]]["fields"].update(hidden_size=512)):
            bad = deepcopy(snapshot)
            change(bad)
            with self.assertRaises(ValueError):
                metadata_check(bad)

    def test_independent_counts(self):
        c = parameter_counts()
        self.assertEqual(c["fused_encoder"], 7196672)
        self.assertEqual(c["split_encoder"], 8114176)
        self.assertEqual(c["split_encoder"], c["decoder"])
        self.assertEqual(c["shortfall"], 917504)
        self.assertEqual(c["head"], 524800)
        self.assertEqual(c["trainable_each"], 8638976)
        self.assertEqual(c["fp32_params_grad_two_moments_bytes"], 138223616)


class Algebra(unittest.TestCase):
    def test_grouped_matrices(self):
        x = np.arange(12).reshape(3, 4)
        a = np.arange(24).reshape(3, 4, 2)
        b = np.arange(24).reshape(3, 2, 4)
        ref = np.concatenate([(x @ left) @ right for left, right in zip(a, b)], axis=1)
        np.testing.assert_array_equal(grouped_update(x, a, b), ref)
        np.testing.assert_array_equal(grouped_update(x, a, 0*b), np.zeros_like(ref))
        a[0] = 0
        np.testing.assert_array_equal(grouped_update(x, a, b)[:, 4:], ref[:, 4:])
        with self.assertRaises(ValueError):
            grouped_update(x, a[:2], b)

    def test_padding(self):
        masks = token_mask([2, 4])
        np.testing.assert_array_equal(masks, [[1, 1, 0, 0], [1, 1, 1, 1]])
        # Equal attention weights on unmasked tokens with deliberately extreme padding.
        x = np.array([[1, 3, 999, 999], [2, 4, 6, 8]])
        pooled = np.sum(masks*x, axis=1) / np.sum(masks, axis=1)
        np.testing.assert_array_equal(pooled, [2, 5])
        self.assertNotEqual(x[0].mean(), pooled[0])
        for lengths in ([], [True], [0], [1025], [-1]):
            with self.assertRaises(ValueError):
                token_mask(lengths)

    def test_full_lengths(self):
        paths = {"e", "d", "q"}
        good = {k: (1024, False) for k in paths}
        validate_lengths(paths, good)
        for bad in ({"e": (1024, False)}, dict(good, d=(1025, False)), dict(good, e=(0, False)),
                    dict(good, q=(384, True)), dict(good, e=(None, False)), dict(good, q=(True, False))):
            with self.assertRaises(ValueError):
                validate_lengths(paths, bad)

    def test_legacy_state_shortening_detectable(self):
        tok = SimpleNamespace(unk_token_id=1, pad_token_id=0, convert_tokens_to_ids=lambda x: 2,
                              __call__=None)
        class Numeric:
            def __getattr__(self, name):
                return getattr(tok, name)

            def __call__(self, text, add_special_tokens=False):
                return SimpleNamespace(input_ids=[3] * len(text))

        ids, was_cut = Encoder(Numeric()).state_ids("0" * 400)
        self.assertEqual((len(ids), was_cut), (384, True))
        with self.assertRaises(ValueError):
            validate_lengths({"q"}, {"q": (len(ids), was_cut)})


class Draw(unittest.TestCase):
    def test_identity_and_draw_order(self):
        a, b = fixture(1), fixture(2)
        self.assertEqual(paired_draw([a, b], [a, b]), 2)
        for other in ([b, a], [a], [a, b, b], [], [replace(a, uid="3"), b],
                      [replace(a, source="s2"), b], [replace(a, document="d2"), b],
                      [replace(a, prompt="other"), b], [replace(a, gold="1"), b],
                      [replace(a, options=a.options[::-1]), b], [replace(a, options=b.options), b]):
            with self.assertRaises(ValueError):
                paired_draw([a, b], other)

    def test_choice_validity(self):
        self.assertEqual(len(fixture(1, 20).keys), 20)
        for size in (0, 1, 21):
            with self.assertRaises(ValueError):
                fixture(1, size)
        for field in (dict(options=(("0", "a"), ("0", "b"))), dict(options=(("0", "a"), ("1", "a"))),
                      dict(gold="3"), dict(uid=" ")):
            with self.assertRaises(ValueError):
                replace(fixture(1), **field)

    def test_label_by_id(self):
        a = fixture(1)
        shuffled = replace(a, options=a.options[::-1])
        pairs = [("2", 0.1), ("0", 0.7), ("1", 0.2)]
        record = TeacherRecord.capture(a, teacher_revision(), pairs)
        self.assertEqual(teacher_vector(shuffled, record), (0.1, 0.2, 0.7))
        with self.assertRaises(ValueError):
            teacher_vector(replace(shuffled, options=fixture(2).options), record)
        for bad in (pairs[:-1], pairs + [("3", 0)], pairs + [("0", 0)], pairs[1:] + [("2", 0.2)],
                    [("0", 1.4), ("1", -0.5), ("2", 0.1)], pairs[1:] + [("2", float("nan"))],
                    pairs[1:] + [("2", float("inf"))]):
            with self.assertRaises(ValueError):
                TeacherRecord.capture(a, teacher_revision(), bad)

    def test_swapped_teacher_records(self):
        a, b = fixture(1), fixture(2)
        first = TeacherRecord.capture(a, teacher_revision(), (("0", 1), ("1", 0), ("2", 0)))
        second = TeacherRecord.capture(b, teacher_revision(), (("0", 0), ("1", 0), ("2", 1)))
        for changed in (second, replace(first, scores=second.scores), replace(first, original=b),
                        TeacherRecord.capture(a, "0" * 40, first.scores)):
            with self.assertRaises(ValueError):
                teacher_vector(a, changed)

    def test_complete_teacher_batch(self):
        a, b = fixture(1), fixture(2)
        r = TeacherRecord.capture(a, teacher_revision(), (("0", 1), ("1", 0), ("2", 0)))
        s = TeacherRecord.capture(b, teacher_revision(), (("0", 0), ("1", 0), ("2", 1)))
        self.assertEqual(teacher_batch([a, b], [s, r]), ((1, 0, 0), (0, 0, 1)))
        for invalid in ([], [r], [s, s], [r, s, r]):
            with self.assertRaises(ValueError):
                teacher_batch([a, b], invalid)
        with self.assertRaises(ValueError):
            teacher_batch([a], [s])

    def test_split_overlap(self):
        a, b = fixture(1), fixture(2)
        disjoint([a], [b])
        disjoint([a, replace(b, document=a.document)], [fixture(3)])
        disjoint([a], [replace(b, prompt=a.prompt)])  # Repeated instructions alone are allowed.
        for change in ("uid", "content", "document", "shingles"):
            with self.assertRaises(ValueError):
                disjoint([a], [replace(b, **{change: getattr(a, change)})])
        x = " ".join(map(str, range(12)))
        self.assertFalse(normalized_fingerprints(x)[1])
        longer = x + " 12"
        self.assertEqual(normalized_fingerprints(longer)[1], normalized_fingerprints(longer + "!")[1])
        self.assertTrue(normalized_fingerprints(longer)[1] & normalized_fingerprints(longer + " 13")[1])
        self.assertEqual(normalized_fingerprints("９"), normalized_fingerprints("9"))
