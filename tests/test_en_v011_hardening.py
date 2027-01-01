"""Hardening regression tests for exact-numerics v0.1.1 (B4 admission, Semantic C14 v3, B3)."""
from __future__ import annotations

import copy
from fractions import Fraction
import unittest

import numpy as np
import exact_numerics as en
from exact_numerics.cli import SAMPLE_TWO_TREE_DUMP


class TestExactNumericsV011Hardening(unittest.TestCase):
    def test_version_is_0_1_1(self) -> None:
        self.assertEqual(en.__version__, "0.1.6")

    def test_bf16_certifier_rejects_bool_nan_inf_and_2d(self) -> None:
        for bad in (
            [True],
            [False, True],
            np.array([True], dtype=np.bool_),
            [float("nan")],
            [0.0, float("inf")],
            [float("-inf")],
            [[0.0, 1.0]],
            [],
        ):
            with self.assertRaises(en.ExactNumericsRefusal):
                en.certify_bf16_conversion_exact(bad)

    def test_semantic_c14_v3_embedded_and_tamper_rejected(self) -> None:
        r_bf16 = en.certify_bf16_conversion_exact([0.0, 1.0, 1.5])
        self.assertEqual(r_bf16["schema_version"], "open-library-semantic-c14/v3")
        self.assertTrue(r_bf16["theorem_fqn"].startswith("ExactNumerics."))
        self.assertTrue(r_bf16["premises_verified"])
        self.assertTrue(r_bf16["theorem_applicability"])
        self.assertIn("semantic_c14_v3", r_bf16)
        en.verify_en_receipt_integrity(r_bf16)

        # Tamper outer theorem_applicability -> fail-closed
        bad = copy.deepcopy(r_bf16)
        bad["theorem_applicability"] = False
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(bad)

        # ED10 incomplete budget -> theorem_applicability must be False
        r_inc = en.certify_ed10_dbm_cycle(max_steps=5)
        self.assertFalse(r_inc["theorem_applicability"])
        self.assertEqual(r_inc["certificate_status"], "bounded_incomplete")
        en.verify_en_receipt_integrity(r_inc)

        # Tree ensemble box -> Semantic C14 v3 bound to ExactNumerics.*
        r_tree = en.certify_tree_ensemble_box(SAMPLE_TWO_TREE_DUMP, lower_threshold="7/4")
        self.assertTrue(r_tree["theorem_applicability"])
        self.assertTrue(r_tree["theorem_fqn"].startswith("ExactNumerics."))
        en.verify_en_receipt_integrity(r_tree)

        # Reject bool/NaN thresholds and bool max_steps
        with self.assertRaises(en.ExactNumericsRefusal):
            en.certify_tree_ensemble_box(SAMPLE_TWO_TREE_DUMP, lower_threshold=True)  # type: ignore[arg-type]
        with self.assertRaises(en.ExactNumericsRefusal):
            en.certify_ed10_dbm_cycle(max_steps=True)  # type: ignore[arg-type]
        with self.assertRaises(en.ExactNumericsRefusal):
            en.certify_ed10_dbm_cycle(max_steps=0)


if __name__ == "__main__":
    unittest.main()
