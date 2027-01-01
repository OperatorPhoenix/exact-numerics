"""Pass-4 Track B (`B2`) regression tests for `exact-numerics` `v0.1.5` signed-zero & IEEE-754 word fidelity.

Exercises:
  - `+0.0`, `-0.0` (Python float, NumPy float32/float64, string `"-0.0"`, `RawIEEE754Word`),
  - `+-subnormals` (`+-2^-133`, `+-2^-134` rounding to `+-0.0` preserving sign!),
  - normal/subnormal boundary (`2^-126`, `2^-126 - 2^-134` tie-to-even -> `0x0080`),
  - exact halfway ties-to-even (`1.0 + 2^-8 -> 1.0`, `1.0 + 2^-7 + 2^-8 -> 1.0 + 2^-6`),
  - max finite (`(255/128)*2^127` = `0x7F7F`), overflow to `+-inf` (`(511/256)*2^127` -> `0x7F80`),
  - explicit `+-inf`, canonical `qNaN`, payload-carrying `qNaN`, and signaling `sNaN` (`0x7FF0000000000001`),
  - classic double-rounding precursor (`1094713345 / 2^30`),
  - strict separation of all 6 semantic equivalence flags, and
  - fail-closed refusal of `-0.0 -> +0.0` word tampering in `verify_en_receipt_integrity`.

Zero bare `assert`s; Python 3.10+ `-I -B -O -X utf8`-safe.
"""
from __future__ import annotations

import copy
import math
import unittest

import numpy as np
import exact_numerics as en


class TestExactNumericsPass4B2SignedZeroAndIEEE754Semantics(unittest.TestCase):
    def test_signed_zero_preserved_across_all_input_forms(self) -> None:
        r = en.certify_bf16_conversion_exact(
            [0.0, -0.0, np.float32(-0.0), np.float64(-0.0), "-0.0", "0.0", en.RawIEEE754Word(0x8000000000000000)],
            proposition="signed_zero_and_word_fidelity",
        )
        en.verify_en_receipt_integrity(r)
        self.assertTrue(r["holds"])
        s = r["summary"]
        self.assertEqual(s["exact_u16"], [0x0000, 0x8000, 0x8000, 0x8000, 0x8000, 0x0000, 0x8000])
        self.assertEqual(s["double_rounded_u16"], [0x0000, 0x8000, 0x8000, 0x8000, 0x8000, 0x0000, 0x8000])
        self.assertTrue(s["mathematical_rational_equal"])
        self.assertTrue(s["ieee754_numerical_equal"])
        self.assertTrue(s["ieee754_word_equal"])
        self.assertTrue(s["signed_zero_preserved"])
        self.assertTrue(s["nan_semantic_equivalent"])
        self.assertTrue(s["nan_payload_preserved"])
        self.assertTrue(s["direct_rne_vs_double_rounding_equal"])
        self.assertEqual(s["regime_counts"]["signed_zero_pos"], 2)
        self.assertEqual(s["regime_counts"]["signed_zero_neg"], 5)

        # Direct single-element regression for P05-DEF-05 bug: certify_bf16_conversion_exact([-0.0])
        r_neg = en.certify_bf16_conversion_exact([-0.0])
        en.verify_en_receipt_integrity(r_neg)
        self.assertTrue(r_neg["holds"])
        self.assertEqual(r_neg["summary"]["exact_u16"], [0x8000])
        self.assertEqual(r_neg["summary"]["double_rounded_u16"], [0x8000])
        self.assertEqual(r_neg["summary"]["exact_u16_hex"], ["0x8000"])
        self.assertTrue(r_neg["summary"]["signed_zero_preserved"])

    def test_subnormals_boundary_ties_max_finite_and_overflow_to_inf(self) -> None:
        min_sub = 2.0 ** -133          # 0x0001
        neg_min_sub = -(2.0 ** -133)   # 0x8001
        underflow_neg = -(2.0 ** -135) # rounds to -0.0 (0x8000), preserving minus sign!
        boundary_up = (2.0 ** -126) - (2.0 ** -134)  # exact halfway 127.5 * 2^-133 -> rounds to even 128 -> 0x0080
        min_norm = 2.0 ** -126         # 0x0080
        tie_even = 1.0 + 2.0 ** -8     # rounds to 1.0 (0x3F80)
        tie_odd = 1.0 + 2.0 ** -7 + 2.0 ** -8  # rounds to 1.0 + 2^-6 (0x3F82)
        max_fin = (255.0 / 128.0) * (2.0 ** 127)  # 0x7F7F
        ovf_pos = (511.0 / 256.0) * (2.0 ** 127)  # exact overflow threshold -> +inf (0x7F80)
        ovf_neg = -ovf_pos             # -> -inf (0xFF80)

        r = en.certify_bf16_conversion_exact(
            [min_sub, neg_min_sub, underflow_neg, boundary_up, min_norm, tie_even, tie_odd, max_fin, ovf_pos, ovf_neg],
            proposition="signed_zero_and_word_fidelity",
        )
        en.verify_en_receipt_integrity(r)
        self.assertTrue(r["holds"])
        s = r["summary"]
        self.assertEqual(
            s["exact_u16"],
            [0x0001, 0x8001, 0x8000, 0x0080, 0x0080, 0x3F80, 0x3F82, 0x7F7F, 0x7F80, 0xFF80],
        )
        # Overflow to +-inf makes mathematical_rational_equal None while word equality holds!
        self.assertIsNone(s["mathematical_rational_equal"])
        self.assertTrue(s["ieee754_numerical_equal"])
        self.assertTrue(s["ieee754_word_equal"])
        self.assertTrue(s["direct_rne_vs_double_rounding_equal"])
        self.assertEqual(s["regime_counts"]["bf16_overflow_to_inf"], 2)

    def test_specials_inf_qnan_payload_qnan_and_snan_separation(self) -> None:
        # Default allow_specials=False still refuses +-inf and NaN fail-closed
        with self.assertRaises(en.ExactNumericsRefusal):
            en.certify_bf16_conversion_exact([float("inf")])
        with self.assertRaises(en.ExactNumericsRefusal):
            en.certify_bf16_conversion_exact([en.RawIEEE754Word(0x7FF0000000000001)])

        # allow_specials=True with +-inf, canonical qNaN, payloaded qNaN, and signaling sNaN
        words = [
            0x0000000000000000,  # +0.0
            0x8000000000000000,  # -0.0
            0x7FF0000000000000,  # +inf
            0xFFF0000000000000,  # -inf
            0x7FF8000000000000,  # canonical qNaN (payload 0) -> 0x7FC0 in both
            0x7FF8200000000000,  # payloaded qNaN (top-7 payload 0x41) -> 0x7FC0 exact vs 0x7FC1 dbl
            0x7FF0000000000001,  # signaling sNaN (quiet bit 0, low payload 1) -> quietened to 0x7FC0
        ]
        r = en.certify_bf16_conversion_exact(words, allow_specials=True, raw_u64=True)
        en.verify_en_receipt_integrity(r)
        self.assertTrue(r["holds"])
        s = r["summary"]
        self.assertEqual(s["exact_u16"], [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7FC0, 0x7FC0])
        self.assertEqual(s["double_rounded_u16"], [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7FC1, 0x7FC0])
        # Strict separation of the 6 semantic equivalence flags!
        self.assertIsNone(s["mathematical_rational_equal"])
        self.assertFalse(s["ieee754_numerical_equal"])       # NaN != NaN under IEEE-754 ==
        self.assertFalse(s["ieee754_word_equal"])            # 0x7FC0 != 0x7FC1 on payloaded qNaN
        self.assertTrue(s["signed_zero_preserved"])          # +0.0 -> 0x0000, -0.0 -> 0x8000
        self.assertTrue(s["nan_semantic_equivalent"])        # every NaN -> NaN in both paths
        self.assertFalse(s["nan_payload_preserved"])         # sNaN quietened & payloaded qNaN canonicalized
        self.assertTrue(s["direct_rne_vs_double_rounding_equal"])
        self.assertEqual(s["regime_counts"]["qnan"], 2)
        self.assertEqual(s["regime_counts"]["snan"], 1)

        # Pure canonical qNaN without payload preserves payload bit-exact while ieee754_numerical_equal is False
        r_qnan = en.certify_bf16_conversion_exact([0x7FF8000000000000], allow_specials=True, raw_u64=True)
        en.verify_en_receipt_integrity(r_qnan)
        self.assertTrue(r_qnan["summary"]["nan_semantic_equivalent"])
        self.assertTrue(r_qnan["summary"]["nan_payload_preserved"])
        self.assertTrue(r_qnan["summary"]["ieee754_word_equal"])
        self.assertFalse(r_qnan["summary"]["ieee754_numerical_equal"])

    def test_double_rounding_precursor_and_tamper_refusal(self) -> None:
        prec = 1094713345 / float(1 << 30)
        r_wit = en.certify_bf16_conversion_exact(
            [-0.0, prec],
            proposition="double_rounding_disagreement_witness",
        )
        en.verify_en_receipt_integrity(r_wit)
        self.assertTrue(r_wit["holds"])
        self.assertEqual(r_wit["summary"]["exact_u16"], [0x8000, 0x3F83])
        self.assertEqual(r_wit["summary"]["double_rounded_u16"], [0x8000, 0x3F82])
        self.assertFalse(r_wit["summary"]["mathematical_rational_equal"])
        self.assertFalse(r_wit["summary"]["ieee754_numerical_equal"])
        self.assertFalse(r_wit["summary"]["ieee754_word_equal"])
        self.assertTrue(r_wit["summary"]["signed_zero_preserved"])
        self.assertFalse(r_wit["summary"]["direct_rne_vs_double_rounding_equal"])

        # Adversarial tamper 1: forge -0.0 word 0x8000 -> 0x0000 AND recompute digests -> MUST still refuse!
        r_sz = en.certify_bf16_conversion_exact([-0.0])
        tampered = copy.deepcopy(r_sz)
        tampered["summary"]["exact_u16"] = [0x0000]
        tampered["summary"]["double_rounded_u16"] = [0x0000]
        tampered["decision_projection_sha256"] = en.certificates._decision_projection_digest(tampered)
        tampered["en_receipt_sha256"] = en.certificates._receipt_digest(tampered)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(tampered)

        # Adversarial tamper 2 (B2-DEF-01): strip input_u64_hex + forge 0x0000 (re-signed) -> MUST refuse!
        t_strip = copy.deepcopy(r_sz)
        t_strip["summary"].pop("input_u64_hex")
        t_strip["summary"]["exact_u16"] = [0x0000]
        t_strip["summary"]["double_rounded_u16"] = [0x0000]
        t_strip["decision_projection_sha256"] = en.certificates._decision_projection_digest(t_strip)
        t_strip["en_receipt_sha256"] = en.certificates._receipt_digest(t_strip)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t_strip)

        # Adversarial tamper 3 (B2-DEF-02): keep input_u64_hex on precursor but forge diffs=0, holds=True -> MUST refuse!
        r_fail = en.certify_bf16_conversion_exact([prec])
        t_diff = copy.deepcopy(r_fail)
        t_diff["summary"]["double_rounding_diffs"] = 0
        t_diff["summary"]["word_diffs"] = 0
        t_diff["summary"]["ieee754_word_equal"] = True
        t_diff["summary"]["direct_rne_vs_double_rounding_equal"] = True
        t_diff["holds"] = True
        t_diff["decision_projection_sha256"] = en.certificates._decision_projection_digest(t_diff)
        t_diff["en_receipt_sha256"] = en.certificates._receipt_digest(t_diff)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t_diff)

        # Adversarial tamper 4 (B2-DEF-03): strip semantic_c14_v3 while schema_version=c14/v3 -> MUST refuse!
        t_c14 = copy.deepcopy(r_sz)
        t_c14.pop("semantic_c14_v3")
        t_c14["en_receipt_sha256"] = en.certificates._receipt_digest(t_c14)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t_c14)


if __name__ == "__main__":
    unittest.main()
