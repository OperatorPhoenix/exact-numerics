"""Standalone `-I -P -B -O`-safe `unittest` suite for `exact-numerics` (`v0.1.0`).

Zero bare `assert` statements; runs strictly on `numpy` + `verification-kernel` (`0` torch,
`0` sympy, `0` scipy, `0` lightgbm). Covers pure-NumPy `bf16_bits`, `selector_exact`,
`geometry.stored_word`, `geometry.facts`, `construct.native_roundoff`, `ed10_cycle`,
`construct.native_tree_atlas`, Standing Requirement #4 receipt integrity + tamper refusals,
CLI subcommands, and a full package import sweep.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
from fractions import Fraction
import importlib
import io
import json
import math
import pkgutil
import sys
import time
import unittest

import numpy as np
import verification_kernel as vk
import exact_numerics as en
from exact_numerics.cli import SAMPLE_TWO_TREE_DUMP, main as cli_main


class TestBF16BitMathAndStoredWord(unittest.TestCase):
    def test_bf16_rne_ties_subnormals_specials_and_double_rounding_precursor(self) -> None:
        # Signed zeros, +-inf, portable quiet NaN (0x7FC0)
        u0 = en.f32_to_bf16_u16(np.array([0.0, -0.0, np.inf, -np.inf, np.nan], dtype=np.float32))
        self.assertEqual(int(u0[0]), 0x0000)
        self.assertEqual(int(u0[1]), 0x8000)
        self.assertEqual(int(u0[2]), 0x7F80)
        self.assertEqual(int(u0[3]), 0xFF80)
        self.assertEqual(int(u0[4]), 0x7FC0)
        self.assertTrue(math.isnan(float(en.bf16_u16_to_f32(u0[4]))))

        # Ties-to-even: 1.0 + 2^-8 rounds to 1.0 (even LSB), 1.0 + 2^-7 + 2^-8 rounds to 1.0 + 2^-6
        t_even = np.float32(1.0 + 2.0**-8)
        t_odd = np.float32(1.0 + 2.0**-7 + 2.0**-8)
        self.assertEqual(float(en.bf16_round_f32(t_even)), 1.0)
        self.assertEqual(float(en.bf16_round_f32(t_odd)), 1.0 + 2.0**-6)

        # Classic double-rounding precursor 1094713345 / 2^30:
        # exact RNE -> 131/128 (0x3F83), double-rounded via binary32 -> 65/64 (0x3F82)
        prec = 1094713345 / float(1 << 30)
        u_ex = int(en.f64_to_bf16_u16_exact_rne(prec))
        u_dbl = int(en.f64_to_bf16_u16_double_rounded(prec))
        self.assertNotEqual(u_ex, u_dbl)
        self.assertEqual(Fraction(*float(en.bf16_u16_to_f64(u_ex)).as_integer_ratio()), Fraction(131, 128))
        self.assertEqual(Fraction(*float(en.bf16_u16_to_f64(u_dbl)).as_integer_ratio()), Fraction(65, 64))

        # Predicate relevance: default zero_double_rounding_disagreement fails on precursor, passes on agreement
        r_agree = en.certify_bf16_conversion_exact([0.0, -0.0, 1.0, 1.5])
        en.verify_en_receipt_integrity(r_agree)
        self.assertTrue(r_agree["holds"])
        self.assertEqual(r_agree["proposition_id"], "en.bf16.zero_double_rounding_disagreement")

        r_fail = en.certify_bf16_conversion_exact([0.0, -0.0, 1.0, prec])
        en.verify_en_receipt_integrity(r_fail)
        self.assertFalse(r_fail["holds"])

        r_wit = en.certify_bf16_conversion_exact([0.0, -0.0, 1.0, prec], proposition="double_rounding_disagreement_witness")
        en.verify_en_receipt_integrity(r_wit)
        self.assertTrue(r_wit["holds"])
        self.assertEqual(r_wit["proposition_id"], "en.bf16.double_rounding_disagreement_witness")

        r_nowit = en.certify_bf16_conversion_exact([0.0, -0.0, 1.0], proposition="double_rounding_disagreement_witness")
        en.verify_en_receipt_integrity(r_nowit)
        self.assertFalse(r_nowit["holds"])

        # stored_word.compare_words zero-torch check
        from exact_numerics.geometry import stored_word as sw

        res_cmp = sw.compare_words([Fraction(131, 128)], np.array([u_ex], dtype=np.uint16), bf16_u16=True)
        self.assertEqual(res_cmp["mismatches"], 0)
        self.assertEqual(en.selector_exact.round_bf16_exact(Fraction(1094713345, 1 << 30)), Fraction(131, 128))


class TestED10AndNN4TreeAtlasAndRoundoff(unittest.TestCase):
    def test_ed10_binary32_rank_and_cycle_replay(self) -> None:
        self.assertEqual(en.ed10_cycle.rank_to_word(en.ed10_cycle.word_to_rank(0x41800000)), 0x41800000)
        self.assertEqual(en.ed10_cycle.word_to_fraction(0x41800000), Fraction(16, 1))
        self.assertEqual(en.ed10_cycle.round_fraction_to_f32_rne(Fraction(3, 2)), 1.5)
        rec = en.certify_ed10_dbm_cycle()
        self.assertTrue(rec["holds"])
        self.assertEqual(rec["certificate_status"], "exact")
        self.assertEqual(rec["summary"]["steps"], 33)

        # Incomplete budget -> must honestly report bounded_incomplete (never forged exact!)
        rec_inc = en.certify_ed10_dbm_cycle(max_steps=5)
        self.assertFalse(rec_inc["holds"])
        self.assertEqual(rec_inc["certificate_status"], "bounded_incomplete")
        self.assertFalse(rec_inc["exhaustive"])
        self.assertTrue(bool(rec_inc["incompleteness_reasons"]))
        en.verify_en_receipt_integrity(rec_inc)

    def test_nn4_native_tree_atlas_lightgbm_free_and_resumption_equivalence(self) -> None:
        from exact_numerics.construct import native_tree_atlas as nta

        pkt = nta.compile(SAMPLE_TWO_TREE_DUMP, "unit-test-dump")
        dig = nta.digest(pkt)
        restored = nta.restore(pkt, "unit-test-dump", dig)
        self.assertEqual(nta.digest(restored), dig)
        q0 = nta.query(pkt, np.array([0.0, -1.0], dtype=np.float64))
        self.assertAlmostEqual(float(q0["raw"][0]), 1.75)
        q1 = nta.query(pkt, np.array([1.0, 1.0], dtype=np.float64))
        self.assertAlmostEqual(float(q1["raw"][0]), 3.5)

        rec = en.certify_tree_ensemble_box(SAMPLE_TWO_TREE_DUMP, lower_threshold="7/4")
        self.assertTrue(rec["holds"])
        self.assertEqual(rec["summary"]["min_raw"], "7/4")
        self.assertEqual(rec["summary"]["max_raw"], "7/2")
        en.verify_en_receipt_integrity(rec)

        # Finding 1: 2-leaf +1 -> -1 interrupted-checkpoint counterexample (stop_after_cells=1 AND deadline)
        dump_pos = {
            "num_class": 1,
            "num_tree_per_iteration": 1,
            "objective": "regression",
            "max_feature_idx": 0,
            "tree_info": [{
                "tree_index": 0,
                "num_leaves": 2,
                "tree_structure": {
                    "split_index": 0,
                    "split_feature": 0,
                    "decision_type": "<=",
                    "threshold": 0.0,
                    "missing_type": "None",
                    "default_left": True,
                    "left_child": {"leaf_index": 0, "leaf_value": 1.0},
                    "right_child": {"leaf_index": 1, "leaf_value": 2.0},
                },
            }],
        }
        dump_mut = copy.deepcopy(dump_pos)
        dump_mut["tree_info"][0]["tree_structure"]["left_child"]["leaf_value"] = -1.0

        fresh = nta.compile(dump_pos, "resumption-2leaf")
        snaps: list[dict] = []
        with self.assertRaises(TimeoutError):
            nta.compile(dump_pos, "resumption-2leaf", stop_after_cells=1, checkpoint=lambda s: snaps.append(copy.deepcopy(s)))
        self.assertEqual(len(snaps), 1)
        self.assertIn("model_sha256", snaps[0])
        self.assertIn("checkpoint_sha256", snaps[0])

        # Positive resumption equivalence: bit-exact digest & query parity
        resumed = nta.compile(dump_pos, "resumption-2leaf", resume=snaps[0])
        self.assertEqual(nta.digest(resumed), nta.digest(fresh))
        for x in (-1.0, 0.0, 1.0, float("nan")):
            r_q = nta.query(resumed, np.array([x], dtype=np.float64))["raw"]
            f_q = nta.query(fresh, np.array([x], dtype=np.float64))["raw"]
            self.assertEqual(r_q.tobytes(), f_q.tobytes())

        # Mutated +1 -> -1 resumed from stop_after_cells=1 checkpoint MUST refuse fail-closed
        with self.assertRaises(ValueError):
            nta.compile(dump_mut, "resumption-2leaf", resume=snaps[0])

        # Mutated +1 -> -1 resumed from deadline checkpoint MUST refuse fail-closed
        snaps_dl: list[dict] = []
        with self.assertRaises(TimeoutError):
            nta.compile(dump_pos, "resumption-2leaf", deadline=time.perf_counter() - 1.0, checkpoint=lambda s: snaps_dl.append(copy.deepcopy(s)))
        with self.assertRaises(ValueError):
            nta.compile(dump_mut, "resumption-2leaf", resume=snaps_dl[0])

        # Tampered terminal score even with recomputed checkpoint_sha256 MUST refuse fail-closed
        bad_snap = copy.deepcopy(snaps[0])
        bad_snap["terminals"][0]["raw"] = nta.word(-999.0)
        bad_snap["terminals"][0]["normal"] = nta.word(-999.0)
        bad_snap["checkpoint_sha256"] = nta._checkpoint_digest(bad_snap)
        with self.assertRaises(ValueError):
            nta.compile(dump_pos, "resumption-2leaf", resume=bad_snap)

        # Unsupported prediction-altering modifiers refused fail-closed in admit()
        for key, val in (
            ("shrinkage", 0.1),
            ("init_score", 0.5),
            ("base_score", 0.25),
            ("boost_from_average", True),
            ("sigmoid", 1.0),
        ):
            d_bad = copy.deepcopy(dump_pos)
            d_bad[key] = val
            with self.assertRaises(ValueError):
                nta.admit(d_bad)

    def test_native_roundoff_facts_and_vk_fanin(self) -> None:
        from exact_numerics.construct import native_roundoff as nr
        from exact_numerics.geometry import exact_polyhedral as ep, facts as gf

        b = nr.as_bound(Fraction(1, 2)) + nr.as_bound(Fraction(1, 3))
        self.assertGreaterEqual(b.error, Fraction(0))
        cf = gf.generate_facts(4, data_seed=42)
        self.assertEqual(cf.inputs.shape, (64, 2))
        self.assertEqual(len(cf.digest), 64)
        # Verify exact_polyhedral consumes verification_kernel.atlas.linear_packets cleanly
        self.assertIsNotNone(ep.LinearSystem)
        self.assertIs(ep.LinearSystem, vk.atlas.LinearSystem)


class TestReceiptIntegrityBoundSoundnessAndPredicateRelevance(unittest.TestCase):
    def test_unavailable_analytical_bound_5level_counterexample(self) -> None:
        # Finding 2: 5-level, 1-mantissa-bit, unbounded-exponent tree:
        # exact=9, rounded=4, measured_abs_error=5, analytical_error_bound_ticks=None
        tree_5 = [[[[[4, 1], 1], 1], 1], 1]
        rec = en.certify_rounded_tree_with_vk(tree_5, mantissa_bits=1, binary32=False)
        en.verify_en_receipt_integrity(rec)
        self.assertFalse(rec["holds"])
        self.assertEqual(rec["certificate_status"], "bounded_incomplete")
        self.assertFalse(rec["exhaustive"])
        self.assertEqual(rec["summary"]["exact_ticks"], "9")
        self.assertEqual(rec["summary"]["rounded_ticks"], "4")
        self.assertEqual(rec["summary"]["measured_abs_error_ticks"], "5")
        self.assertIsNone(rec["summary"]["analytical_error_bound_ticks"])
        self.assertIsNone(rec["summary"]["absolute_error_bound_ticks"])
        self.assertEqual(rec["summary"]["trajectory_evaluation_status"], "exact_dyadic_ticks")
        self.assertEqual(rec["summary"]["analytical_bound_status"], "unavailable_hypothesis_failed")
        self.assertNotIn("analytical_error_bound_ticks", rec["verdict"]["emitted"])
        self.assertNotIn("error_bound_ticks", rec["verdict"]["emitted"])

        # Refusal on forged bound=0 when analytical_bound_available == 0
        t_zero = copy.deepcopy(rec)
        t_zero["summary"]["analytical_error_bound_ticks"] = "0"
        t_zero["decision_projection_sha256"] = en.certificates._decision_projection_digest(t_zero)
        t_zero["en_receipt_sha256"] = en.certificates._receipt_digest(t_zero)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t_zero)

        # Refusal on under-enclosing analytical bound (3 < measured_error=5) even with valid vk.Verdict
        v_bad = vk.certificates.core.decide(
            "exact-identity",
            "exact-numerics:rounded-tree",
            {
                "exact_ticks": Fraction(9),
                "rounded_ticks": Fraction(4),
                "measured_abs_error_ticks": Fraction(5),
                "analytical_bound_available": Fraction(1),
                "analytical_error_bound_ticks": Fraction(3),
                "strict_positive_certified": Fraction(1),
            },
            [("analytical error bound available", "analytical_bound_available", "==", 1)],
        )
        with self.assertRaises(en.ExactNumericsRefusal):
            en.certificates._seal_receipt(
                operation="rounded_tree",
                proposition_id="en.rounded_tree.analytic_error_enclosure_and_sign",
                proposition_statement="test under-enclosing bound",
                verdict=v_bad,
                certificate_status="exact",
                exhaustive=True,
                summary={"analytical_error_bound_ticks": "3"},
            )

    def test_receipt_tamper_and_vacuous_predicate_refusals(self) -> None:
        rec = en.certify_rounded_tree_with_vk([1000, [2000, 3000]])
        en.verify_en_receipt_integrity(rec)
        self.assertEqual(rec["summary"]["analytical_bound_status"], "certified_analytic_enclosure")

        # 1. Tamper en_receipt_sha256
        t1 = copy.deepcopy(rec)
        t1["en_receipt_sha256"] = "0" * 64
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t1)

        # 2. Tamper embedded verdict emitted value & recompute outer digests (inner verdict fails!)
        t2 = copy.deepcopy(rec)
        t2["verdict"]["emitted"]["strict_positive_certified"] = "0"
        t2["decision_projection_sha256"] = en.certificates._decision_projection_digest(t2)
        t2["en_receipt_sha256"] = en.certificates._receipt_digest(t2)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t2)

        # 3. Forge certificate_status='exact' on non-exhaustive receipt & recompute digests
        t3 = copy.deepcopy(en.certify_ed10_dbm_cycle(max_steps=5))
        t3["certificate_status"] = "exact"
        t3["decision_projection_sha256"] = en.certificates._decision_projection_digest(t3)
        t3["en_receipt_sha256"] = en.certificates._receipt_digest(t3)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t3)

        # 4. Tamper outer holds flag & recompute digests
        t4 = copy.deepcopy(rec)
        t4["holds"] = False
        t4["decision_projection_sha256"] = en.certificates._decision_projection_digest(t4)
        t4["en_receipt_sha256"] = en.certificates._receipt_digest(t4)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t4)

        # 5. Tamper outer summary field without updating decision_projection_sha256
        t5 = copy.deepcopy(rec)
        t5["summary"]["exact_ticks"] = "9999"
        t5["en_receipt_sha256"] = en.certificates._receipt_digest(t5)
        with self.assertRaises(en.ExactNumericsRefusal):
            en.verify_en_receipt_integrity(t5)

        # 6. Vacuous count >= 1 predicate refused by _seal_receipt and verify_en_receipt_integrity
        v_vac = vk.certificates.core.decide(
            "exact-identity",
            "exact-numerics:vacuous",
            {"count": Fraction(4), "double_rounding_diffs": Fraction(1)},
            [("non-empty sample", "count", ">=", 1)],
        )
        with self.assertRaises(en.ExactNumericsRefusal):
            en.certificates._seal_receipt(
                operation="bf16_conversion",
                proposition_id="en.bf16.vacuous",
                proposition_statement="vacuous count test",
                verdict=v_vac,
                certificate_status="exact",
                exhaustive=True,
                summary={"count": 4},
            )

        # 7. Live vk.Verdict immutability across composition
        reloaded_v = vk.verify_verdict(rec["verdict"])
        with self.assertRaises(TypeError):
            reloaded_v.emitted["exact_ticks"] = Fraction(0)  # type: ignore[index]


class TestCliAndCoreImportSweep(unittest.TestCase):
    def test_cli_subcommands(self) -> None:
        for argv in (["self-check"], ["inspect"], ["boundary"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)

    def test_full_module_import_sweep_zero_torch_sympy_scipy_lightgbm(self) -> None:
        imported = []
        for modinfo in pkgutil.walk_packages(en.__path__, prefix="exact_numerics."):
            if modinfo.name.endswith(".__main__"):
                continue
            importlib.import_module(modinfo.name)
            imported.append(modinfo.name)
        self.assertGreaterEqual(len(imported), 105)
        for forbidden in ("torch", "sympy", "scipy", "lightgbm"):
            self.assertNotIn(forbidden, sys.modules)
        self.assertFalse(any(m == "tools" or m.startswith("tools.") for m in sys.modules))


if __name__ == "__main__":
    unittest.main()
