"""Command-line interface for `exact-numerics` (`python -m exact_numerics`).

Subcommands:
  - `self-check`: execute exact IEEE-754, bfloat16 (including `-0.0` sign preservation), ED10 DBM, and NN4 JSON tree-ensemble checks.
  - `inspect`: report package version, zero-torch/sympy/lightgbm core contract, and optional extras.
  - `boundary`: display formal mathematical boundaries (`EN-B01..EN-B04`).
"""
from __future__ import annotations

import argparse
import json
from typing import Any

from .certificates import (
    certify_bf16_conversion_exact,
    certify_ed10_dbm_cycle,
    certify_rounded_tree_with_vk,
    certify_tree_ensemble_box,
    verify_en_receipt_integrity,
)

VERSION = "0.1.5"
BOUNDARIES: list[dict[str, Any]] = [
  {
    "boundary_id": "EN-B01",
    "title": "Unary 2-Variable Monotone Cap Expressibility vs. 3-Variable Additive Coupling",
    "statement": "Every finite list of 2-variable monotone caps is closed under coordinatewise minimum and therefore cannot express 3-variable additive couplings (r 2 <= r 0 + r 1 or b32Val (r 2) <= b32Val (r 0) + b32Val (r 1)), requiring n-ary chaotic-worklist clearing (ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis).",
    "witness_stable_ids": [
      "ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis.no_unary_edge_list_expresses_int_sum",
      "ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis.no_unary_edge_list_expresses_b32_sum"
    ],
    "severity": "sharp_wall"
  },
  {
    "boundary_id": "EN-B02",
    "title": "Real vs. IEEE-754 binary32 Feasibility & RNE Tie-to-Even Parity Flip",
    "statement": "Positive-cycle real feasibility (and outward-rounded floating-point DBMs) does NOT imply binary32 feasibility (binary32_rounding_infeasible_real_feasible_witness), and shifting an identical 1 ULP box by one rank from odd to even flips RNE feasibility (rne_parity_flip_odd_base_feasible vs rne_parity_flip_even_base_infeasible).",
    "witness_stable_ids": [
      "ExactNumerics.DBM.Binary32MonotoneAbstractDomain.binary32_rounding_infeasible_real_feasible_witness",
      "ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis.rne_parity_flip_even_base_infeasible"
    ],
    "severity": "sharp_wall"
  },
  {
    "boundary_id": "EN-B03",
    "title": "Hardware Reduction Order, FMA Toggle & Zero-Shift Gauge Reversal",
    "statement": "Exact real summation invariance and exact translation-gauge invariance (mu^T h = 0) break under finite-precision parenthesization, FMA fusion toggles, and binade rounding, flipping argmax decisions strictly (binary32_parenthesization_sign_flip, binary32_fma_toggle_argmax_flip, zero_shift_gauge_strict_argmax_reversal_witness).",
    "witness_stable_ids": [
      "ExactNumerics.IEEE754.ReductionTreeHardwareInvariance.binary32_parenthesization_sign_flip",
      "ExactNumerics.ChartStability.GaugeBreakingDecisionStability.zero_shift_gauge_strict_argmax_reversal_witness"
    ],
    "severity": "sharp_wall"
  },
  {
    "boundary_id": "EN-B04",
    "title": "Disjunctive Monotone Cap Cover Exponential Lower Bound (Eventown Parity Wall)",
    "statement": "Exact disjunctive covers of even-parity Boolean supports on m+1 visible bits require at least 2^(m/2) branches even with arbitrary branch-specific hidden integer ranks (parity_projected_cover_lower_bound), and exact fixed-weight covers require n.choose t branches (fixedWeight_projected_cover_lower_bound).",
    "witness_stable_ids": [
      "ExactNumerics.DBM.ParityCapCover.parity_projected_cover_lower_bound",
      "ExactNumerics.DBM.ParityCapCover.fixedWeight_projected_cover_lower_bound"
    ],
    "severity": "sharp_wall"
  }
]

SAMPLE_TWO_TREE_DUMP: dict[str, Any] = {
    "num_class": 1,
    "num_tree_per_iteration": 1,
    "objective": "regression",
    "max_feature_idx": 1,
    "tree_info": [
        {
            "tree_index": 0,
            "num_leaves": 2,
            "tree_structure": {
                "split_index": 0,
                "split_feature": 0,
                "decision_type": "<=",
                "threshold": 0.5,
                "missing_type": "None",
                "default_left": True,
                "left_child": {"leaf_index": 0, "leaf_value": 1.25},
                "right_child": {"leaf_index": 1, "leaf_value": 2.5},
            },
        },
        {
            "tree_index": 1,
            "num_leaves": 2,
            "tree_structure": {
                "split_index": 0,
                "split_feature": 1,
                "decision_type": "<=",
                "threshold": -0.25,
                "missing_type": "None",
                "default_left": True,
                "left_child": {"leaf_index": 0, "leaf_value": 0.5},
                "right_child": {"leaf_index": 1, "leaf_value": 1.0},
            },
        },
    ],
}


def run_self_check() -> dict[str, Any]:
    r_tree = certify_rounded_tree_with_vk([1000, [2000, 3000]])
    verify_en_receipt_integrity(r_tree)

    # Unavailable analytical bound counterexample (5-level, 1-mantissa-bit, unbounded exponent):
    # exact=9, rounded=4, measured_error=5, analytical_bound=None -> holds=False, bounded_incomplete
    r_tree_unavail = certify_rounded_tree_with_vk([[[[[4, 1], 1], 1], 1], 1], mantissa_bits=1, binary32=False)
    verify_en_receipt_integrity(r_tree_unavail)

    precursor = 1094713345 / float(1 << 30)
    r_bf16_agree = certify_bf16_conversion_exact([0.0, -0.0, 1.0, 1.5])
    verify_en_receipt_integrity(r_bf16_agree)
    r_bf16_fail = certify_bf16_conversion_exact([0.0, -0.0, 1.0, precursor])
    verify_en_receipt_integrity(r_bf16_fail)
    r_bf16_wit = certify_bf16_conversion_exact(
        [0.0, -0.0, 1.0, precursor],
        proposition="double_rounding_disagreement_witness",
    )
    verify_en_receipt_integrity(r_bf16_wit)

    r_ed10 = certify_ed10_dbm_cycle()
    verify_en_receipt_integrity(r_ed10)

    r_nn4 = certify_tree_ensemble_box(SAMPLE_TWO_TREE_DUMP, lower_threshold="7/4")
    verify_en_receipt_integrity(r_nn4)

    ok = (
        r_tree["holds"]
        and (not r_tree_unavail["holds"])
        and r_tree_unavail["certificate_status"] == "bounded_incomplete"
        and r_tree_unavail["summary"]["analytical_error_bound_ticks"] is None
        and r_bf16_agree["holds"]
        and r_bf16_agree["summary"]["exact_u16"][1] == 0x8000
        and r_bf16_agree["summary"]["signed_zero_preserved"]
        and (not r_bf16_fail["holds"])
        and r_bf16_wit["holds"]
        and r_ed10["holds"]
        and r_nn4["holds"]
    )
    if not ok:
        raise RuntimeError("One or more exact-numerics self-check certificates failed")

    return {
        "status": "PASS",
        "version": VERSION,
        "checks": {
            "rounded_tree": r_tree["holds"],
            "rounded_tree_unavailable_bound_honest": not r_tree_unavail["holds"],
            "bf16_agreement_holds": r_bf16_agree["holds"],
            "bf16_neg_zero_u16": r_bf16_agree["summary"]["exact_u16"][1],
            "bf16_signed_zero_preserved": r_bf16_agree["summary"]["signed_zero_preserved"],
            "bf16_precursor_default_holds": r_bf16_fail["holds"],
            "bf16_precursor_witness_holds": r_bf16_wit["holds"],
            "bf16_precursor_double_round_diffs": r_bf16_wit["summary"]["double_rounding_diffs"],
            "ed10_dbm_steps": r_ed10["summary"]["steps"],
            "nn4_tree_min_raw": r_nn4["summary"]["min_raw"],
            "nn4_tree_max_raw": r_nn4["summary"]["max_raw"],
            "nn4_packet_digest": r_nn4["summary"]["packet_digest"],
        },
    }


def cmd_inspect() -> dict[str, Any]:
    return {
        "package": "exact-numerics",
        "import_name": "exact_numerics",
        "version": VERSION,
        "lean_root_namespace": "ExactNumerics",
        "lean_module_count": 17,
        "runtime_dependencies": ["numpy>=1.24", "verification-kernel>=0.1.0,<0.2"],
        "optional_extras": ["symbolic", "lightgbm", "win64-exp32"],
        "zero_torch_core": True,
        "zero_sympy_core": True,
        "zero_scipy_core": True,
        "zero_lightgbm_runtime": True,
        "boundary_ids": [b["boundary_id"] for b in BOUNDARIES],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="exact-numerics", description="Bit-exact IEEE-754 and tree-ensemble verifier CLI.")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("self-check", help="Run exact-numerics self-checks.")
    sub.add_parser("inspect", help="Report package version, dependencies, and optional extras.")
    sub.add_parser("boundary", help="Display formal mathematical boundaries (EN-B01..EN-B04).")
    args = ap.parse_args(argv)
    if args.command == "self-check":
        print(json.dumps(run_self_check(), indent=2, sort_keys=True))
        return 0
    if args.command == "inspect":
        print(json.dumps(cmd_inspect(), indent=2, sort_keys=True))
        return 0
    if args.command == "boundary":
        print(json.dumps({"version": VERSION, "boundaries": BOUNDARIES}, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
