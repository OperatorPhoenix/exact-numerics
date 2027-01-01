"""Standing Requirement #4 composition certificate engine for `exact-numerics` atop `verification-kernel`.

Wraps IEEE-754 rounded-tree, `bfloat16` conversion (with raw IEEE-754 bit-word and signed-zero
preservation before rational coercion), `ED10` DBM/octagon cycle, and `NN4` LightGBM-free
tree-ensemble box certificates in immutable `verification_kernel.certificates.core.Verdict`
objects with canonical SHA-256 `en_receipt_sha256` and fail-closed `verify_en_receipt_integrity()`.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
import verification_kernel as vk
from verification_kernel.certificates.core import (
    Refusal,
    Verdict,
    decide,
    is_consistent_verdict_payload,
    q,
    verify_verdict,
)
from verification_kernel.certificates.semantic_applicability import (
    SEMANTIC_C14_V3_SCHEMA,
    build_semantic_c14_v3_envelope,
    exact_dyadic,
    verify_semantic_c14_v3_envelope,
)

from . import bf16_bits
from .construct import native_tree_atlas
from . import ed10_cycle


EN_RECEIPT_SCHEMA = "exact-numerics-receipt/v1"

EN_OPERATION_THEOREMS: dict[str, tuple[str, str]] = {
    "rounded_tree": (
        "ExactNumerics.IEEE754.BitExactSummation.flTree_higham_bound",
        "geometric_radius_bound",
    ),
    "bf16_conversion": (
        "ExactNumerics.IEEE754.FloatCancellationFlipLaw.bf16_vs_fp32_silent_flip",
        "structural_invariance_law",
    ),
    "ed10_dbm_cycle": (
        "ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis.b32FloorRank_project_eq_signedRank_nearestWord",
        "structural_invariance_law",
    ),
    "nn4_tree_ensemble_box": (
        "ExactNumerics.ChartStability.GaugeBreakingDecisionStability.roundToGrid_monotone",
        "geometric_radius_bound",
    ),
}


class ExactNumericsRefusal(Refusal):
    """Fail-closed typed refusal for `exact-numerics` certificates and optional-extra gates."""


_VACUOUS_COUNT_KEYS = frozenset({"count", "sample_count", "n", "size"})


def _decision_projection_payload(
    *,
    operation: str,
    proposition_id: str,
    proposition_statement: str,
    certificate_status: str,
    exhaustive: bool,
    incompleteness_reasons: Sequence[str],
    holds: bool,
    summary: Mapping[str, Any],
    verdict_dict: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "operation": operation,
        "proposition_id": proposition_id,
        "proposition_statement": proposition_statement,
        "certificate_status": certificate_status,
        "exhaustive": bool(exhaustive),
        "incompleteness_reasons": list(incompleteness_reasons),
        "holds": bool(holds),
        "summary": dict(summary),
        "verdict_holds": bool(verdict_dict.get("holds")),
        "verdict_kind": verdict_dict.get("kind"),
        "verdict_theorem": verdict_dict.get("theorem"),
        "verdict_emitted": verdict_dict.get("emitted"),
        "verdict_predicates": verdict_dict.get("predicates"),
    }


def _decision_projection_digest(payload: Mapping[str, Any]) -> str:
    raw_v = payload.get("verdict")
    v_dict = raw_v if isinstance(raw_v, Mapping) else {}
    proj = _decision_projection_payload(
        operation=str(payload.get("operation", "")),
        proposition_id=str(payload.get("proposition_id", "")),
        proposition_statement=str(payload.get("proposition_statement", "")),
        certificate_status=str(payload.get("certificate_status", "")),
        exhaustive=bool(payload.get("exhaustive")),
        incompleteness_reasons=list(payload.get("incompleteness_reasons", [])),
        holds=bool(payload.get("holds")),
        summary=payload.get("summary") if isinstance(payload.get("summary"), Mapping) else {},
        verdict_dict=v_dict,
    )
    raw = json.dumps(proj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _receipt_digest(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "en_receipt_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_vacuous_count_only_claims(predicates: Sequence[Any]) -> bool:
    if not predicates:
        return True
    for p in predicates:
        if hasattr(p, "lhs") and hasattr(p, "op") and hasattr(p, "rhs"):
            key = str(p.lhs)
            op = str(p.op)
            rhs_raw = p.rhs
        elif isinstance(p, Mapping):
            key = str(p.get("lhs", p.get("key", "")))
            op = str(p.get("op", ""))
            rhs_raw = p.get("rhs", p.get("bound"))
        else:
            if len(p) < 4:
                return False
            key = str(p[1])
            op = str(p[2])
            rhs_raw = p[3]
        try:
            rhs_q = q(rhs_raw)
        except Exception:
            return False
        if not (key in _VACUOUS_COUNT_KEYS and op in (">=", ">") and rhs_q <= Fraction(1)):
            return False
    return True


def _verify_bf16_word_soundness(reloaded: Verdict, summary: Mapping[str, Any]) -> None:
    """Fail-closed check that `bf16_conversion` receipts preserve signed-zero and IEEE-754 bit semantics."""
    input_hex = summary.get("input_u64_hex")
    ex_u16 = summary.get("exact_u16")
    db_u16 = summary.get("double_rounded_u16")
    if not isinstance(input_hex, list) or len(input_hex) == 0:
        raise ExactNumericsRefusal(
            "missing-bf16-input-words",
            "bf16_conversion receipt requires non-empty summary.input_u64_hex",
        )
    if not isinstance(ex_u16, list) or not isinstance(db_u16, list):
        raise ExactNumericsRefusal("invalid-bf16-summary", "bf16 word arrays must be lists")
    if not (len(input_hex) == len(ex_u16) == len(db_u16)):
        raise ExactNumericsRefusal("bf16-length-mismatch", "bf16 word arrays differ in length")
    allow_specials = summary.get("allow_specials", False)
    if type(allow_specials) is not bool:
        raise ExactNumericsRefusal("invalid-allow-specials", repr(allow_specials))
    raw_bits: list[int] = []
    for idx, hx in enumerate(input_hex):
        if not isinstance(hx, str) or not hx.startswith("0x") or len(hx) != 18:
            raise ExactNumericsRefusal("invalid-u64-hex", f"input_u64_hex[{idx}] invalid: {hx!r}")
        try:
            raw_bits.append(int(hx, 16))
        except ValueError as exc:
            raise ExactNumericsRefusal("invalid-u64-hex", f"input_u64_hex[{idx}] invalid hex: {hx!r}") from exc
    try:
        sem = bf16_bits.compare_bf16_conversion_semantics(
            raw_bits,
            allow_specials=allow_specials,
            raw_u64=True,
        )
    except ValueError as exc:
        raise ExactNumericsRefusal("bf16-semantics-refused", str(exc)) from exc

    if summary.get("count") != sem["count"]:
        raise ExactNumericsRefusal("bf16-count-mismatch", f"count={summary.get('count')!r} != {sem['count']}")
    if ex_u16 != sem["exact_u16"] or db_u16 != sem["double_rounded_u16"]:
        raise ExactNumericsRefusal(
            "bf16-word-mismatch",
            f"exact_u16/double_rounded_u16 disagree with recomputed IEEE-754 conversion from input_u64_hex",
        )
    if "exact_u16_hex" in summary and summary["exact_u16_hex"] != sem["exact_u16_hex"]:
        raise ExactNumericsRefusal("bf16-word-hex-mismatch", "exact_u16_hex disagrees with recomputed words")
    if "double_rounded_u16_hex" in summary and summary["double_rounded_u16_hex"] != sem["double_rounded_u16_hex"]:
        raise ExactNumericsRefusal("bf16-word-hex-mismatch", "double_rounded_u16_hex disagrees with recomputed words")
    if summary.get("double_rounding_diffs") != sem["double_rounding_diffs"]:
        raise ExactNumericsRefusal(
            "bf16-diffs-mismatch",
            f"double_rounding_diffs={summary.get('double_rounding_diffs')!r} != {sem['double_rounding_diffs']}",
        )
    if "word_diffs" in summary and summary["word_diffs"] != sem["word_diffs"]:
        raise ExactNumericsRefusal(
            "bf16-word-diffs-mismatch",
            f"word_diffs={summary.get('word_diffs')!r} != {sem['word_diffs']}",
        )
    for flag in (
        "mathematical_rational_equal",
        "ieee754_numerical_equal",
        "ieee754_word_equal",
        "signed_zero_preserved",
        "nan_semantic_equivalent",
        "nan_payload_preserved",
        "direct_rne_vs_double_rounding_equal",
    ):
        expected_v = sem[flag]
        actual_v = summary.get(flag)
        if expected_v is None:
            if actual_v is not None:
                raise ExactNumericsRefusal("bf16-semantic-flag-mismatch", f"{flag}={actual_v!r} != None")
        else:
            if type(actual_v) is not bool or actual_v is not expected_v:
                raise ExactNumericsRefusal("bf16-semantic-flag-mismatch", f"{flag}={actual_v!r} != {expected_v!r}")

    em = reloaded.emitted
    if em.get("count") != q(sem["count"]):
        raise ExactNumericsRefusal("bf16-emitted-mismatch", "verdict.emitted.count disagrees with input_u64_hex")
    if em.get("double_rounding_diffs") != q(sem["double_rounding_diffs"]):
        raise ExactNumericsRefusal(
            "bf16-emitted-mismatch",
            "verdict.emitted.double_rounding_diffs disagrees with recomputed conversion",
        )
    if "word_diffs" in em and em["word_diffs"] != q(sem["word_diffs"]):
        raise ExactNumericsRefusal("bf16-emitted-mismatch", "verdict.emitted.word_diffs disagrees with recomputed conversion")
    if em.get("signed_zero_preserved") != q(1 if sem["signed_zero_preserved"] else 0):
        raise ExactNumericsRefusal(
            "signed-zero-emitted-mismatch",
            "signed_zero_preserved disagrees between recomputed conversion and verdict.emitted",
        )
    if em.get("ieee754_word_equal") != q(1 if sem["ieee754_word_equal"] else 0):
        raise ExactNumericsRefusal(
            "word-equal-emitted-mismatch",
            "ieee754_word_equal disagrees between recomputed conversion and verdict.emitted",
        )
    if em.get("direct_rne_vs_double_rounding_equal") != q(1 if sem["direct_rne_vs_double_rounding_equal"] else 0):
        raise ExactNumericsRefusal(
            "direct-vs-double-emitted-mismatch",
            "direct_rne_vs_double_rounding_equal disagrees between recomputed conversion and verdict.emitted",
        )


def _verify_bound_soundness(
    *,
    reloaded: Verdict,
    summary: Mapping[str, Any],
    certificate_status: str,
    exhaustive: bool,
    operation: str = "",
) -> None:
    em = reloaded.emitted
    if "exact_ticks" in em and "rounded_ticks" in em and "measured_abs_error_ticks" in em:
        expected_err = abs(em["exact_ticks"] - em["rounded_ticks"])
        if em["measured_abs_error_ticks"] != expected_err:
            raise ExactNumericsRefusal(
                "measured-error-mismatch",
                f"measured_abs_error_ticks={em['measured_abs_error_ticks']} != |{em['exact_ticks']} - {em['rounded_ticks']}|",
            )
    if "analytical_bound_available" in em:
        avail = em["analytical_bound_available"]
        if avail not in (Fraction(0), Fraction(1)):
            raise ExactNumericsRefusal("invalid-bound-availability-flag", repr(avail))
        if avail == Fraction(0):
            if "analytical_error_bound_ticks" in em or "error_bound_ticks" in em:
                raise ExactNumericsRefusal(
                    "forged-bound-when-unavailable",
                    "Numeric analytical error bound must be omitted when analytical_bound_available == 0",
                )
            if summary.get("analytical_error_bound_ticks") is not None or summary.get("absolute_error_bound_ticks") is not None:
                raise ExactNumericsRefusal(
                    "forged-summary-bound-when-unavailable",
                    "Summary analytical_error_bound_ticks/absolute_error_bound_ticks must be None when unavailable",
                )
            if reloaded.holds or certificate_status != "bounded_incomplete" or exhaustive:
                raise ExactNumericsRefusal(
                    "invalid-unavailable-bound-status",
                    f"Unavailable analytical bound requires holds=False, bounded_incomplete, exhaustive=False; got holds={reloaded.holds}, status={certificate_status}, exhaustive={exhaustive}",
                )
        else:
            if "analytical_error_bound_ticks" not in em:
                raise ExactNumericsRefusal(
                    "missing-analytical-bound",
                    "analytical_error_bound_ticks required when analytical_bound_available == 1",
                )
            bnd = em["analytical_error_bound_ticks"]
            if bnd < Fraction(0):
                raise ExactNumericsRefusal("negative-error-bound", f"analytical_error_bound_ticks={bnd} < 0")
            if "measured_abs_error_ticks" in em and em["measured_abs_error_ticks"] > bnd:
                raise ExactNumericsRefusal(
                    "unsound-error-bound",
                    f"measured_abs_error_ticks={em['measured_abs_error_ticks']} exceeds analytical_error_bound_ticks={bnd}",
                )
            if summary.get("analytical_error_bound_ticks") != str(bnd):
                raise ExactNumericsRefusal(
                    "summary-bound-mismatch",
                    f"summary analytical_error_bound_ticks={summary.get('analytical_error_bound_ticks')!r} != {str(bnd)!r}",
                )
    if "min_raw" in em and "max_raw" in em:
        if em["min_raw"] > em["max_raw"]:
            raise ExactNumericsRefusal(
                "inverted-interval-bound",
                f"min_raw={em['min_raw']} > max_raw={em['max_raw']}",
            )
    if operation == "bf16_conversion":
        _verify_bf16_word_soundness(reloaded, summary)


def _seal_receipt(
    *,
    operation: str,
    proposition_id: str,
    proposition_statement: str,
    verdict: Verdict,
    certificate_status: str,
    exhaustive: bool,
    incompleteness_reasons: Sequence[str] = (),
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    verdict.verify_consistency()
    if not isinstance(proposition_id, str) or not proposition_id.strip():
        raise ExactNumericsRefusal("missing-proposition-id", "Non-empty proposition_id required")
    if not isinstance(proposition_statement, str) or not proposition_statement.strip():
        raise ExactNumericsRefusal("missing-proposition-statement", "Non-empty proposition_statement required")
    if _is_vacuous_count_only_claims(verdict.predicates):
        raise ExactNumericsRefusal("vacuous-predicate", f"{operation}: verdict predicates test sample count only")
    reasons = [str(r) for r in incompleteness_reasons]
    if certificate_status == "exact" and (not exhaustive or bool(reasons)):
        raise ExactNumericsRefusal(
            "invalid-exact-status",
            f"{operation}: cannot seal certificate_status='exact' when exhaustive={exhaustive}, reasons={reasons}",
        )
    if certificate_status == "bounded_incomplete" and (exhaustive and not reasons):
        raise ExactNumericsRefusal(
            "invalid-bounded-status",
            f"{operation}: bounded_incomplete requires exhaustive=False or non-empty incompleteness_reasons",
        )
    if certificate_status not in ("exact", "bounded_incomplete"):
        raise ExactNumericsRefusal("invalid-certificate-status", repr(certificate_status))
    summary_dict = dict(summary or {})
    _verify_bound_soundness(
        reloaded=verdict,
        summary=summary_dict,
        certificate_status=certificate_status,
        exhaustive=bool(exhaustive),
        operation=operation,
    )
    verdict_dict = verdict.to_dict()
    thm_fqn, interp_tier = EN_OPERATION_THEOREMS.get(
        operation,
        ("ExactNumerics.IEEE754.BitExactSummation.flTree_higham_bound", "structural_invariance_law"),
    )
    is_exact = certificate_status == "exact"
    c14_env = build_semantic_c14_v3_envelope(
        package="exact-numerics",
        callable_name=f"certify_{operation}",
        theorem_fqn=thm_fqn,
        interpretation_tier=interp_tier,
        verdict_kind=verdict.kind,
        emitted=verdict.emitted,
        predicates=verdict.predicates,
        premise_discharge={
            "exact_arithmetic_and_exhaustive_scope": {
                "provenance": "verified" if is_exact else "unresolved",
                "discharged": bool(is_exact and exhaustive and not reasons),
                "detail": "exhaustive_exact" if is_exact else ",".join(reasons),
            },
        },
        summary=summary_dict,
        measurement_available=is_exact,
        measured_conclusion_holds=bool(verdict.holds),
        notes=proposition_statement,
    )
    receipt: dict[str, Any] = {
        "schema": EN_RECEIPT_SCHEMA,
        "schema_version": SEMANTIC_C14_V3_SCHEMA,
        "operation": operation,
        "proposition_id": proposition_id,
        "proposition_statement": proposition_statement,
        "theorem_fqn": c14_env["theorem_fqn"],
        "interpretation_tier": c14_env["interpretation_tier"],
        "premises_verified": c14_env["premises_verified"],
        "theorem_applicability": c14_env["theorem_applicability"],
        "certificate_status": certificate_status,
        "exhaustive": bool(exhaustive),
        "incompleteness_reasons": reasons,
        "holds": bool(verdict.holds),
        "verdict": verdict_dict,
        "summary": summary_dict,
        "semantic_c14_v3": c14_env,
    }
    receipt["decision_projection_sha256"] = _decision_projection_digest(receipt)
    receipt["en_receipt_sha256"] = _receipt_digest(receipt)
    return receipt


def verify_en_receipt_integrity(receipt_or_verdict: Mapping[str, Any] | Verdict) -> dict[str, Any] | Verdict:
    """Fail-closed integrity, bound-soundness, word-fidelity, and predicate-relevance check."""
    if isinstance(receipt_or_verdict, Verdict):
        try:
            return verify_verdict(receipt_or_verdict)
        except Refusal as exc:
            raise ExactNumericsRefusal("inconsistent-verdict", str(exc)) from exc

    if not isinstance(receipt_or_verdict, Mapping):
        raise ExactNumericsRefusal("invalid-receipt", f"Expected mapping, got {type(receipt_or_verdict).__name__}")
    if receipt_or_verdict.get("schema") != EN_RECEIPT_SCHEMA:
        raise ExactNumericsRefusal("invalid-receipt-schema", repr(receipt_or_verdict.get("schema")))
    expected_sha = receipt_or_verdict.get("en_receipt_sha256")
    if not isinstance(expected_sha, str) or expected_sha != _receipt_digest(receipt_or_verdict):
        raise ExactNumericsRefusal("receipt-digest-mismatch", "en_receipt_sha256 does not match canonical payload")
    expected_proj = receipt_or_verdict.get("decision_projection_sha256")
    if not isinstance(expected_proj, str) or expected_proj != _decision_projection_digest(receipt_or_verdict):
        raise ExactNumericsRefusal(
            "decision-projection-mismatch",
            "decision_projection_sha256 does not match canonical decision projection",
        )

    prop_id = receipt_or_verdict.get("proposition_id")
    prop_stmt = receipt_or_verdict.get("proposition_statement")
    if not isinstance(prop_id, str) or not prop_id.strip():
        raise ExactNumericsRefusal("missing-proposition-id", "proposition_id missing or empty")
    if not isinstance(prop_stmt, str) or not prop_stmt.strip():
        raise ExactNumericsRefusal("missing-proposition-statement", "proposition_statement missing or empty")

    status = receipt_or_verdict.get("certificate_status")
    exhaustive = receipt_or_verdict.get("exhaustive")
    reasons = receipt_or_verdict.get("incompleteness_reasons")
    summary = receipt_or_verdict.get("summary")
    operation = str(receipt_or_verdict.get("operation", ""))
    if status not in ("exact", "bounded_incomplete"):
        raise ExactNumericsRefusal("invalid-certificate-status", repr(status))
    if type(exhaustive) is not bool:
        raise ExactNumericsRefusal("invalid-exhaustive-flag", repr(exhaustive))
    if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
        raise ExactNumericsRefusal("invalid-incompleteness-reasons", repr(reasons))
    if not isinstance(summary, Mapping):
        raise ExactNumericsRefusal("invalid-summary", repr(type(summary).__name__))
    if status == "exact" and (not exhaustive or len(reasons) > 0):
        raise ExactNumericsRefusal(
            "forged-exact-status",
            f"exact status contradicts exhaustive={exhaustive}, reasons={reasons}",
        )
    if status == "bounded_incomplete" and (exhaustive and len(reasons) == 0):
        raise ExactNumericsRefusal(
            "invalid-bounded-status",
            "bounded_incomplete requires exhaustive=False or non-empty incompleteness_reasons",
        )

    raw_v = receipt_or_verdict.get("verdict")
    if not isinstance(raw_v, Mapping) or not is_consistent_verdict_payload(raw_v):
        raise ExactNumericsRefusal("inconsistent-embedded-verdict", "Embedded vk.Verdict payload failed consistency check")
    try:
        reloaded = verify_verdict(raw_v)
    except Refusal as exc:
        raise ExactNumericsRefusal("inconsistent-embedded-verdict", str(exc)) from exc

    if _is_vacuous_count_only_claims(reloaded.predicates):
        raise ExactNumericsRefusal("vacuous-predicate", "Embedded verdict predicates test sample count only")

    outer_holds = receipt_or_verdict.get("holds")
    if type(outer_holds) is not bool or outer_holds != reloaded.holds:
        raise ExactNumericsRefusal(
            "holds-mismatch",
            f"Outer holds={outer_holds!r} disagrees with verified verdict.holds={reloaded.holds!r}",
        )

    _verify_bound_soundness(
        reloaded=reloaded,
        summary=summary,
        certificate_status=status,
        exhaustive=exhaustive,
        operation=operation,
    )
    if receipt_or_verdict.get("schema_version") == SEMANTIC_C14_V3_SCHEMA or "semantic_c14_v3" in receipt_or_verdict:
        if "semantic_c14_v3" not in receipt_or_verdict:
            raise ExactNumericsRefusal(
                "missing-semantic-c14-v3",
                "schema_version=open-library-semantic-c14/v3 requires embedded semantic_c14_v3 envelope",
            )
        c14 = receipt_or_verdict["semantic_c14_v3"]
        try:
            verify_semantic_c14_v3_envelope(c14)
        except Refusal as exc:
            raise ExactNumericsRefusal("invalid-semantic-c14-v3", str(exc)) from exc
        if receipt_or_verdict.get("theorem_applicability") != c14.get("theorem_applicability"):
            raise ExactNumericsRefusal(
                "theorem-applicability-mismatch",
                "Outer theorem_applicability disagrees with embedded semantic_c14_v3",
            )
        if receipt_or_verdict.get("theorem_fqn") != c14.get("theorem_fqn"):
            raise ExactNumericsRefusal(
                "theorem-fqn-mismatch",
                "Outer theorem_fqn disagrees with embedded semantic_c14_v3",
            )
        if c14.get("holds") != outer_holds:
            raise ExactNumericsRefusal(
                "semantic-c14-holds-mismatch",
                f"Outer holds={outer_holds!r} disagrees with embedded semantic_c14_v3.holds={c14.get('holds')!r}",
            )
        if c14.get("summary") != dict(summary):
            raise ExactNumericsRefusal(
                "semantic-c14-summary-mismatch",
                "Outer summary disagrees with embedded semantic_c14_v3.summary",
            )
    return dict(receipt_or_verdict)


def certify_rounded_tree_with_vk(tree: Any, *, mantissa_bits: int = 23, binary32: bool = True) -> dict[str, Any]:
    """Certify a rounded reduction tree via `vk.certify("rounded-tree")` with strict bound soundness."""
    res = vk.certify({"mode": "rounded-tree", "tree": tree, "mantissa_bits": mantissa_bits, "binary32": binary32})
    exact_ticks = q(res["exact_ticks"])
    rounded_ticks = q(res["rounded_ticks"])
    measured_abs_error_ticks = abs(exact_ticks - rounded_ticks)
    raw_bound = res.get("absolute_error_bound_ticks")
    strict_pos = bool(res["strict_positive_certified"])
    certified_int = q(1 if strict_pos else 0)

    prop_id = "en.rounded_tree.analytic_error_enclosure_and_sign"
    prop_stmt = (
        "Analytical error bound is available, encloses |exact_ticks - rounded_ticks|, "
        "and certifies strict positive rounded-tree sign."
    )

    if raw_bound is None:
        summary = dict(res)
        summary.update({
            "exact_ticks": str(exact_ticks),
            "rounded_ticks": str(rounded_ticks),
            "measured_abs_error_ticks": str(measured_abs_error_ticks),
            "analytical_error_bound_ticks": None,
            "absolute_error_bound_ticks": None,
            "trajectory_evaluation_status": "exact_dyadic_ticks",
            "analytical_bound_status": "unavailable_hypothesis_failed",
        })
        v = decide(
            "exact-identity",
            "exact-numerics:rounded-tree",
            {
                "exact_ticks": exact_ticks,
                "rounded_ticks": rounded_ticks,
                "measured_abs_error_ticks": measured_abs_error_ticks,
                "analytical_bound_available": q(0),
                "strict_positive_certified": certified_int,
            },
            [
                ("analytical error bound available", "analytical_bound_available", "==", 1),
                ("strict positive certified", "strict_positive_certified", "==", 1),
            ],
        )
        return _seal_receipt(
            operation="rounded_tree",
            proposition_id=prop_id,
            proposition_statement=prop_stmt,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            incompleteness_reasons=["analytical_error_bound_unavailable_hypothesis_failed"],
            summary=summary,
        )

    analytical_bound = q(raw_bound)
    if analytical_bound < Fraction(0) or measured_abs_error_ticks > analytical_bound:
        raise ExactNumericsRefusal(
            "unsound-error-bound",
            f"measured_abs_error_ticks={measured_abs_error_ticks} exceeds analytical_bound={analytical_bound}",
        )
    summary = dict(res)
    summary.update({
        "exact_ticks": str(exact_ticks),
        "rounded_ticks": str(rounded_ticks),
        "measured_abs_error_ticks": str(measured_abs_error_ticks),
        "analytical_error_bound_ticks": str(analytical_bound),
        "absolute_error_bound_ticks": str(analytical_bound),
        "trajectory_evaluation_status": "exact_dyadic_ticks",
        "analytical_bound_status": "certified_analytic_enclosure",
    })
    v = decide(
        "exact-identity",
        "exact-numerics:rounded-tree",
        {
            "exact_ticks": exact_ticks,
            "rounded_ticks": rounded_ticks,
            "measured_abs_error_ticks": measured_abs_error_ticks,
            "analytical_bound_available": q(1),
            "analytical_error_bound_ticks": analytical_bound,
            "strict_positive_certified": certified_int,
        },
        [
            ("analytical error bound available", "analytical_bound_available", "==", 1),
            ("analytical bound encloses measured error", "analytical_error_bound_ticks", ">=", measured_abs_error_ticks),
            ("strict positive certified", "strict_positive_certified", "==", 1),
        ],
    )
    return _seal_receipt(
        operation="rounded_tree",
        proposition_id=prop_id,
        proposition_statement=prop_stmt,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        summary=summary,
    )


def certify_bf16_conversion_exact(
    values: Sequence[Any],
    *,
    proposition: str = "zero_double_rounding_disagreement",
    allow_specials: bool = False,
    raw_u64: bool = False,
) -> dict[str, Any]:
    """Compare single-rounding exact RNE vs double-rounded `float64 -> float32 -> bfloat16` with signed-zero & bit fidelity.

    Inspects raw IEEE-754 `uint64` words BEFORE any rational conversion so `-0.0` (`0x8000000000000000`)
    is preserved verbatim as `0x8000` (never silently normalized to `+0.0` / `0x0000`).

    Explicitly separates in `summary`:
      1. `mathematical_rational_equal` (`-0.0 == +0.0` in Q; `None` if any `+-inf`/`NaN` present),
      2. `ieee754_numerical_equal` (IEEE-754 `==` on decoded `bf16` values; `NaN != NaN`),
      3. `ieee754_word_equal` (bit-for-bit `uint16` equality),
      4. `signed_zero_preserved` (`+0.0 -> 0x0000`, `-0.0 -> 0x8000` in both paths),
      5. `nan_semantic_equivalent` vs `nan_payload_preserved` (`qNaN` canonicalization & `sNaN` quietening),
      6. `direct_rne_vs_double_rounding_equal` (bit-word agreement on all non-NaN values and semantic NaN agreement).

    Substantive propositions:
      - `proposition="zero_double_rounding_disagreement"` (default): certifies `double_rounding_diffs == 0`
        and `signed_zero_preserved == 1`.
      - `proposition="double_rounding_disagreement_witness"`: certifies `double_rounding_diffs >= 1`
        and `signed_zero_preserved == 1`.
      - `proposition="signed_zero_and_word_fidelity"`: certifies `signed_zero_preserved == 1`,
        `ieee754_word_equal == 1`, and `direct_rne_vs_double_rounding_equal == 1`.
    """
    try:
        sem = bf16_bits.compare_bf16_conversion_semantics(
            values,
            allow_specials=allow_specials,
            raw_u64=raw_u64,
        )
    except ValueError as exc:
        msg = str(exc)
        code = msg.split(":", 1)[0].strip() if ":" in msg else "invalid-input"
        raise ExactNumericsRefusal(code, msg) from exc

    if proposition == "zero_double_rounding_disagreement":
        prop_id = "en.bf16.zero_double_rounding_disagreement"
        prop_stmt = (
            "Single-step exact RNE float64->bfloat16 agrees with double-rounded "
            "float64->float32->bfloat16 across every tested sample value while preserving signed zeros."
        )
        claims = [
            ("zero double-rounding disagreement across sample", "double_rounding_diffs", "==", 0),
            ("signed zero bits preserved", "signed_zero_preserved", "==", 1),
        ]
    elif proposition == "double_rounding_disagreement_witness":
        prop_id = "en.bf16.double_rounding_disagreement_witness"
        prop_stmt = (
            "Sample contains at least one witness where exact RNE float64->bfloat16 strictly "
            "diverges from double-rounded float64->float32->bfloat16 while preserving signed zeros."
        )
        claims = [
            ("double-rounding divergence witness present", "double_rounding_diffs", ">=", 1),
            ("signed zero bits preserved", "signed_zero_preserved", "==", 1),
        ]
    elif proposition == "signed_zero_and_word_fidelity":
        prop_id = "en.bf16.signed_zero_and_word_fidelity"
        prop_stmt = (
            "Every sample value preserves exact IEEE-754 signed-zero bits and bit-for-bit bfloat16 "
            "word agreement between direct RNE and double-rounded conversion."
        )
        claims = [
            ("signed zero bits preserved", "signed_zero_preserved", "==", 1),
            ("exact uint16 word equality across sample", "ieee754_word_equal", "==", 1),
            ("direct RNE vs double-rounding equality", "direct_rne_vs_double_rounding_equal", "==", 1),
        ]
    else:
        raise ExactNumericsRefusal(
            "unsupported-proposition",
            (
                f"Unknown bf16 proposition={proposition!r}; expected 'zero_double_rounding_disagreement', "
                "'double_rounding_disagreement_witness', or 'signed_zero_and_word_fidelity'"
            ),
        )

    diffs = int(sem["double_rounding_diffs"])
    v = decide(
        "exact-identity",
        f"exact-numerics:bf16:{proposition}",
        {
            "count": q(int(sem["count"])),
            "double_rounding_diffs": q(diffs),
            "word_diffs": q(int(sem["word_diffs"])),
            "signed_zero_preserved": q(1 if sem["signed_zero_preserved"] else 0),
            "ieee754_word_equal": q(1 if sem["ieee754_word_equal"] else 0),
            "direct_rne_vs_double_rounding_equal": q(1 if sem["direct_rne_vs_double_rounding_equal"] else 0),
        },
        claims,
    )
    return _seal_receipt(
        operation="bf16_conversion",
        proposition_id=prop_id,
        proposition_statement=prop_stmt,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        summary={
            "proposition": proposition,
            "allow_specials": bool(allow_specials),
            "raw_u64": bool(raw_u64),
            "count": int(sem["count"]),
            "input_u64_hex": list(sem["input_u64_hex"]),
            "exact_u16": list(sem["exact_u16"]),
            "exact_u16_hex": list(sem["exact_u16_hex"]),
            "double_rounded_u16": list(sem["double_rounded_u16"]),
            "double_rounded_u16_hex": list(sem["double_rounded_u16_hex"]),
            "double_rounding_diffs": diffs,
            "word_diffs": int(sem["word_diffs"]),
            "mathematical_rational_equal": sem["mathematical_rational_equal"],
            "ieee754_numerical_equal": bool(sem["ieee754_numerical_equal"]),
            "ieee754_word_equal": bool(sem["ieee754_word_equal"]),
            "signed_zero_preserved": bool(sem["signed_zero_preserved"]),
            "nan_semantic_equivalent": bool(sem["nan_semantic_equivalent"]),
            "nan_payload_preserved": bool(sem["nan_payload_preserved"]),
            "direct_rne_vs_double_rounding_equal": bool(sem["direct_rne_vs_double_rounding_equal"]),
            "regime_counts": dict(sem["regime_counts"]),
            "per_element_semantics": list(sem["per_element_semantics"]),
        },
    )


def certify_ed10_dbm_cycle(
    *,
    start_word: int = ed10_cycle.BOX_HIGH_WORD,
    low_word: int = ed10_cycle.BOX_LOW_WORD,
    step_delta_num: int = -1,
    step_delta_den: int = 1,
    max_steps: int = 64,
) -> dict[str, Any]:
    """Replay an exact-rational vs IEEE-754 binary32 RNE DBM step chain and seal the verdict."""
    for arg_name, arg_val in (
        ("start_word", start_word),
        ("low_word", low_word),
        ("step_delta_num", step_delta_num),
        ("step_delta_den", step_delta_den),
        ("max_steps", max_steps),
    ):
        if isinstance(arg_val, bool) or not isinstance(arg_val, int):
            raise ExactNumericsRefusal("invalid-int-arg", f"{arg_name} must be an int (not bool), got {arg_val!r}")
    if max_steps < 1:
        raise ExactNumericsRefusal("invalid-max-steps", f"max_steps must be >= 1, got {max_steps}")
    if step_delta_den == 0:
        raise ExactNumericsRefusal("zero-denominator", "step_delta_den must be nonzero")
    cur_val = ed10_cycle.word_to_fraction(start_word)
    lo_val = ed10_cycle.word_to_fraction(low_word)
    delta = Fraction(step_delta_num, step_delta_den)
    steps = 0
    crossed = False
    while steps < max_steps:
        nxt_f32 = ed10_cycle.round_fraction_to_f32_rne(cur_val + delta)
        cur_val = Fraction(*nxt_f32.as_integer_ratio())
        steps += 1
        if cur_val < lo_val:
            crossed = True
            break
    status = "exact" if crossed else "bounded_incomplete"
    reasons = [] if crossed else [f"max_steps={max_steps} reached before crossing {lo_val}"]
    v = decide(
        "exact-identity",
        "exact-numerics:ed10-dbm-cycle-replay",
        {"steps": q(steps), "crossed": q(1 if crossed else 0), "final_value": cur_val},
        [("crossed lower box wall", "crossed", "==", 1)],
    )
    return _seal_receipt(
        operation="ed10_dbm_cycle",
        proposition_id="en.ed10.binary32_dbm_lower_wall_crossing",
        proposition_statement=f"Binary32 RNE DBM decrement trajectory from {start_word:#010x} crosses below {lo_val} within {max_steps} steps.",
        verdict=v,
        certificate_status=status,
        exhaustive=crossed,
        incompleteness_reasons=reasons,
        summary={"steps": steps, "crossed": crossed, "final_value": str(cur_val)},
    )


def certify_tree_ensemble_box(
    dump: Mapping[str, Any],
    *,
    source_id: str = "json-tree-dump",
    lower_threshold: str | int | Fraction = 0,
    cell_limit: int = 2000000,
) -> dict[str, Any]:
    """Compile a LightGBM-free JSON regression tree dump via `native_tree_atlas` and seal its exact box enclosure."""
    packet = native_tree_atlas.compile(dict(dump), source_id, cell_limit=cell_limit)
    pkt_digest = native_tree_atlas.digest(packet)
    vals = [native_tree_atlas.scalar(t["raw"]) for t in packet["terminals"]]
    min_val = Fraction(*min(vals).as_integer_ratio())
    max_val = Fraction(*max(vals).as_integer_ratio())
    if isinstance(cell_limit, bool) or not isinstance(cell_limit, int) or cell_limit < 1:
        raise ExactNumericsRefusal("invalid-cell-limit", f"cell_limit must be positive int, got {cell_limit!r}")
    try:
        thr = exact_dyadic(lower_threshold, field_name="lower_threshold")
    except Refusal as exc:
        raise ExactNumericsRefusal(exc.code, str(exc)) from exc
    v = decide(
        "exhaustive-premise-check",
        "exact-numerics:nn4-native-tree-atlas-box",
        {
            "atom_products": q(int(packet["counts"]["atom_products"])),
            "terminal_tuples": q(int(packet["counts"]["terminal_tuples"])),
            "min_raw": min_val,
            "max_raw": max_val,
            "margin_over_threshold": min_val - thr,
        },
        [
            ("ordered box", "max_raw", ">=", min_val),
            ("min output >= threshold", "min_raw", ">=", thr),
        ],
    )
    return _seal_receipt(
        operation="nn4_tree_ensemble_box",
        proposition_id="en.nn4.tree_ensemble_exact_box_lower_bound",
        proposition_statement=f"Exhaustive binary64 atom cover of {source_id} attains min_raw >= {thr} with min_raw <= max_raw.",
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        summary={
            "source": source_id,
            "packet_digest": pkt_digest,
            "trees": int(packet["trees"]),
            "atom_products": int(packet["counts"]["atom_products"]),
            "terminal_tuples": int(packet["counts"]["terminal_tuples"]),
            "min_raw": str(min_val),
            "max_raw": str(max_val),
        },
    )
