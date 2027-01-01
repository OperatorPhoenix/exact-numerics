"""`exact-numerics` (`v0.1.5`) — Bit-Exact IEEE-754 Arithmetic, Signed-Zero & NaN Semantics,
ED10 DBM/Octagon Galois Domains, Pure-NumPy BFloat16 Bit-Math, and Verified Tree-Ensemble Covers.

Zero `torch`, zero `sympy`, zero `scipy`, zero `lightgbm`, zero native DLLs in core;
depends strictly on `numpy>=1.24` and `verification-kernel>=0.1.1,<0.2`.
"""
from __future__ import annotations

from . import bf16_bits, consolidation, construct, ed10_cycle, geometry, recovered, selector_exact
from . import certificates
from .bf16_bits import (
    RawIEEE754Word,
    as_float64_values,
    bf16_round_f32,
    bf16_u16_from_f64_u64_double_rounded,
    bf16_u16_from_f64_u64_exact_rne,
    bf16_u16_to_f32,
    bf16_u16_to_f64,
    classify_f64_word,
    compare_bf16_conversion_semantics,
    f32_to_bf16_u16,
    f64_to_bf16_u16_double_rounded,
    f64_to_bf16_u16_exact_rne,
    f64_to_u64,
    u64_to_f64,
    validate_ieee754_vector_1d,
)
from .certificates import (
    EN_RECEIPT_SCHEMA,
    ExactNumericsRefusal,
    certify_bf16_conversion_exact,
    certify_ed10_dbm_cycle,
    certify_rounded_tree_with_vk,
    certify_tree_ensemble_box,
    verify_en_receipt_integrity,
)

__version__ = "0.1.6"

__all__ = [
    "__version__",
    "bf16_bits",
    "certificates",
    "consolidation",
    "construct",
    "ed10_cycle",
    "geometry",
    "recovered",
    "selector_exact",
    "RawIEEE754Word",
    "f64_to_u64",
    "u64_to_f64",
    "classify_f64_word",
    "validate_ieee754_vector_1d",
    "bf16_u16_from_f64_u64_exact_rne",
    "bf16_u16_from_f64_u64_double_rounded",
    "compare_bf16_conversion_semantics",
    "f32_to_bf16_u16",
    "bf16_u16_to_f32",
    "bf16_u16_to_f64",
    "bf16_round_f32",
    "f64_to_bf16_u16_double_rounded",
    "f64_to_bf16_u16_exact_rne",
    "as_float64_values",
    "EN_RECEIPT_SCHEMA",
    "ExactNumericsRefusal",
    "certify_rounded_tree_with_vk",
    "certify_bf16_conversion_exact",
    "certify_ed10_dbm_cycle",
    "certify_tree_ensemble_box",
    "verify_en_receipt_integrity",
]
