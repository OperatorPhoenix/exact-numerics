"""Bit-exact IEEE-754 `bfloat16` round-to-nearest-even (`uint16`/`uint32`) arithmetic in pure NumPy.

Zero `torch` dependency. Matches `torch.bfloat16` (`float32 -> bfloat16` and double-rounded
`float64 -> float32 -> bfloat16`) bit-for-bit across the entire non-NaN domain (signed zeros,
subnormals, normals, ties-to-even, overflow to `+-inf`), preserves IEEE-754 quiet `NaN`
semantics (portable `0x7FC0` quiet NaN, semantically equivalent to PyTorch's `0xFFFF` NaN
payload without claiming NaN payload bit-identity), and exposes exact single-rounding
`float64 -> bfloat16` together with raw IEEE-754 bit-word inspection before rational coercion.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
import struct
from typing import Any

import numpy as np


_F64_SIGN_MASK = 0x8000000000000000
_F64_EXP_MASK = 0x7FF0000000000000
_F64_MANT_MASK = 0x000FFFFFFFFFFFFF
_F64_QNAN_BIT = 0x0008000000000000
_BF16_QNAN_BIT = 0x0040


@dataclass(frozen=True)
class RawIEEE754Word:
    """Explicit raw 64-bit IEEE-754 binary64 bit pattern (`0 <= u64 < 2**64`).

    Preserves signaling NaN (`sNaN`) and quiet NaN (`qNaN`) payloads as well as `-0.0`
    (`0x8000000000000000`) independently of host FPU quietening behavior.
    """

    u64: int

    def __post_init__(self) -> None:
        if isinstance(self.u64, bool) or not isinstance(self.u64, int):
            raise ValueError(f"RawIEEE754Word.u64 must be int (not bool), got {self.u64!r}")
        if self.u64 < 0 or self.u64 >= (1 << 64):
            raise ValueError(f"RawIEEE754Word.u64 out of uint64 range: {self.u64:#x}")


def f64_to_u64(val: float) -> int:
    """Return the exact unsigned 64-bit IEEE-754 bit pattern of a Python `float`."""
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def u64_to_f64(bits: int) -> float:
    """Reinterpret an unsigned 64-bit integer as a Python `float`."""
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 0 or bits >= (1 << 64):
        raise ValueError(f"Invalid uint64 bit pattern: {bits!r}")
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def f32_to_bf16_u16(x: Any) -> np.ndarray:
    """Convert scalar or array to IEEE-754 `bfloat16` bit-words (`np.uint16`) via exact RNE from `float32`."""
    arr = np.asarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    exp = u32 & np.uint32(0x7F800000)
    mant = u32 & np.uint32(0x007FFFFF)
    is_nan = (exp == np.uint32(0x7F800000)) & (mant != np.uint32(0))
    # IEEE-754 round-to-nearest-even: bias = 0x7FFF + ((u32 >> 16) & 1)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    # Quiet NaN canonicalization matching torch/IEEE-754 (keep sign, set quiet bit 0x0040)
    qnan = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, qnan, rounded)


def bf16_u16_to_f32(u16: Any) -> np.ndarray:
    """Convert `bfloat16` bit-words (`np.uint16`) to exact `np.float32` values."""
    arr = np.asarray(u16, dtype=np.uint16)
    u32 = arr.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def bf16_u16_to_f64(u16: Any) -> np.ndarray:
    """Convert `bfloat16` bit-words (`np.uint16`) to exact `np.float64` values."""
    return bf16_u16_to_f32(u16).astype(np.float64)


def bf16_round_f32(x: Any) -> np.ndarray:
    """Round `float32` values to `bfloat16` via RNE and return their exact `float32` values."""
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def f64_to_bf16_u16_double_rounded(x: Any) -> np.ndarray:
    """Double-rounded `float64 -> float32 -> bfloat16` (`uint16`), matching `torch.tensor(x, float64).to(bfloat16)`."""
    with np.errstate(over="ignore"):
        f32 = np.asarray(x, dtype=np.float64).astype(np.float32)
    return f32_to_bf16_u16(f32)


def _fraction_abs_to_bf16_u16_rne(aq: Fraction, sign: int) -> int:
    """Single-rounding exact IEEE-754 RNE for exact nonnegative `Fraction` magnitude `aq` and sign bit."""
    if aq == 0:
        return sign << 15
    num, den = aq.numerator, aq.denominator
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    if e < -126:
        # Subnormal bfloat16 quantum = 2^-133
        scaled = aq * (1 << 133)
        quot, rem = divmod(scaled.numerator, scaled.denominator)
        twice = 2 * rem
        if twice > scaled.denominator or (twice == scaled.denominator and (quot & 1) == 1):
            quot += 1
        if quot >= 128:
            # Rounded up to smallest normal 2^-126
            return (sign << 15) | (1 << 7)
        return (sign << 15) | quot
    shift = 7 - e
    scaled = aq * Fraction(1 << shift, 1) if shift >= 0 else aq / Fraction(1 << (-shift), 1)
    quot, rem = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * rem
    if twice > scaled.denominator or (twice == scaled.denominator and (quot & 1) == 1):
        quot += 1
    if quot >= 256:
        quot >>= 1
        e += 1
    if e > 127:
        return (sign << 15) | 0x7F80
    exp_bits = e + 127
    mant_bits = quot & 0x7F
    return (sign << 15) | (exp_bits << 7) | mant_bits


def _f64_u64_to_exact_fraction(bits: int) -> Fraction | None:
    """Decode a raw 64-bit IEEE-754 binary64 word to exact `Fraction`, or `None` for `+-inf`/`NaN`."""
    exp_raw = (bits & _F64_EXP_MASK) >> 52
    mant = bits & _F64_MANT_MASK
    sign = (bits >> 63) & 1
    if exp_raw == 0x7FF:
        return None
    if exp_raw == 0:
        if mant == 0:
            return Fraction(0, 1)
        mag = Fraction(mant, 1 << 1074)
    else:
        sig = (1 << 52) | mant
        shift = exp_raw - 1023 - 52
        mag = Fraction(sig << shift, 1) if shift >= 0 else Fraction(sig, 1 << (-shift))
    return -mag if sign else mag


def classify_f64_word(bits: int) -> dict[str, Any]:
    """Classify a raw 64-bit IEEE-754 binary64 word without losing sign, zero, or NaN payload bits."""
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 0 or bits >= (1 << 64):
        raise ValueError(f"Invalid uint64 bit pattern: {bits!r}")
    sign = (bits >> 63) & 1
    exp_raw = (bits & _F64_EXP_MASK) >> 52
    mant = bits & _F64_MANT_MASK
    is_nan = (exp_raw == 0x7FF) and (mant != 0)
    is_qnan = is_nan and bool(bits & _F64_QNAN_BIT)
    is_snan = is_nan and not bool(bits & _F64_QNAN_BIT)
    is_inf = (exp_raw == 0x7FF) and (mant == 0)
    is_zero = (exp_raw == 0) and (mant == 0)
    is_signed_zero_neg = is_zero and (sign == 1)
    is_f64_subnormal = (exp_raw == 0) and (mant != 0)

    if is_snan:
        category = "snan"
        bf16_regime = "snan"
    elif is_qnan:
        category = "qnan"
        bf16_regime = "qnan"
    elif is_inf:
        category = "inf_neg" if sign else "inf_pos"
        bf16_regime = category
    elif is_zero:
        category = "zero_neg" if sign else "zero_pos"
        bf16_regime = category
    elif is_f64_subnormal:
        category = "f64_subnormal"
        bf16_regime = "bf16_subnormal"
    else:
        category = "f64_normal"
        q_val = _f64_u64_to_exact_fraction(bits)
        aq = abs(q_val) if q_val is not None else Fraction(0, 1)
        min_normal_bf16 = Fraction(1, 1 << 126)
        # Overflow threshold to inf under RNE is (255/128) * 2^127 + 2^119 = (511/256) * 2^127
        overflow_thr = Fraction(511, 256) * (1 << 127)
        if aq >= overflow_thr:
            bf16_regime = "bf16_overflow_to_inf"
        elif aq < min_normal_bf16:
            bf16_regime = "bf16_subnormal"
        elif aq == min_normal_bf16:
            bf16_regime = "bf16_normal_subnormal_boundary"
        else:
            bf16_regime = "bf16_normal"

    return {
        "u64": bits,
        "u64_hex": f"0x{bits:016X}",
        "sign": sign,
        "exp_bits": exp_raw,
        "mantissa_bits": mant,
        "category": category,
        "bf16_regime": bf16_regime,
        "is_finite": not (is_nan or is_inf),
        "is_nan": is_nan,
        "is_qnan": is_qnan,
        "is_snan": is_snan,
        "is_inf": is_inf,
        "is_zero": is_zero,
        "is_signed_zero_neg": is_signed_zero_neg,
        "is_f64_subnormal": is_f64_subnormal,
    }


def bf16_u16_from_f64_u64_exact_rne(bits: int) -> int:
    """Single-rounding exact IEEE-754 RNE `binary64 u64 -> bfloat16 u16` directly from raw 64-bit bits."""
    info = classify_f64_word(bits)
    sign = info["sign"]
    if info["is_nan"]:
        # Portable canonical quiet NaN preserving sign bit (`0x7FC0` / `0xFFC0`)
        return (sign << 15) | 0x7FC0
    if info["is_inf"]:
        return (sign << 15) | 0x7F80
    if info["is_zero"]:
        return sign << 15
    q_val = _f64_u64_to_exact_fraction(bits)
    if q_val is None:
        return (sign << 15) | 0x7FC0
    return _fraction_abs_to_bf16_u16_rne(abs(q_val), sign)


def bf16_u16_from_f64_u64_double_rounded(bits: int) -> int:
    """Double-rounded `binary64 u64 -> binary32 -> bfloat16 u16` preserving `-0.0` and quietening `sNaN`."""
    info = classify_f64_word(bits)
    sign = info["sign"]
    if info["is_nan"]:
        # Preserve sign and top 7 payload bits while setting quiet bit `0x0040`, matching `f32_to_bf16_u16`
        top7 = (bits >> 45) & 0x7F
        return (sign << 15) | 0x7F80 | _BF16_QNAN_BIT | top7
    if info["is_inf"]:
        return (sign << 15) | 0x7F80
    if info["is_zero"]:
        return sign << 15
    val = u64_to_f64(bits)
    with np.errstate(over="ignore"):
        f32_val = np.float32(val)
    return int(f32_to_bf16_u16(f32_val))


def _f64_scalar_to_bf16_u16_exact(val: float) -> int:
    """Single-rounding exact IEEE-754 RNE `float64 -> bfloat16` bit-word (`0..65535`)."""
    return bf16_u16_from_f64_u64_exact_rne(f64_to_u64(val))


def f64_to_bf16_u16_exact_rne(x: Any) -> np.ndarray:
    """Single-rounding exact IEEE-754 RNE `float64 -> bfloat16` (`np.uint16`) without intermediate `float32`."""
    arr = np.asarray(x, dtype=np.float64)
    flat = [_f64_scalar_to_bf16_u16_exact(float(v)) for v in arr.ravel()]
    return np.asarray(flat, dtype=np.uint16).reshape(arr.shape)


def as_float64_values(values: Any, *, bf16_u16: bool = False) -> list[float]:
    """Read back a sequence, ndarray, or `uint16` bfloat16 array to a flat list of Python `float`s."""
    if bf16_u16:
        return bf16_u16_to_f64(values).reshape(-1).tolist()
    arr = np.asarray(values, dtype=np.float64)
    return arr.reshape(-1).tolist()


def _parse_input_to_f64_word(
    el: Any,
    *,
    field_name: str,
    allow_specials: bool = False,
    raw_u64: bool = False,
) -> tuple[int, Fraction | None]:
    """Extract raw IEEE-754 binary64 word `(bits, exact_q_or_None)` BEFORE any rational normalization.

    Preserves `-0.0` (`0x8000000000000000`) on `float`, `np.floating`, `RawIEEE754Word`, `raw_u64=True`,
    and negative-zero strings (`"-0.0"`). Rejects `bool`, `np.bool_`, nested containers, and (when
    `allow_specials=False`) `NaN` / `+-Inf`.
    """
    if isinstance(el, bool):
        raise ValueError(f"bool-input: {field_name}: bool {el!r} is not a numeric scalar")
    if isinstance(el, (list, tuple, Mapping)):
        raise ValueError(f"dimension-mismatch: {field_name}: nested container inside 1D vector")
    type_mod = type(el).__module__
    if type_mod == "numpy":
        if type(el).__name__ == "bool_":
            raise ValueError(f"bool-input: {field_name}: numpy.bool_ is not a numeric scalar")
        if hasattr(el, "ndim") and int(getattr(el, "ndim")) > 0:
            raise ValueError(f"dimension-mismatch: {field_name}: nested ndarray inside 1D vector")
        if isinstance(el, np.floating):
            bits = f64_to_u64(float(el))
            info = classify_f64_word(bits)
            if not info["is_finite"] and not allow_specials:
                raise ValueError(f"non-finite-input: {field_name}: non-finite float {el!r}")
            return bits, _f64_u64_to_exact_fraction(bits)
        el = el.item()
        return _parse_input_to_f64_word(
            el, field_name=field_name, allow_specials=allow_specials, raw_u64=raw_u64
        )
    if isinstance(el, RawIEEE754Word):
        info = classify_f64_word(el.u64)
        if not info["is_finite"] and not allow_specials:
            raise ValueError(f"non-finite-input: {field_name}: non-finite IEEE-754 word {info['u64_hex']}")
        return el.u64, _f64_u64_to_exact_fraction(el.u64)
    if raw_u64:
        if isinstance(el, int):
            if el < 0 or el >= (1 << 64):
                raise ValueError(f"non-exact-input: {field_name}: uint64 out of range {el!r}")
            info = classify_f64_word(el)
            if not info["is_finite"] and not allow_specials:
                raise ValueError(f"non-finite-input: {field_name}: non-finite IEEE-754 word {info['u64_hex']}")
            return el, _f64_u64_to_exact_fraction(el)
        raise ValueError(f"non-exact-input: {field_name}: raw_u64=True requires int or RawIEEE754Word")
    if isinstance(el, float):
        bits = f64_to_u64(el)
        info = classify_f64_word(bits)
        if not info["is_finite"] and not allow_specials:
            raise ValueError(f"non-finite-input: {field_name}: non-finite float {el!r}")
        return bits, _f64_u64_to_exact_fraction(bits)
    if isinstance(el, int):
        try:
            fval = float(el)
        except OverflowError as exc:
            if not allow_specials:
                raise ValueError(f"non-finite-input: {field_name}: int overflows binary64") from exc
            fval = float("-inf") if el < 0 else float("inf")
        bits = f64_to_u64(fval)
        return bits, Fraction(el, 1) if math.isfinite(fval) else None
    if isinstance(el, Fraction):
        try:
            fval = float(el)
        except OverflowError as exc:
            if not allow_specials:
                raise ValueError(f"non-finite-input: {field_name}: Fraction overflows binary64") from exc
            fval = float("-inf") if el < 0 else float("inf")
        if not math.isfinite(fval) and not allow_specials:
            raise ValueError(f"non-finite-input: {field_name}: Fraction overflows binary64")
        return f64_to_u64(fval), el if math.isfinite(fval) else None
    if isinstance(el, str):
        s = el.strip()
        if not s:
            raise ValueError(f"non-exact-input: {field_name}: empty string")
        low = s.lower()
        if low in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            if not allow_specials:
                raise ValueError(f"non-finite-input: {field_name}: non-finite string {el!r}")
            fval = float(low)
            bits = f64_to_u64(fval)
            if low == "-nan":
                bits = _F64_SIGN_MASK | 0x7FF8000000000000
            return bits, None
        try:
            q_val = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"non-exact-input: {field_name}: invalid numeric string {el!r}") from exc
        if q_val == 0 and s.startswith("-"):
            return _F64_SIGN_MASK, Fraction(0, 1)
        try:
            fval = float(q_val)
        except OverflowError as exc:
            if not allow_specials:
                raise ValueError(f"non-finite-input: {field_name}: string overflows binary64") from exc
            fval = float("-inf") if q_val < 0 else float("inf")
        return f64_to_u64(fval), q_val if math.isfinite(fval) else None
    raise ValueError(f"non-exact-input: {field_name}: unsupported type {type(el).__name__}")


def validate_ieee754_vector_1d(
    values: Any,
    *,
    name: str = "values",
    min_len: int = 1,
    allow_specials: bool = False,
    raw_u64: bool = False,
) -> list[tuple[int, Fraction | None]]:
    """Validate a strict 1D sequence while preserving exact IEEE-754 bit patterns (`-0.0`, `sNaN`, `qNaN`)."""
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"dimension-mismatch: {name}: expected 1D sequence, got {type(values).__name__}")
    if hasattr(values, "ndim"):
        if int(getattr(values, "ndim")) != 1:
            raise ValueError(f"dimension-mismatch: {name}: expected 1D array, got ndim={getattr(values, 'ndim')}")
        items = list(values)
    else:
        if not isinstance(values, Sequence):
            raise ValueError(f"dimension-mismatch: {name}: expected sequence, got {type(values).__name__}")
        items = list(values)
    if len(items) < min_len:
        raise ValueError(f"dimension-mismatch: {name}: length {len(items)} < minimum {min_len}")
    return [
        _parse_input_to_f64_word(
            el,
            field_name=f"{name}[{idx}]",
            allow_specials=allow_specials,
            raw_u64=raw_u64,
        )
        for idx, el in enumerate(items)
    ]


def _bf16_u16_is_nan(u16: int) -> bool:
    return ((u16 & 0x7F80) == 0x7F80) and ((u16 & 0x007F) != 0)


def _bf16_u16_to_exact_fraction(u16: int) -> Fraction | None:
    if (u16 & 0x7F80) == 0x7F80:
        return None
    f32 = float(bf16_u16_to_f64(np.uint16(u16)))
    return Fraction(*f32.as_integer_ratio())


def compare_bf16_conversion_semantics(
    values: Any,
    *,
    allow_specials: bool = False,
    raw_u64: bool = False,
) -> dict[str, Any]:
    """Compare single-step exact RNE vs double-rounded `f64 -> f32 -> bf16` with full IEEE-754 semantic separation.

    Explicitly separates:
      1. `mathematical_rational_equal`: exact equality in Q (`-0.0 == +0.0`; `None` if non-finite).
      2. `ieee754_numerical_equal`: IEEE-754 `==` on decoded `bf16` outputs (`-0.0 == +0.0`, `NaN != NaN`).
      3. `ieee754_word_equal`: bit-for-bit `uint16` equality (`-0.0` `0x8000` != `+0.0` `0x0000`; NaN payloads compared).
      4. `signed_zero_preserved`: every `+0.0` -> `0x0000` and every `-0.0` -> `0x8000` in both paths.
      5. `nan_semantic_equivalent` vs `nan_payload_preserved`: quiet NaN semantic equivalence vs bit-exact
         NaN sign+payload preservation (distinguishing `qNaN` canonicalization and `sNaN` quietening).
      6. `direct_rne_vs_double_rounding_equal`: word-equal on every non-NaN element and semantically
         equivalent on every NaN element.
    """
    parsed = validate_ieee754_vector_1d(
        values,
        name="values",
        min_len=1,
        allow_specials=allow_specials,
        raw_u64=raw_u64,
    )
    input_u64: list[int] = []
    exact_u16: list[int] = []
    dbl_u16: list[int] = []
    per_element: list[dict[str, Any]] = []

    all_rational_eq: bool | None = True
    all_ieee_num_eq = True
    all_word_eq = True
    all_signed_zero_ok = True
    all_nan_sem_eq = True
    all_nan_payload_ok = True
    direct_vs_dbl_diffs = 0
    word_diffs = 0

    counts = {
        "signed_zero_pos": 0,
        "signed_zero_neg": 0,
        "bf16_subnormal": 0,
        "bf16_normal_subnormal_boundary": 0,
        "bf16_normal": 0,
        "bf16_overflow_to_inf": 0,
        "inf_pos": 0,
        "inf_neg": 0,
        "qnan": 0,
        "snan": 0,
    }

    for bits, _q_in in parsed:
        info = classify_f64_word(bits)
        u_ex = bf16_u16_from_f64_u64_exact_rne(bits)
        u_db = bf16_u16_from_f64_u64_double_rounded(bits)
        input_u64.append(bits)
        exact_u16.append(u_ex)
        dbl_u16.append(u_db)

        reg = info["bf16_regime"]
        if reg == "zero_pos":
            counts["signed_zero_pos"] += 1
        elif reg == "zero_neg":
            counts["signed_zero_neg"] += 1
        elif reg in counts:
            counts[reg] += 1

        f_ex = float(bf16_u16_to_f64(np.uint16(u_ex)))
        f_db = float(bf16_u16_to_f64(np.uint16(u_db)))
        q_ex = _bf16_u16_to_exact_fraction(u_ex)
        q_db = _bf16_u16_to_exact_fraction(u_db)

        if q_ex is None or q_db is None:
            rat_eq: bool | None = None
            all_rational_eq = None
        else:
            rat_eq = (q_ex == q_db)
            if all_rational_eq is not None and not rat_eq:
                all_rational_eq = False

        ieee_num_eq = bool(f_ex == f_db)
        if not ieee_num_eq:
            all_ieee_num_eq = False

        w_eq = (u_ex == u_db)
        if not w_eq:
            all_word_eq = False
            word_diffs += 1

        sz_ok = True
        if info["is_zero"]:
            expected_z = 0x8000 if info["sign"] == 1 else 0x0000
            sz_ok = (u_ex == expected_z) and (u_db == expected_z)
            if not sz_ok:
                all_signed_zero_ok = False

        ex_is_nan = _bf16_u16_is_nan(u_ex)
        db_is_nan = _bf16_u16_is_nan(u_db)
        if info["is_nan"]:
            nan_sem = ex_is_nan and db_is_nan
            # Payload preservation requires: not quietened from sNaN, and both outputs preserve
            # the exact top-7 payload bits + sign bit of the input binary64 NaN.
            expected_payload_u16 = (info["sign"] << 15) | 0x7F80 | ((bits >> 45) & 0x7F)
            lower_bits_nonzero = (bits & ((1 << 45) - 1)) != 0
            nan_pay = (
                (not info["is_snan"])
                and (not lower_bits_nonzero)
                and (u_ex == expected_payload_u16)
                and (u_db == expected_payload_u16)
            )
            if not nan_sem:
                all_nan_sem_eq = False
            if not nan_pay:
                all_nan_payload_ok = False
            direct_eq = nan_sem
        else:
            nan_sem = (not ex_is_nan) and (not db_is_nan)
            nan_pay = True
            if not nan_sem:
                all_nan_sem_eq = False
            direct_eq = w_eq

        if not direct_eq:
            direct_vs_dbl_diffs += 1

        per_element.append({
            "input_u64_hex": info["u64_hex"],
            "category": info["category"],
            "bf16_regime": reg,
            "exact_u16": u_ex,
            "exact_u16_hex": f"0x{u_ex:04X}",
            "double_rounded_u16": u_db,
            "double_rounded_u16_hex": f"0x{u_db:04X}",
            "mathematical_rational_equal": rat_eq,
            "ieee754_numerical_equal": ieee_num_eq,
            "ieee754_word_equal": w_eq,
            "signed_zero_preserved": sz_ok,
            "nan_semantic_equivalent": nan_sem,
            "nan_payload_preserved": nan_pay,
            "direct_rne_vs_double_rounding_equal": direct_eq,
        })

    return {
        "count": len(parsed),
        "input_u64": input_u64,
        "input_u64_hex": [f"0x{b:016X}" for b in input_u64],
        "exact_u16": exact_u16,
        "exact_u16_hex": [f"0x{u:04X}" for u in exact_u16],
        "double_rounded_u16": dbl_u16,
        "double_rounded_u16_hex": [f"0x{u:04X}" for u in dbl_u16],
        "double_rounding_diffs": direct_vs_dbl_diffs,
        "word_diffs": word_diffs,
        "mathematical_rational_equal": all_rational_eq,
        "ieee754_numerical_equal": all_ieee_num_eq,
        "ieee754_word_equal": all_word_eq,
        "signed_zero_preserved": all_signed_zero_ok,
        "nan_semantic_equivalent": all_nan_sem_eq,
        "nan_payload_preserved": all_nan_payload_ok,
        "direct_rne_vs_double_rounding_equal": (direct_vs_dbl_diffs == 0),
        "regime_counts": counts,
        "per_element_semantics": per_element,
    }
