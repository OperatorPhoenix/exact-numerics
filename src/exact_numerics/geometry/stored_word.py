"""geometry/stored_word.py -- THE STORED WORD OF A DESIGNED CHANGE (A19, lane ROW12, 2026-11-19; row 2 of
relic/docs/working/edit-calculus-a17/DERIVATION_PLAN_V4.md section 2, E2, V2's A2.1 to A2.6).

WHAT IT COMPUTES. A checkpoint stores a parameter as a word of a binary format F (SmolLM2-135M: bfloat16, passed as the
explicit dict BFLOAT16 = {exponent_bits: 8, fraction_bits: 7}; `exact_rounding_preimage.format_spec` admits a name only
from its FORMATS, binary32 and binary64, and refuses "bfloat16"). A designed real change d on an old word W lands as the
stored word S = RNE_F(W + d), and every decision is decided on the STORED change DS = S - W, an exact dyadic, never on d.
  store_one          S for one correctly rounded store of an exact precursor, BY CELL MEMBERSHIP: the word whose owned
                     rounding cell (`exact_rounding_preimage.cell`, `contains`) holds the precursor, found from the
                     owner's monotone rank search (`least_native`, `finite_rank`); for bfloat16 the owned one correct
                     rounding `selector_exact.round_bf16_exact` gives it too, and the two must agree (a raise if not).
  stored_change(s)   (old word, precursor) -> (new word, DS, rounded away); rounded away exactly when the precursor lies in
                     the OLD word's cell (A2.1).
  two_store          a save path that rounds twice, inner then outer: S = RNE_outer(RNE_inner(x)). torch's float64 to
                     bfloat16 cast goes through binary32 (A18's seat run; REPLAN18's check D: the precursor
                     1094713345/2^30 stores 65/64 through torch, one correct rounding gives 131/128), so a forecast for
                     a file written that way is decided on two_store's word, not store_one's (A2.5).
  two_store_preimage the exact precursor interval of the two-store path: the union of the inner cells of the inner words
                     inside the outer cell, one interval by monotonicity (Lean `monotone_round_interval`), its ends the
                     inner cells of the two extreme inner words.
  half_width         h = max(S - lower, upper - S) over S's cell: |<r, DS - d>| <= sum |r_i| h_i (A2.3's reserve).
  neighbor           the next representable word up or down by the owner's exact rank (A2.4's repair step).
  compare_words      a file's words read back and compared word for word with the computed ones (A2.6).
REAL FEASIBILITY IS NOT NATIVE MEMBERSHIP (`full-model-topology-recovery/NATIVE_ROUNDING_PREIMAGE_FINDINGS.md`,
2026-10-28: "A real interval strictly between adjacent binary32 values is feasible over the reals and empty over that
native carrier"): a designed real change can meet a contract while no stored word does, so the contract is re-decided on
DS (A2.2) and a failing row is repaired along the ranks (A2.4) or its reserve raised.

OWNERS CALLED, UNCHANGED: `geometry/exact_rounding_preimage` (format_spec, decoded, cell, contains, finite_rank,
least_native; its premise "one correctly rounded store of the supplied exact real precursor") and
`selector_exact.round_bf16_exact`. This module is NEW rather than an edit of exact_rounding_preimage.py because that
file's bytes are pinned (sha256) by `construct/variable_inlet_paid_v1/MANIFEST.json` and checked at construction by
`construct/source_variable_inlet.Paid`. No rounding is written here. Refusals are raises. Gate: --decision-contract-check
(cells W1 and W2).
"""
from fractions import Fraction as Q

import numpy as np

from . import exact_rounding_preimage as R

LAW = "stored-word-forecast/v1"
BFLOAT16 = {"exponent_bits": 8, "fraction_bits": 7}
BINARY32 = "binary32"
BINARY64 = "binary64"


class StoredWordRefusal(ValueError):
    """A precursor outside the finite domain, a value that is not a word of the format, a malformed request."""


def _spec(format):
    return R.format_spec(format)          # the owner refuses an unadmitted name ("bfloat16") and a bad extent


def _is_bf16(fmt):
    return fmt == BFLOAT16


def _m(fmt):
    e, f = fmt["exponent_bits"], fmt["fraction_bits"]
    return ((2 ** e - 1) << f) - 1


def rank_of(format, bits):
    """The owner's finite rank of a finite word (the inverse of `finite_rank`; the two zeros share one rank)."""
    fmt = _spec(format)
    d = R.decoded(fmt, bits)
    m = _m(fmt)
    mag = d["magnitude_bits"]
    r = m - mag if d["sign"] else m + mag
    if R.finite_rank(fmt, r)["value"] != str(d["value"]):
        raise StoredWordRefusal("rank inversion disagrees with the owner's finite_rank")
    return r


def bits_of(format, value):
    """The canonical bits of an exactly representable value (zero: +0), from the owner's monotone rank search."""
    fmt = _spec(format)
    v = Q(value)
    c = R.least_native(fmt, v)["candidate"]
    if c is None or Q(c["value"]) != v:
        raise StoredWordRefusal(f"{v} is not a finite word of the format {fmt}")
    return c["bits"]


def store_one(format, precursor):
    """The stored word of ONE correctly rounded store of an exact precursor (ties to even), by cell membership.
    Returns {"bits", "value" (Fraction)}. Refuses a precursor outside the format's finite domain."""
    fmt = _spec(format)
    x = R.A.number(precursor)
    dom = R.finite_domain(fmt)
    if not (Q(dom["lower"]) < x < Q(dom["upper"])):
        raise StoredWordRefusal("the precursor rounds outside the finite domain (overflow)")
    m = _m(fmt)
    c = R.least_native(fmt, x)["candidate"]
    hi_rank = (2 * m) if c is None else c["rank"]
    found = []
    for r in {hi_rank, max(hi_rank - 1, 0)}:
        row = R.finite_rank(fmt, r)
        if R.contains(R.cell(fmt, row["bits"]), x):
            found.append(row)
    if len(found) != 1:
        raise StoredWordRefusal(f"no unique owned cell holds the precursor {x} ({len(found)} found)")
    bits, value = found[0]["bits"], Q(found[0]["value"])
    if _is_bf16(fmt):
        from ..selector_exact import round_bf16_exact
        if Q(round_bf16_exact(x)) != value:
            raise ArithmeticError("the owned bfloat16 rounding and the owned cell disagree")
    return {"bits": bits, "value": value}


def stored_change(format, old_value, design):
    """(old word W, designed change d) -> {"old_bits", "new_bits", "S", "DS" = S - W, "rounded_away"}: rounded away
    exactly when W + d lies in W's own cell (A2.1), checked against S == W."""
    fmt = _spec(format)
    W = Q(old_value)
    wb = bits_of(fmt, W)
    x = W + Q(design)
    s = store_one(fmt, x)
    away = R.contains(R.cell(fmt, wb), x)
    if away != (s["value"] == W):
        raise ArithmeticError("rounded-away by the old cell and by the new word disagree")
    return {"old_bits": wb, "new_bits": s["bits"], "S": s["value"], "DS": s["value"] - W, "rounded_away": away}


def stored_changes(format, old_values, designs):
    """Elementwise `stored_change` over equal-length sequences (a float array's entries are its exact values).
    Returns {"law", "format", "S" [Fractions], "DS" [Fractions], "new_bits", "rounded_away" (count), "changed" (count)}."""
    fmt = _spec(format)
    old = [Q(float(v)) if isinstance(v, (float, np.floating)) else Q(v) for v in np.asarray(old_values, object).ravel()]
    des = [Q(v) for v in np.asarray(designs, object).ravel()]
    if len(old) != len(des):
        raise StoredWordRefusal("one design entry per old word")
    out = [stored_change(fmt, w, d) for w, d in zip(old, des)]
    return {"law": LAW, "format": fmt, "S": [o["S"] for o in out], "DS": [o["DS"] for o in out],
            "new_bits": [o["new_bits"] for o in out], "rounded_away": sum(o["rounded_away"] for o in out),
            "changed": sum(o["DS"] != 0 for o in out), "premise": "one correctly rounded store per entry "
            "(exact_rounding_preimage's arithmetic premise); a save path that rounds twice is two_store's"}


def two_store(outer, inner, precursor):
    """S = RNE_outer(RNE_inner(x)) by cell membership twice; with the one-store word for comparison."""
    fo, fi = _spec(outer), _spec(inner)
    x = R.A.number(precursor)
    w = store_one(fi, x)
    s = store_one(fo, w["value"])
    one = store_one(fo, x)
    return {"inner": w, "outer": s, "one_store": one, "double_rounds": s["value"] != one["value"]}


def _greatest_at_most(fmt, upper, closed):
    c = R.least_native(fmt, upper)["candidate"]
    if c is not None and Q(c["value"]) == upper and closed:
        return c
    r = (2 * _m(fmt) + 1) if c is None else c["rank"]
    return R.finite_rank(fmt, r - 1)


def two_store_preimage(outer, inner, outer_bits):
    """The exact precursor interval of the two-store path landing on `outer_bits` (see the header)."""
    fo, fi = _spec(outer), _spec(inner)
    co = R.cell(fo, outer_bits)
    lo = R.least_native(fi, Q(co["lower"]), strict=not co["lower_closed"])["candidate"]
    hi = _greatest_at_most(fi, Q(co["upper"]), co["upper_closed"])
    if lo is None or Q(lo["value"]) > Q(hi["value"]):
        raise StoredWordRefusal("no inner word lands in the outer cell")
    cl, ch = R.cell(fi, lo["bits"]), R.cell(fi, hi["bits"])
    return {"law": LAW + "/two-store-preimage", "outer": fo, "inner": fi, "outer_bits": outer_bits,
            "lower": cl["lower"], "lower_closed": cl["lower_closed"], "upper": ch["upper"],
            "upper_closed": ch["upper_closed"], "extreme_inner_words": [lo["bits"], hi["bits"]]}


def half_width(format, bits):
    """h = max(S - lower, upper - S) over the owned cell of S (A2.3)."""
    c = R.cell(_spec(format), bits)
    S = Q(c["value"])
    return max(S - Q(c["lower"]), Q(c["upper"]) - S)


def neighbor(format, bits, step):
    """The word `step` ranks away (A2.4): {"bits", "value"}; refuses outside the finite ranks."""
    fmt = _spec(format)
    r = rank_of(fmt, bits) + int(step)
    if not 0 <= r <= 2 * _m(fmt):
        raise StoredWordRefusal("outside the finite ranks")
    row = R.finite_rank(fmt, r)
    return {"bits": row["bits"], "value": Q(row["value"])}


def compare_words(expected_values, values, *, bf16_u16: bool = False):
    """Compare read-back scalar/uint16-bf16/ndarray values against expected exact word values,
    word for word (zero-torch pure-NumPy bit-math). Returns {"words", "mismatches", "first_mismatch"}."""
    from ..bf16_bits import as_float64_values
    got = as_float64_values(values, bf16_u16=bf16_u16)
    exp = [Q(v) for v in np.asarray(expected_values, object).ravel()]
    if len(got) != len(exp):
        raise StoredWordRefusal("the read-back array has another number of words")
    bad = [i for i, (g, e) in enumerate(zip(got, exp)) if Q(g) != e]
    return {"words": len(exp), "mismatches": len(bad), "first_mismatch": bad[0] if bad else None}
