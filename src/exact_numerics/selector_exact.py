"""EXACT ARITHMETIC FOR A SELECTOR: the exact top-k of W v when v and W hold machine words, the a priori bands of a
machine's router logits, the per-token certificate, and correct rounding to bfloat16.

WHERE IT CAME FROM. Lifted (lane LIFT, A9, 2026-11-12) from lane MOE1's `moe1_router_exact.py`
(`tools/relic_bridge/a_line_consolidation/release/MOE1/moe1_router_exact.py`, as committed at `ba0935f112`, A7,
2026-11-10). From `gamma` to `table` that module's library code is here VERBATIM, with one change: `exact_router` takes
`nc` (the number of candidates computed exactly; default the module's NC, read at call time as the source read it) and
refuses, with a typed ValueError, k outside 0 < k < nc and nc above the number of experts (the source failed inside
numpy there, or at k = 0 returned an empty set). Its `main()`
(the run on Qwen3.6-35B-A3B: the snapshot and capture paths, the jump and angle reads, and the Gated DeltaNet ball
certificate written inline) is NOT lifted: it stays in `release/` as the record of that run, beside the scripts that
imported the module (`moe1_whole_exact.py`, `moe1_whole_mine.py`, `moe1_bf16_premise.py`, lane EXPERT2's step 3, lane
MASK1's `import_moe1`); new code imports this owner. Imports: numpy and the standard library (math, fractions).

WHAT THE LIFTED PATH COMPUTES. A logit is sum_i v_i w_i over machine words. `Exact` splits v (Veltkamp) so that every
product is exact in float64 (asserted by bit counts) and sums them with `math.fsum`: `Exact.one` is THE EXACT SUM
ROUNDED ONCE TO FLOAT64 (fsum is correctly rounded). Everywhere else a float64 enclosure gamma_{d+1}(2^-53) |V||W| is
carried. Since rounding is monotone, the order of two such values is the exact order WHEREVER THE TWO FLOAT64 VALUES
DIFFER. It is not exact at two places, both planted in the gate (`--selector-exact-check`):
  (1) A TIE AT THE k-th PLACE. `exact_router`'s `tie_k` compares float64 values: two exact logits closer than float64
      resolves (planted: 1 + 2^-80 against 1) are reported tied, and the stable order then keeps the lower candidate
      rank, which can be the smaller exact logit.
  (2) A bfloat16 MIDPOINT. `round_bf16(ex)` rounds the float64 value again: a DOUBLE ROUNDING. Where the float64 value
      is exactly a bfloat16 midpoint and the exact sum is not (planted: 1 + 2^-8 + 2^-80), round-half-even goes the wrong
      way (1.0 where the exact sum rounds to 1.0078125). `machine_vs_exact`'s bit test and its `exact_rounding_tie_k`
      take that path.
  (3) OFF bfloat16's NORMAL GRID. `round_bf16` is the 8-bit grid at every magnitude. bfloat16's step is the fixed 2^-133
      below 2^-126, and a magnitude that rounds to 2^128 is infinite: there `round_bf16` is wrong for any input (planted:
      129 * 2^-137 stays, where bfloat16 has 2^-130), and `machine_vs_exact`'s bit test with it.
  (4) ITS PREMISE. "A product is exact" is asserted by bit counts, which do not see a product that UNDERFLOWS; nor is
      the enclosure's bound stated for one. `lifted_premise` checks the sufficient condition (every nonzero word of V and
      W between 2^-480 and 2^480 in magnitude, so that no product's last bit falls below 2^-1074 and no sum overflows).
On the release's data places (1) and (2) do not occur: A9's lane REDECIDE re-decided every router tie and bf16 bit-test
verdict of both texts' captures with the integer path below and moved none (`release/REDECIDE/TABLE.md`, master
`28e8b1aed5`); router logits are of order one, far from (3) and (4). The lifted functions stay as they ran, so the
release's numbers reproduce through this owner.

WHAT IS ADDED (lane LIFT, A9), exact in Python integers: `exact_dot` (the exact value of a dot product of float64 words,
as a Fraction: every word an integer mantissa times a power of two, the products and the sum in integers), `exact_value`
(one logit of an `Exact`), `round_bf16_exact` (correct round-half-even of an exact rational to bfloat16, subnormals and
overflow included), `at_bf16_midpoint` (the float64 values where rounding again could differ from rounding the exact
value), `boundary_exact` (the exact top-k set, the exact tie at the k-th place and the exact rounding tie there, from an
`exact_router` result), and `bf16_bit_test` (`machine_vs_exact`'s bit test with every double rounding replaced by the
exact one). The decisions these make need only Python's integers and `fractions`; the enclosures and bands stay float64,
as the source carried them.

WHAT THE INTEGER PATH RESTS ON, AND WHERE IT WAS WRONG AS LANDED (lane MASTER2, A10, 2026-11-12, the senior's read; each
planted in the gate). It rests on the lifted float64 order: `Exact.one` is the exact sum rounded once, rounding is
monotone, so two candidates whose float64 values DIFFER are in their exact order, and only a run of EQUAL float64 values
needs integers. As landed, `boundary_exact` put integers only where such a run STRADDLES the k-th place. A run that only
TOUCHES it (two equal float64 values at the (k-1)-th and k-th places, or at the (k+1)-th and (k+2)-th) kept the float64
order, so `q_k` / `q_k1` could be the run's other member, and `bf16_tie_k` was wrong when the run's float64 value is a
bfloat16 midpoint that the two exact values straddle (planted: 1 + 2^-8 - 2^-80 before 1 + 2^-8 + 2^-80, against a
neighbour of exactly 1). The set and `tie_k` were never affected. Now every run of equal float64 values that meets the
k-th or the (k+1)-th place is ordered in integers ("beside" marks the tokens where that was needed without a straddle).
As landed, `bf16_bit_test` rounded with `round_bf16` everywhere but at a normal-grid midpoint: off the normal grid (3) it
called an honest machine wrong (planted: 30 false mismatches on one token of subnormal logits). Now a value off the
normal grid, and a non-candidate whose enclosure (widened one float64 step each way, the subtraction's own rounding)
reaches one or crosses zero, is rounded from its exact value. Both functions now refuse (ValueError) an `Exact` outside
`lifted_premise`, and `boundary_exact` refuses a k other than the `exact_router` call's (the candidates were certified
for that k only). REDECIDE's and EXPERT2X's tables stand: both record no candidate at a bfloat16 midpoint, the one
condition under which the touching run changes a verdict.

NOT BUILT HERE (named): the Gated DeltaNet ball certificate over every context (the source's `main()`; it needs the
routed backend's block parameters and is a certificate of a different kind, over contexts, not over rounding); the
enclosure computed with directed rounding or in integers (the float64 enclosure's own rounding is covered by the one
extra term of gamma_{d+1}, argued in the source, not gated); a band for the bfloat16 router that holds where the premise
"the exact product rounded once" fails (the bit test's 23 of 733,184). Gate: `--selector-exact-check`
(`atlas_tools/_check_selector_exact.py`).
"""
import math
from fractions import Fraction

import numpy as np

K = 8
NC = 24                                  # candidates per token computed exactly
U32, U64 = 2.0 ** -24, 2.0 ** -53


def gamma(n, u):
    return n * u / (1 - n * u)


def sig_bits(a):
    a = np.asarray(a, np.float64).ravel()
    a = a[a != 0]
    if not len(a):
        return 0
    m, _ = np.frexp(np.abs(a))
    M = (m * 2.0 ** 53).astype(np.int64)
    low = M & (-M)
    return int((53 - np.log2(low.astype(np.float64)).astype(np.int64)).max())


def split_parts(V, s):
    """V = sum of parts, each element of each part with at most s significant bits (Veltkamp splitting)."""
    parts, rem = [], np.array(V, np.float64)
    for _ in range(8):
        if not rem.any():
            break
        if sig_bits(rem) <= s:
            parts.append(rem); rem = np.zeros_like(rem); break
        c = 2.0 ** (53 - s) + 1.0
        t = c * rem
        hi = t - (t - rem)
        parts.append(hi); rem = rem - hi
    if rem.any():  # a raise, never an `assert`: the house runs gates under `python -O`, which strips asserts (A10)
        raise AssertionError("the parts do not sum to the value")
    return parts


class Exact:
    """Exact dot products of the rows of V with the rows of W (W's entries machine words with few bits)."""

    def __init__(self, V, W):
        self.W = np.asarray(W, np.float64)
        bw = sig_bits(self.W)
        s = 53 - bw
        self.parts = split_parts(V, s)
        if max(sig_bits(p) for p in self.parts) + bw > 53:
            raise AssertionError("a product would not be exact")
        self.n_parts = len(self.parts)
        self.V = np.asarray(V, np.float64)
        d = self.V.shape[1]
        self.L64 = self.V @ self.W.T
        self.eps64 = gamma(d + 1, U64) * (np.abs(self.V) @ np.abs(self.W).T)          # |L64 - exact| <= eps64, any order

    def one(self, t, e):
        return math.fsum(np.concatenate([p[t] * self.W[e] for p in self.parts]).tolist())


def ulp_bf16(y):
    _, E = np.frexp(np.abs(y))
    return np.ldexp(1.0, E - 8)


def round_bf16(x):
    m, E = np.frexp(x)
    return np.ldexp(np.rint(m * 256.0), E - 8)


def exact_router(V, W, k=K, nc=None):
    """Exact logits at each token's top NC candidates (and an enclosure elsewhere), the exact top-k set, the exact gap.
    (Owner's addition: `nc`, default the module's NC; a call with fewer experts than candidates, or k >= nc, is refused
    with a ValueError where the source would have failed inside numpy.)"""
    nc = NC if nc is None else int(nc)
    if not (0 < k < nc <= np.asarray(W).shape[0]):
        raise ValueError(f"exact_router needs 0 < k < nc <= experts; got k={k}, nc={nc}, experts={np.asarray(W).shape[0]}")
    X = Exact(V, W)
    n, E = X.L64.shape
    cand = np.argsort(-X.L64, axis=1, kind="stable")[:, :nc]
    ex = np.zeros((n, nc))
    for t in range(n):
        for j, e in enumerate(cand[t]):
            ex[t, j] = X.one(t, int(e))
    o = np.argsort(-ex, axis=1, kind="stable")
    cand = np.take_along_axis(cand, o, 1); ex = np.take_along_axis(ex, o, 1)
    # the top k+1 overall lie among the candidates: every non-candidate's upper bound is below the exact (k+1)-th
    mask = np.ones((n, E), bool); np.put_along_axis(mask, cand, False, 1)
    ub_out = np.where(mask, X.L64 + X.eps64, -np.inf).max(1)
    if not (ub_out < ex[:, k]).all():
        raise AssertionError("too few exact candidates")
    exact_tie_k = ex[:, k - 1] == ex[:, k]
    return {"X": X, "cand": cand, "ex": ex, "set": cand[:, :k], "gap": ex[:, k - 1] - ex[:, k], "tie_k": exact_tie_k,
            "ub_noncand": ub_out, "mask_noncand": mask}


def machine_vs_exact(R, prec, m_logits, m_idx, m_keys, k=K):
    X = R["X"]
    n, E = X.L64.shape
    d = X.V.shape[1]
    A = np.abs(X.V) @ np.abs(X.W).T
    if prec == "bfloat16":
        band = ulp_bf16(m_logits) / 2 + gamma(d, U32) * A
    elif prec == "float32":
        band = gamma(d, U32) * A
    else:
        band = gamma(d, U64) * A
    # exact value of every logit where known, else the float64 value with its enclosure
    full = X.L64.copy(); full_eps = X.eps64.copy()
    np.put_along_axis(full, R["cand"], R["ex"], 1); np.put_along_axis(full_eps, R["cand"], 0.0, 1)
    S = R["set"]
    inT = np.zeros((n, E), bool); np.put_along_axis(inT, S, True, 1)
    lo_in = np.where(inT, full - full_eps - band, np.inf).min(1)
    hi_out = np.where(~inT, full + full_eps + band, -np.inf).max(1)
    cert = lo_in > hi_out
    flip = np.array([set(m_idx[t].tolist()) != set(S[t].tolist()) for t in range(n)])
    err = np.abs(m_logits - full)
    bound_holds = bool((err <= band + full_eps).all())
    b89 = np.take_along_axis(band, R["cand"][:, k - 1:k + 1], 1).sum(1)
    ratio = R["gap"] / b89
    out = {"flip": flip, "cert": cert, "ratio": ratio, "bound_holds": bound_holds,
           "err_max": float(err.max()), "err_median_rowmax": float(np.median(err.max(1))),
           "band_median_rowmax": float(np.median(band.max(1))),
           "overpay_median": float(np.median(band.max(1) / np.maximum(err.max(1), 1e-300)))}
    # the machine's own boundary tie, and the keys' order against the logits' among the machine's top 9
    ms = -np.sort(-m_logits, 1)
    out["machine_tie_k"] = ms[:, k - 1] == ms[:, k]
    key_order_ok = np.zeros(n, bool)
    for t in range(n):
        top = np.argsort(-m_logits[t], kind="stable")[:k + 1]
        lt, kt = m_logits[t][top], m_keys[t][top]
        key_order_ok[t] = bool((np.sign(lt[:, None] - lt[None, :]) == np.sign(kt[:, None] - kt[None, :])).all())
    out["keys_order_ok"] = key_order_ok
    if prec == "bfloat16":
        # bit-for-bit: the machine's logit == the exact product rounded once to bfloat16; resolve the rounding exactly
        # wherever the float64 enclosure touches a bfloat16 midpoint
        r64 = round_bf16(X.L64)
        lo_r, hi_r = round_bf16(X.L64 - X.eps64), round_bf16(X.L64 + X.eps64)
        rounded = r64.copy()
        undecided = (lo_r != hi_r)
        np.put_along_axis(undecided, R["cand"], False, 1)
        rounded_c = round_bf16(R["ex"])
        np.put_along_axis(rounded, R["cand"], rounded_c, 1)
        uu = np.argwhere(undecided)
        for t, e in uu:
            rounded[t, e] = round_bf16(np.array([X.one(int(t), int(e))]))[0]
        out["bitexact_mismatch"] = int((rounded != m_logits).sum())
        out["bitexact_resolved_by_fsum"] = int(len(uu))
        out["exact_rounding_tie_k"] = round_bf16(R["ex"][:, k - 1]) == round_bf16(R["ex"][:, k])
    return out


def table(ratio, flip, cert, ties):
    edges = [0, 0.5, 1, 2, 4, 8, np.inf]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (ratio >= a) & (ratio < b)
        rows.append({"gap_over_band_from": a, "to": None if not np.isfinite(b) else b, "tokens": int(s.sum()),
                     "flips": int((flip & s).sum()), "exact_ties": int((ties & s).sum()), "certified": int((cert & s).sum())})
    return rows


# ---- ADDED (A9, lane LIFT; A10, lane MASTER2): the exact decisions, in Python integers ---------------------------------

BF16_MIN_SPACING_EXP = -133               # the bfloat16 subnormal step 2^-133 (8 significant bits, float32's exponents)
BF16_OVERFLOW_EXP = 128                   # a rounded magnitude of 2^128 or more is infinite
BF16_MIN_NORMAL = 2.0 ** -126             # below it bfloat16's step is the fixed 2^-133, not `round_bf16`'s 8-bit grid
BF16_TOP_BINADE = 2.0 ** 127              # from here a rounding can reach 2^128, which is infinite
LIFT_MAG_LO, LIFT_MAG_HI = 2.0 ** -480, 2.0 ** 480   # `lifted_premise`: the magnitudes of the nonzero words of V and W


def lifted_premise(X):
    """Refuse (ValueError) an `Exact` on which the lifted path's two claims are not proved: that `Exact.one` is the exact
    sum rounded ONCE, and that `eps64` encloses the float64 logit's error. Both need every product exact and no overflow.
    SUFFICIENT, and what is checked: every word finite, every nonzero word of V and W of magnitude in [2^-480, 2^480].
    Then a word's last bit is at 2^-532 or above, so is each Veltkamp part's, a product's is at 2^-1064 or above (float64
    holds bits down to 2^-1074) and its magnitude at most 2^960, and no partial sum of fewer than 2^63 products overflows.
    Router inputs and bfloat16 or float32 weights are inside it by hundreds of binades; it is a refusal, not a tolerance."""
    for name, A in (("V", X.V), ("W", X.W)):
        if not np.isfinite(A).all():
            raise ValueError(f"selector_exact: {name} holds a non-finite word; it has no exact value")
        a = np.abs(A[A != 0])
        if a.size and (float(a.min()) < LIFT_MAG_LO or float(a.max()) > LIFT_MAG_HI):
            raise ValueError(
                f"selector_exact: {name} holds a nonzero word of magnitude {float(a.min())!r} .. {float(a.max())!r}, outside "
                f"[2^-480, 2^480]: a product could underflow or a sum overflow, so the lifted float64 order is not proved "
                f"exact there. Use `exact_dot` on the rows (it is exact for every finite float64 word).")


def off_bf16_normal_grid(x):
    """Where a float64 value is off the 8-bit grid `round_bf16` assumes: nonzero below 2^-126 (bfloat16's subnormals step
    by the fixed 2^-133), or at 2^127 and above (a rounding there can reach 2^128, which bfloat16 holds as infinity).
    At such a value `round_bf16` is not the bfloat16 rounding; `round_bf16_exact` is."""
    a = np.abs(np.asarray(x, np.float64))
    return ((a != 0) & (a < BF16_MIN_NORMAL)) | (a >= BF16_TOP_BINADE)


def _int_terms(a):
    """A float64 vector as Python integers: a[i] == M[i] * 2**e[i] exactly (frexp's mantissa times 2^53 is an integer)."""
    a = np.asarray(a, np.float64).ravel()
    if not np.isfinite(a).all():
        raise ValueError("a non-finite word has no exact value")
    m, e = np.frexp(a)
    M = (m * 2.0 ** 53).astype(np.int64)
    return [int(x) for x in M.tolist()], [int(x) - 53 for x in e.tolist()]


def exact_dot(v, w):
    """The exact value of sum_i v[i] * w[i] for float64 words, as a Fraction. Every word is an integer mantissa times a
    power of two; the products and their sum are formed in Python integers, so nothing is rounded."""
    Mv, ev = _int_terms(v)
    Mw, ew = _int_terms(w)
    if len(Mv) != len(Mw):
        raise ValueError(f"exact_dot needs vectors of one length; got {len(Mv)} and {len(Mw)}")
    terms = [(a * b, x + y) for a, x, b, y in zip(Mv, ev, Mw, ew) if a and b]
    if not terms:
        return Fraction(0)
    lo = min(e for _, e in terms)
    total = sum(p << (e - lo) for p, e in terms)
    return Fraction(total) * Fraction(2) ** lo


def exact_value(X, t, e):
    """The exact logit of row t of an `Exact`'s V against row e of its W, as a Fraction."""
    return exact_dot(X.V[int(t)], X.W[int(e)])


def round_bf16_exact(q):
    """Round an exact rational to the nearest bfloat16 value, ties to even (the IEEE default), once. Subnormals keep the
    fixed step 2^-133; a magnitude that rounds to 2^128 or more is infinite. Returns a float64 (exactly the bf16 value)."""
    q = Fraction(q)
    if q == 0:
        return 0.0
    neg = q < 0
    n_, d_ = abs(q.numerator), q.denominator
    E0 = n_.bit_length() - d_.bit_length()                 # 2^(E0-1) < |q| < 2^(E0+1)
    ge = (n_ >= (d_ << E0)) if E0 >= 0 else ((n_ << -E0) >= d_)
    E = E0 + 1 if ge else E0                               # 2^(E-1) <= |q| < 2^E
    sp = max(E - 8, BF16_MIN_SPACING_EXP)                  # the spacing of the 8-bit grid there
    num, den = (n_ << -sp, d_) if sp <= 0 else (n_, d_ << sp)
    kq, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and kq % 2 == 1):
        kq += 1
    if kq.bit_length() + sp > BF16_OVERFLOW_EXP:           # kq * 2^sp >= 2^128
        val = math.inf
    else:
        val = math.ldexp(kq, sp)
    return -val if neg else val


def at_bf16_midpoint(x):
    """Where a float64 value lies exactly halfway between two neighbouring bfloat16 values (on the normal grid that
    `round_bf16` uses): the only values at which rounding it again can differ from rounding the exact value it came from
    (rounding is monotone and the midpoints are float64 words)."""
    m, _ = np.frexp(np.asarray(x, np.float64))
    s = np.abs(m) * 256.0
    return (s - np.floor(s)) == 0.5


def boundary_exact(R, k=K):
    """The exact decision at the k-th place from an `exact_router` result R (k the SAME k that call was given: its
    candidates are certified to hold the top k+1 for that k only; another k is refused). R's float64 order is the exact
    order wherever two values differ (`lifted_premise`, checked here); every run of EQUAL float64 values that meets the
    k-th or the (k+1)-th place is ordered by its exact values (integers), an exact tie keeping R's candidate order. So the
    k-th and (k+1)-th exact logits are the true ones at every token, whether the run straddles the boundary or only
    touches it from one side.
    Returns {"set" [n, k], "tie_k" (an exact tie), "bf16_tie_k" (both round to one bfloat16 word, rounded exactly),
    "q_k", "q_k1" (the k-th and (k+1)-th exact logits, Fractions), "resolved" (the tokens where a run STRADDLES the
    boundary: the set and the tie decided in integers), "beside" (the tokens where a run only touches the boundary: the
    k-th or the (k+1)-th exact logit chosen in integers, the set not in question), "changed" (the tokens where R's set
    was not the exact one)}."""
    X, cand, ex = R["X"], R["cand"], R["ex"]
    n, nc = ex.shape
    if np.asarray(R["set"]).shape[1] != k:
        raise ValueError(f"boundary_exact was given k={k} for an exact_router result computed with k="
                         f"{np.asarray(R['set']).shape[1]}: its candidates are certified for that k only")
    lifted_premise(X)
    order = np.tile(np.arange(nc), (n, 1))
    resolved = np.zeros(n, bool)
    beside = np.zeros(n, bool)
    q_k, q_k1 = [], []
    for t in range(n):
        qs = {}

        def q_at(j):
            if j not in qs:
                qs[j] = exact_value(X, t, cand[t, j])
            return qs[j]
        straddle = bool(ex[t, k - 1] == ex[t, k])
        for p in ((k - 1,) if straddle else (k - 1, k)):
            g = np.nonzero(ex[t] == ex[t, p])[0]               # one run: ex is sorted descending
            if len(g) > 1:
                order[t, g[0]:g[-1] + 1] = sorted((int(j) for j in g), key=lambda j: -q_at(j))
                if straddle:
                    resolved[t] = True
                else:
                    beside[t] = True
        q_k.append(q_at(int(order[t, k - 1])))
        q_k1.append(q_at(int(order[t, k])))
    S = np.take_along_axis(cand, order[:, :k], 1)
    changed = np.array([set(S[t].tolist()) != set(R["set"][t].tolist()) for t in range(n)], bool)
    tie = np.array([a == b for a, b in zip(q_k, q_k1)], bool)
    tie16 = np.array([round_bf16_exact(a) == round_bf16_exact(b) for a, b in zip(q_k, q_k1)], bool)
    return {"set": S, "tie_k": tie, "bf16_tie_k": tie16, "q_k": q_k, "q_k1": q_k1, "resolved": resolved,
            "beside": beside, "changed": changed}


def bf16_bit_test(R, m_logits):
    """`machine_vs_exact`'s bit test (is the machine's bfloat16 logit the exact product rounded ONCE?) with each double
    rounding replaced by the exact one. `round_bf16` of a float64 value equals the bfloat16 rounding of the exact value
    it came from EXCEPT at a normal-grid midpoint and off the normal grid (`off_bf16_normal_grid`); so a candidate whose
    float64 value is either is rounded from its exact value, and so is a non-candidate whose enclosure, widened by one
    float64 step each way (the rounding of `L64 -+ eps64` itself), rounds to two words, reaches off the normal grid or
    crosses zero. `lifted_premise` is checked. Returns {"mismatch", "rounded" [n, E], "resolved_exactly", "exact_mask"
    [n, E] (the positions rounded from the exact value)}."""
    X = R["X"]
    lifted_premise(X)
    lo = np.nextafter(X.L64 - X.eps64, -np.inf)
    hi = np.nextafter(X.L64 + X.eps64, np.inf)
    rounded = round_bf16(X.L64)
    undecided = ((round_bf16(lo) != round_bf16(hi)) | off_bf16_normal_grid(lo) | off_bf16_normal_grid(hi)
                 | (np.sign(lo) != np.sign(hi)))
    np.put_along_axis(undecided, R["cand"], False, 1)
    exact_mask = undecided.copy()
    rc = round_bf16(R["ex"])
    mids = np.argwhere(at_bf16_midpoint(R["ex"]) | off_bf16_normal_grid(R["ex"]))
    for t, j in mids:
        rc[t, j] = round_bf16_exact(exact_value(X, t, R["cand"][t, j]))
        exact_mask[t, R["cand"][t, j]] = True
    np.put_along_axis(rounded, R["cand"], rc, 1)
    uu = np.argwhere(undecided)
    for t, e in uu:
        rounded[t, e] = round_bf16_exact(exact_value(X, t, e))
    return {"mismatch": int((rounded != np.asarray(m_logits)).sum()), "rounded": rounded,
            "resolved_exactly": int(len(mids) + len(uu)), "exact_mask": exact_mask}
