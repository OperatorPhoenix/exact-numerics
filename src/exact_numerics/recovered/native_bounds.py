"""recovered/native_bounds.py -- THE NATIVE CONTACT BOUND: IEEE binary64, per operation, propagated (2026-10-31).

F7 (`mechanics/developments/RECOVERED_COMPUTATION_F7_SECOND_ORGANIZATION.md` §3.6, §7.2-7.3) left its native box
CONDITIONAL on a declared per-operation budget and refused a full-domain native certificate for want of a proved
bound on how native contacts propagate. This module is that bound; `composer.py` propagates it.

THE NATIVE CLASS N(premises) -- what a native certificate is about. Every float64 execution of the reference recon's
operation graph (`backends.gpt2.recon_forward`: FM.1-14 in its order, `ln_forward`, `attn_pattern`, `gelu_new` /
`gelu_erf` as written) such that

  (A1) every elementwise +, -, *, /, sqrt is ONE IEEE 754 binary64 operation, round-to-nearest-even, with gradual
       underflow and no overflow -- checked on this host by `platform_check`, the no-overflow part by the composer
       (every enclosure below 2^300, so no intermediate reaches 2^1000);
  (A2) every reduction (a sum, a dot product, a matrix product and its bias add) is evaluated in SOME order: any
       binary summation tree over its terms, each product rounded once or fused into the next addition (FMA). The
       recon's numpy sums and BLAS matmuls are such trees; nothing here depends on which;
  (A3) exp, tanh, erf and pow(x, 3) return within their stated budgets of the REAL function at their native
       argument: |f_nat(x) - f(x)| <= k ulp*(f(x)), ulp*(y) = 2^-51 |y| + 2^-1074 (at least one ulp in every
       convention, the rounded result's included). A PREMISE, typed by `UlpPremise`, reported in every native
       verdict and never checked by it (`native_premises` reads it at samples and at executed arguments, as
       evidence and as membership). A premise a finite check has discharged (`native_premises`) carries status
       "discharged" and its record, and every verdict names it apart (`premise_discharged[...]`, "PREMISES
       DISCHARGED" in the notes) from the ASSUMED ones;
  (A4) the constants are the float64 values the source computes -- sqrt(2/pi) as fl(sqrt(fl(2/fl(pi)))), 0.044715,
       math.sqrt(d_head), math.sqrt(2), the config epsilon -- computed HERE by the same IEEE operations (A1).

The torch module is not in N as written: its LayerNorm kernel computes the moments by a Welford recurrence and its
softmax may multiply by a reciprocal. Its decisions are tied to N's by enumeration, never by this bound.

THE PER-OPERATION BOUNDS, each the distance between one operation's native output and the REAL operation on that
operation's own native inputs -- a contact per operation, never a leftover -- a polynomial with nonnegative
coefficients in magnitude bounds of its inputs, evaluated once with exact rationals rounded up (`EXACT`) or float64
rounded toward +inf (`FLOAT`), so its sup over a box is its value at the box's magnitudes. Their derivations from the
standard model (Higham §2.2 with gradual underflow; u = 2^-53, eta = 2^-1074) are T2 of
`mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md`:

  `dot_contact`              a sum or dot product in any tree (A2): gamma_n sum |x_i y_i| + n eta; a bias one more leaf
  `add_contact`              one addition (and the embedding, the residual adds): u |r|
  `ln_mu`, `ln_center`,      LayerNorm then an affine read (RC-N1): the mean's error, the centring widening the composer
  `ln_row`, `read_weight`,   applies before rho, the normalised row's contact H_i and the read's own (with a pair
  `read_tail`                margin's form, FM.19)
  `score_contact`            the scores fl_tree(Q.K) / fl(sqrt d_h)
  `softmax_rel`              the softmax row's relative contact (rho, tau), under the size condition Phi, gamma <= 2^-20
  `gelu_contact`             the tanh and erf GELU forms, tanh / erf within their premises (A3)

THE js32 DIALECT (Nano's serving engine: binary64 operations between binary32 typed-array stores,
`NativeClass(dialect="js32")`): every store RN32 (B2), `store_contact` after an operation; LayerNorm's reciprocal form
(`ln_constants(recip=True)`, `ln_row32`); the scores with their bias and store (`score_contact32`); the softmax's two
stores (`softmax_rel`); the stored value blend (`dot_contact32`); the engine's GELU G_NR by a running-error bound
over the input interval (`gelu_cheb_contact`), then the store.

THE STORE-BY-STORE ROUNDING-STABILITY CHECK (RC-K4, lifted 2026-10-31 from `relic_bridge/recovered/nano_second_org.py`'s
`PerWire`): `store_hull` maps the admitted pre-values [lo, hi] of one store to its hull [RN32(lo), RN32(hi)] -- RN32
is monotone, so every member's stored value lies in it -- counts the UNSTABLE stores (the ends in different binary32
cells) and the executed stores outside the hull (a fail-able consistency check); `endpoint_sum` is the source-order
sum at both ends, widened by twice the order-free bound for the any-tree class (a reordered sum leaves the source-
order class's hull, and stays in the any-tree class's); `ep_*` are the endpoint operations; the per-wire route over a
declared net is `composer.PerWire`.

BLIND CLASS. A bound is about executions in N. It cannot see whether an actual kernel honours (A2)-(A3): a library
that sums in extended precision, uses a compensated sum, or returns exp 10^6 ulps off is outside N, and a verdict
about N says nothing about it. `measure_contacts` (composer) compares each bound with the recon's actual contacts
at sample inputs -- a falsification test of the bound and the premises there, never a proof elsewhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from verification_kernel.certificates.core import Refusal, Verdict, decide

U = Fraction(1, 1 << 53)                 # unit roundoff of binary64, round to nearest
ETA = Fraction(1, 1 << 1074)             # the smallest subnormal
HALF_ETA = ETA / 2
ULP_REL = Fraction(1, 1 << 51)           # ulp*(y) = 2^-51 |y| + 2^-1074 >= one ulp of y in every convention
MAG_CAP = Fraction(1 << 300)             # (A1) no overflow: every enclosure below 2^300, every intermediate below 2^1000
RADICAND_FLOOR = Fraction(1, 1 << 900)   # the LayerNorm derivation's floor V + eps >= 2^-900
SIZE_CAP = Fraction(1, 1 << 20)          # the softmax derivation's Phi, gamma <= 2^-20
U32 = Fraction(1, 1 << 24)               # unit roundoff of binary32, round to nearest (the js32 stores)
ETA32_HALF = Fraction(1, 1 << 150)       # half the smallest binary32 subnormal 2^-149
DIALECTS = ("recon64", "js32")


def gamma(n: int) -> Fraction:
    """gamma_n = n u / (1 - n u): |prod_{j <= n} (1 + d_j) - 1| <= gamma_n for |d_j| <= u, n u < 1 (Higham 3.1)."""
    if n <= 0:
        return Fraction(0)
    if n * U >= 1:
        raise Refusal("gamma-domain", f"n u >= 1 at n = {n}")
    return n * U / (1 - n * U)


# ---- the two upward arithmetics -----------------------------------------------------------------------------------

def _up_bits(x: Fraction, w: int = 64) -> Fraction:
    """x rounded toward +inf to `w` significant bits (a larger bound is still a bound; denominators stay dyadic)."""
    if x == 0:
        return x
    n, d = x.numerator, x.denominator
    s = w - (abs(n).bit_length() - d.bit_length())
    if s >= 0:
        return Fraction(-((-(n << s)) // d), 1 << s)
    d <<= -s
    return Fraction((-((-n) // d)) << -s)


@lru_cache(maxsize=None)
def float_up(q: Fraction) -> float:
    """The least binary64 >= q (inf past the range): the float upper bracket of an exact constant."""
    q = Fraction(q)
    try:
        f = float(q)                     # correctly rounded
    except OverflowError:
        return math.inf if q > 0 else -math.nextafter(math.inf, 0)
    if Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


@lru_cache(maxsize=None)
def float_dn(q: Fraction) -> float:
    """The greatest binary64 <= q."""
    return -float_up(-Fraction(q))


class _ExactUp:
    """Exact rationals, each result rounded up to 64 significant bits."""

    name = "exact"

    @staticmethod
    def c(q):
        return _up_bits(Fraction(q))

    @staticmethod
    def add(a, b):
        return _up_bits(a + b)

    @staticmethod
    def mul(a, b):
        return _up_bits(a * b)


class _FloatUp:
    """float64 scalars or arrays, each result rounded toward +inf (np.nextafter of the round-to-nearest result, A1)."""

    name = "float"

    @staticmethod
    def c(q):
        return float_up(Fraction(q))

    @staticmethod
    def add(a, b):
        return np.nextafter(np.add(a, b), np.inf)

    @staticmethod
    def mul(a, b):
        return np.nextafter(np.multiply(a, b), np.inf)


EXACT = _ExactUp()
FLOAT = _FloatUp()


# ---- the premises ---------------------------------------------------------------------------------------------------

PREMISE_STATUS = ("assumed", "discharged")


def _premise_init(p):
    if p.status not in PREMISE_STATUS:
        raise Refusal("premise-status", f"{p.status!r}; known: {', '.join(PREMISE_STATUS)}")
    if p.status == "discharged" and not p.record:
        raise Refusal("discharge-without-record", f"{p.function}: a DISCHARGED premise names the check that discharged it")


def _premise_scaled(p, factor: int):
    """The premise with its budget times `factor`; a discharge survives a widening (the checked maximum stays under
    the larger budget), never a narrowing."""
    keep = p.status == "discharged" and factor >= 1
    return type(p)(p.function, p.ulps * factor, p.status if keep else "assumed", p.record if keep else "")


def _premise_notes(ps, unit: str, tag: str) -> str:
    """The notes' premise clause: the DISCHARGED premises with their records, then the ASSUMED ones."""
    dis = [p for p in ps if p.status == "discharged"]
    ass = [p for p in ps if p.status != "discharged"]
    out = []
    if dis:
        out.append(f"PREMISES DISCHARGED {tag}: " + "; ".join(f"{p.function} within {p.ulps} {unit} ({p.record})"
                                                             for p in dis))
    if ass:
        out.append(f"PREMISES ASSUMED, NOT CHECKED {tag}: " + ", ".join(f"{p.function} within {p.ulps} {unit}"
                                                                       for p in ass))
    return "; ".join(out)


@dataclass(frozen=True)
class UlpPremise:
    """(A3) for one native kernel: |f_nat(x) - f(x)| <= ulps * ulp*(f(x)), ulp*(y) = 2^-51 |y| + 2^-1074. ASSUMED
    unless `status` is "discharged", which names in `record` the finite check that discharged it on this host
    (`native_premises`); a verdict emits the status (`premise_discharged[...]`) and names it in its notes."""

    function: str
    ulps: int
    status: str = "assumed"
    record: str = ""

    def __post_init__(self):
        _premise_init(self)

    @property
    def discharged(self) -> bool:
        return self.status == "discharged"

    def scaled(self, factor: int) -> "UlpPremise":
        return _premise_scaled(self, factor)

    def bound(self, A, fmag):
        """The premise's absolute bound at |f(x)| <= fmag."""
        k = self.ulps
        return A.add(A.mul(A.c(k * ULP_REL), fmag), A.c(k * ETA))


@dataclass(frozen=True)
class NativeClass:
    """The native class N: (A1)-(A2) and (A4) as declared above, and the (A3) budgets. The budgets are PREMISES:
    every native verdict emits them (`premise_ulps[...]`) and names them in its notes. `dialect` names the executed
    op forms: "recon64" the reference recon (binary64 stores), "js32" Nano's engine (binary32 stores, the forms in
    the module docstring); the dialect is emitted as `dialect_js32` (0 or 1)."""

    exp: UlpPremise = UlpPremise("exp", 4)
    tanh: UlpPremise = UlpPremise("tanh", 4)
    pow3: UlpPremise = UlpPremise("pow(x,3)", 4)
    erf: UlpPremise = UlpPremise("erf", 4)
    dialect: str = "recon64"

    def __post_init__(self):
        if self.dialect not in DIALECTS:
            raise Refusal("native-dialect", f"{self.dialect!r}; known: {', '.join(DIALECTS)}")

    @property
    def js32(self) -> bool:
        return self.dialect == "js32"

    def _ps(self):
        return (self.exp, self.tanh, self.pow3, self.erf)

    def premises(self) -> dict:
        em = {f"premise_ulps[{p.function}]": Fraction(p.ulps) for p in self._ps()}
        em.update({f"premise_discharged[{p.function}]": Fraction(int(p.discharged)) for p in self._ps()})
        em["dialect_js32"] = Fraction(int(self.js32))
        return em

    def notes(self) -> str:
        st = ("binary32 round-to-nearest typed-array stores between binary64 operations (B2, the js32 dialect)"
              if self.js32 else "binary64 stores (the recon64 dialect)")
        return ("native class N: IEEE binary64 round-to-nearest with gradual underflow (A1; platform_check), any "
                f"summation tree with or without FMA (A2), {st}, the source's float constants (A4); "
                f"{_premise_notes(self._ps(), 'ulp*', '(A3)')}, ulp*(y) = 2^-51|y| + 2^-1074")

    def scaled(self, factor: int) -> "NativeClass":
        """The same class with every (A3) budget multiplied by `factor` (a sensitivity row); a discharge survives a
        widening only."""
        return NativeClass(*(p.scaled(factor) for p in self._ps()), dialect=self.dialect)


JS32 = NativeClass(dialect="js32")


DEFAULT = NativeClass()


# ---- the elementary bounds ------------------------------------------------------------------------------------------

def add_contact(A, r):
    """|fl(a +- b) - (a +- b)| <= u |a +- b| <= u r."""
    return A.mul(A.c(U), r)


def dot_contact(A, n: int, s):
    """Any summation tree of n leaves (products, FMA allowed; a bias is a leaf): <= gamma_n s + n eta, s >= sum |leaf|."""
    return A.add(A.mul(A.c(gamma(n)), s), A.c(n * ETA))


# ---- the js32 dialect: binary32 stores ------------------------------------------------------------------------------

def gamma32(n: int) -> Fraction:
    """gamma'_n = n u' / (1 - n u'), u' = (1 + u)(1 + u32) - 1: n levels of a binary64 operation then a binary32 store."""
    up = (1 + U) * (1 + U32) - 1
    if n * up >= 1:
        raise Refusal("gamma-domain", f"n u' >= 1 at n = {n}")
    return n * up / (1 - n * up)


def store_contact(A, con, ymag):
    """|RN32(y_nat) - y| <= con + u32 (|y| + con) + 2^-150 when |y_nat - y| <= con and |y| <= ymag (B2)."""
    return A.add(A.add(con, A.mul(A.c(U32), A.add(ymag, con))), A.c(ETA32_HALF))


def dot_contact32(A, n: int, s):
    """A sum of n leaves accumulated into a binary32 cell (every partial sum stored), any tree: gamma'_n s + n 2^-149."""
    return A.add(A.mul(A.c(gamma32(n)), s), A.c(n * 2 * ETA32_HALF))


def _f32_round(x, up: bool):
    """The nearest binary32 on the declared side of each float64 x, as float64 (overflow past FLT_MAX to +-inf)."""
    x = np.asarray(x, np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        f = x.astype(np.float32)
        f64 = f.astype(np.float64)
        f = np.where((f64 < x) if up else (f64 > x), np.nextafter(f, np.float32(np.inf if up else -np.inf)), f)
    return f.astype(np.float64)


def f32_dn(x):
    """The greatest binary32 <= x (float64 in, float64 out)."""
    return _f32_round(x, False)


def f32_up(x):
    """The least binary32 >= x."""
    return _f32_round(x, True)


def rn32(x):
    """RN32: binary32 round-to-nearest-even of float64 x, as float64 (one IEEE conversion, A1)."""
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


def store_hull(lo, hi, executed=None):
    """RC-K4's store, lifted from the Nano caller's `PerWire`: the admitted pre-values [lo, hi] (round-to-nearest
    endpoint images, so every member's pre-value lies inside) land in the hull (RN32(lo), RN32(hi)) -- RN32 is
    monotone. Returns (a, b, unstable, inconsistent): `unstable` counts the stores whose ends land in different
    binary32 cells (the members' freedom survives the store); `inconsistent` the executed stored values outside the
    hull (0 unless the replication or a premise fails at this host). A non-finite end refuses (`hull-cascade`)."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise Refusal("hull-cascade", "the carried hulls reach a non-finite store")
    a, b = rn32(lo), rn32(hi)
    unstable = int(np.sum(a != b))
    inconsistent = 0
    if executed is not None:
        ex = np.asarray(executed, np.float64)
        inconsistent = int(np.sum((ex < a) | (ex > b)))
    return a, b, unstable, inconsistent


def endpoint_sum(lo, hi, axis: int = -1, any_tree: bool = False):
    """The SOURCE-ORDER binary64 sum (acc = 0; acc += x_k in k order) at both ends of an admitted interval, rounding to
    nearest (monotone, so the ends bracket the source-order sum of every input inside); `any_tree` widens each end by
    twice the order-free bound, so every summation tree's result is inside (the frozen class)."""
    lo, hi = np.moveaxis(np.asarray(lo, np.float64), axis, -1), np.moveaxis(np.asarray(hi, np.float64), axis, -1)
    a, b = np.zeros(lo.shape[:-1]), np.zeros(lo.shape[:-1])
    for k in range(lo.shape[-1]):
        a, b = a + lo[..., k], b + hi[..., k]
    if not any_tree:
        return a, b
    n = lo.shape[-1]
    acc = np.zeros(lo.shape[:-1])
    for k in range(n):
        acc = acc + np.maximum(np.abs(lo[..., k]), np.abs(hi[..., k]))
    mag = np.nextafter(acc * float_up(1 / (1 - gamma(n))), np.inf)
    c = FLOAT.add(dot_contact(FLOAT, n, mag), dot_contact(FLOAT, n, mag))
    return np.nextafter(a - c, -np.inf), np.nextafter(b + c, np.inf)


# ---- per-program constants -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LNConstants:
    """The LayerNorm derivation's constants at width D (exact)."""

    D: int
    mu_factor: Fraction        # (gamma_(D-1)(1 + u) + u) / D: E_mu = mu_factor sum|x| + eta/2
    psi: Fraction              # |s_nat / sigma(z) - 1| <= psi
    lam1: Fraction             # Lam (1 + u)


def ln_constants(D: int, recip: bool = False) -> LNConstants:
    """`recip`: the js32 form t = fl(xc fl(1/s)) (one rounding more than fl(xc/s), so (1 + u)^3 in Lam)."""
    t1 = gamma(D + 1) + Fraction(1, 1 << 170)
    T = (1 + t1) * (1 + U) - 1
    psi = T * (1 + U) + U
    lam = (1 + U) ** (3 if recip else 2) / (1 - psi) - 1
    return LNConstants(D, _up_bits((gamma(D - 1) * (1 + U) + U) / D), _up_bits(psi), _up_bits(lam * (1 + U)))


def ln_mu(A, lnc: LNConstants, X1):
    """E_mu: the native mean's distance from the real mean, X1 >= sum_i |x_i|."""
    return A.add(A.mul(A.c(lnc.mu_factor), X1), A.c(HALF_ETA))


def ln_center(A, Emu, xcmag):
    """F_i = E_mu (1 + u) + u |xc_i|: the native centred coordinate's distance from the real one."""
    return A.add(A.mul(A.c(1 + U), Emu), A.mul(A.c(U), xcmag))


def ln_row(A, lnc: LNConstants, Z, rho_max, gabs, babs):
    """(H_i, Hhat_i) at the widened centred box: H_i >= |y_nat,i - yhat_i|, Hhat_i >= |y_nat,i|."""
    zgr = A.mul(A.mul(Z, gabs), rho_max)
    H = A.add(A.add(A.mul(A.c(lnc.lam1), zgr), A.mul(A.c(U), A.add(zgr, babs))),
              A.mul(A.c(HALF_ETA * (1 + U)), A.add(A.mul(A.c(1 + U), gabs), A.c(1))))
    return H, A.add(A.add(zgr, babs), H)


def ln_row32(A, H, Hhat):
    """The js32 LayerNorm output stored: |RN32(y_nat) - yhat| <= H + u32 Hhat + 2^-150, |RN32(y_nat)| <= the same
    increment over Hhat."""
    inc = A.add(A.mul(A.c(U32), Hhat), A.c(ETA32_HALF))
    return A.add(H, inc), A.add(Hhat, inc)


def read_weight(A, n: int, H, Hhat):
    """v_i = H_i + gamma_n Hhat_i: the read's contact is sum_i |W_ij| v_i + read_tail."""
    return A.add(H, A.mul(A.c(gamma(n)), Hhat))


def read_tail(A, n_leaves: int, babs, n_eta: int):
    """gamma_(n_leaves) |c_j| + n_eta eta."""
    return A.add(A.mul(A.c(gamma(n_leaves)), babs), A.c(n_eta * ETA))


@dataclass(frozen=True)
class ScoreConstants:
    DH: int
    f1: Fraction               # rho_dh_hi kappa_hi (1 + u)
    K1: Fraction               # max(kappa_hi (1 + u) - 1, 1 - kappa_lo (1 - u))


def score_constants(DH: int, rs_lo: Fraction, rs_hi: Fraction) -> ScoreConstants:
    """From an enclosure [rs_lo, rs_hi] of 1/sqrt(d_h): sqrt(d_h) in [d_h rs_lo, d_h rs_hi], r = math.sqrt(d_h) (A4)."""
    r = Fraction(math.sqrt(DH))
    k_lo, k_hi = DH * rs_lo / r, DH * rs_hi / r
    return ScoreConstants(DH, _up_bits(rs_hi * k_hi * (1 + U)),
                          _up_bits(max(k_hi * (1 + U) - 1, 1 - k_lo * (1 - U), Fraction(0))))


def score_contact(A, sc: ScoreConstants, absum, smag):
    """A score's contact: E_a f1 + |s| K1 + eta/2, E_a the d_h-product dot bound at absum >= sum |Q_c||K_c|."""
    return A.add(A.add(A.mul(A.c(sc.f1), dot_contact(A, sc.DH, absum)), A.mul(A.c(sc.K1), smag)), A.c(HALF_ETA))


@dataclass(frozen=True)
class ScoreConstants32:
    """The js32 scores: s = RN32(fl(fl(a * scale) + bias)), scale = fl(1/fl(sqrt d_h)) (A4)."""

    DH: int
    f1: Fraction               # scale (1 + u)
    K1: Fraction               # >= |scale (1 +- u) - 1/sqrt(d_h)| over the enclosure of 1/sqrt(d_h)


def score_constants32(DH: int, rs_lo: Fraction, rs_hi: Fraction) -> ScoreConstants32:
    sc = Fraction(1.0 / math.sqrt(DH))                    # (A4): the engine's two IEEE operations
    ends = [sc * (1 + U), sc * (1 - U)]
    return ScoreConstants32(DH, _up_bits(sc * (1 + U)), _up_bits(max(abs(e - r) for e in ends for r in (rs_lo, rs_hi))))


def score_contact32(A, sc: ScoreConstants32, absum, amag, smag, store: bool = True):
    """A js32 score's contact: E_a f1 + |a| K1 + eta/2 (the scaled dot), then + u (|s| + .) (the bias add) and the
    store (`store=False`: the pre-store contact); E_a the d_h-product dot bound at absum >= sum |Q_c||K_c|, amag >=
    |a|, smag >= |s| (s = a/sqrt(d_h) + b)."""
    E1 = A.add(A.add(A.mul(A.c(sc.f1), dot_contact(A, sc.DH, absum)), A.mul(A.c(sc.K1), amag)), A.c(HALF_ETA))
    E2 = A.add(E1, A.mul(A.c(U), A.add(smag, E1)))
    return store_contact(A, E2, smag) if store else E2


def softmax_rel(A, nc: NativeClass, spread, n: int):
    """(rho_sm, tau_sm, Phi) for a native softmax row of n entries with spread Delta: the contact of entry k is
    p_hi[k] rho_sm + tau_sm, valid when Phi <= 2^-20 and gamma_(n-1) <= 2^-20 (the caller compares Phi). The js32
    dialect adds its two stores and its reciprocal: rho + 3 u32 + u, tau + 2^-148 (the module docstring)."""
    k = nc.exp.ulps
    phi = A.add(A.mul(A.c(2 * U * (1 + 4 * k * U)), spread), A.c(4 * k * U))
    if gamma(n - 1) > SIZE_CAP:
        raise Refusal("softmax-size-condition", f"gamma_{n - 1} > 2^-20")
    rho = A.add(A.mul(A.c(3), phi), A.c(2 * gamma(n - 1) + 2 * U + (3 * U32 + U if nc.js32 else 0)))
    return rho, A.c((4 + 16 * n) * k * ETA + HALF_ETA + (4 * ETA32_HALF if nc.js32 else 0)), phi


@dataclass(frozen=True)
class GeluConstants:
    form: str
    k_hi: Fraction = Fraction(0)          # tanh: 0.044715
    K_f: Fraction = Fraction(0)           # tanh: the float 0.044715, exactly
    dk: Fraction = Fraction(0)
    C_f: Fraction = Fraction(0)           # tanh: the float sqrt(2/pi); erf: unused
    dc: Fraction = Fraction(0)
    e1: Fraction = Fraction(0)            # erf: K1_2 / sqrt 2 (upper)
    lip: Fraction = Fraction(0)           # erf: 2/sqrt(pi) (upper)


def gelu_constants(form: str, c_lo: Fraction, c_hi: Fraction) -> GeluConstants:
    """The tanh form's constants, [c_lo, c_hi] an enclosure of sqrt(2/pi) (the erf form: `gelu_erf_constants`)."""
    if form == "tanh":
        k = Fraction(44715, 10 ** 6)
        K_f = Fraction(0.044715)
        C_f = Fraction(float(np.sqrt(2.0 / np.pi)))           # (A4): the recon's constant, as computed
        return GeluConstants("tanh", k_hi=k, K_f=K_f, dk=abs(K_f - k), C_f=C_f,
                             dc=max(abs(C_f - c_lo), abs(C_f - c_hi)))
    raise Refusal("gelu-form", form)


def gelu_erf_constants(inv_sqrt2: tuple, two_over_sqrtpi_hi: Fraction) -> GeluConstants:
    """erf form: [inv_sqrt2] encloses 1/sqrt 2; r2 = math.sqrt(2.0); kappa_2 = sqrt(2)/r2 = 2 (1/sqrt 2)/r2."""
    r2 = Fraction(math.sqrt(2.0))
    k_lo, k_hi = 2 * inv_sqrt2[0] / r2, 2 * inv_sqrt2[1] / r2
    K1 = max(k_hi * (1 + U) - 1, 1 - k_lo * (1 - U), Fraction(0))
    return GeluConstants("erf", e1=_up_bits(K1 * inv_sqrt2[1]), lip=_up_bits(two_over_sqrtpi_hi))


def gelu_contact(A, gc: GeluConstants, nc: NativeClass, X):
    """|g_nat(x) - g(x)| at |x| <= X, the derivation in the module docstring."""
    c = A.c
    if gc.form == "tanh":
        X3 = A.mul(A.mul(X, X), X)
        P = nc.pow3.bound(A, X3)
        E2 = A.add(A.add(A.mul(c(gc.K_f), P), A.mul(c(gc.dk), X3)),
                   A.add(A.mul(c(U * gc.K_f), A.add(X3, P)), c(HALF_ETA)))
        p = A.add(X, A.mul(c(gc.k_hi), X3))                     # >= |x + k x^3|
        E3 = A.add(E2, A.mul(c(U), A.add(p, E2)))
        E4 = A.add(A.add(A.mul(c(gc.C_f), E3), A.mul(c(gc.dc), p)),
                   A.add(A.mul(c(U * gc.C_f), A.add(p, E3)), c(HALF_ETA)))
        E5 = A.add(E4, nc.tanh.bound(A, c(1)))
    else:
        E1 = A.add(A.mul(c(gc.e1), X), c(HALF_ETA))
        E5 = A.add(A.mul(c(gc.lip), E1), nc.erf.bound(A, c(1)))
    E6 = A.add(E5, A.mul(c(U), A.add(c(2), E5)))
    h = A.add(A.mul(c(Fraction(1, 2)), X), c(HALF_ETA))
    return A.add(A.add(A.mul(h, E6), A.mul(A.mul(c(U), h), A.add(c(2), E6))), c(3 * HALF_ETA))


# ---- the js32 endpoint operations (RC-K4's per-wire arithmetic, lifted from the Nano caller's `PerWire`) ----------
#
# Each takes admitted intervals (lo, hi) of its NATIVE operands and returns an interval holding the native result of
# every member of the js32 class on every operand inside them: every elementary native operation is monotone in each
# argument (a signed product through its four corners) and round-to-nearest is monotone, so the round-to-nearest
# images of the ends bracket it; on point operands this IS the native operation, in the source's order. The class's
# freedom enters only where the source leaves it: a binary64 reduction in any summation tree (`any_tree`: the source-
# order endpoint sum widened by twice the order-free bound) and Math.exp / Math.tanh within the premise. The results
# are PRE-STORE (the caller's `store_hull` / RN32 does the store), except `ep_blend`, whose partial sums are stores.

def ep_mul(a, b):
    p = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3])),
            np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3])))


def ep_mulw(a, w):
    """By point multipliers w (stored weights): monotone, the ends swapped where w < 0."""
    return np.where(w >= 0, a[0] * w, a[1] * w), np.where(w >= 0, a[1] * w, a[0] * w)


def _ep_tree(lo, hi, n, absum, any_tree):
    if not any_tree:
        return lo, hi
    c = dot_contact(FLOAT, n, absum)
    c = FLOAT.add(c, c)
    return np.nextafter(lo - c, -np.inf), np.nextafter(hi + c, np.inf)


def ep_linear(x, W, b, any_tree=True):
    """`ops.linear`: acc = b; acc += x_i W_oi in i order (binary64); x (lo, hi) [..., n], W [out, n], b [out]."""
    lo = np.broadcast_to(b, x[0].shape[:-1] + b.shape).copy()
    hi = lo.copy()
    for i in range(W.shape[1]):
        p = ep_mulw((x[0][..., i:i + 1], x[1][..., i:i + 1]), W[:, i])
        lo, hi = lo + p[0], hi + p[1]
    mag = np.maximum(np.abs(x[0]), np.abs(x[1]))
    return _ep_tree(lo, hi, W.shape[1] + 1, mag @ np.abs(W).T * float_up(1 + 4 * W.shape[1] * U) + np.abs(b), any_tree)


def ep_sum(x, axis=-1, any_tree=True):
    """acc = 0; acc += x_k in k order (binary64), at both ends; widened for any tree."""
    return endpoint_sum(x[0], x[1], axis, any_tree)


def ep_layernorm(x, g, b, eps=1e-5, any_tree=True):
    """`ops.layerNorm`: mean (sum, / D), d = x - mean, var (sum d d, / D), inv = 1/sqrt(var + eps), (d inv) g + b."""
    D = x[0].shape[-1]
    s = ep_sum(x, -1, any_tree)
    m = (s[0] / D)[..., None], (s[1] / D)[..., None]
    d = x[0] - m[1], x[1] - m[0]
    sq = (np.where(d[0] >= 0, d[0] * d[0], np.where(d[1] <= 0, d[1] * d[1], 0.0)), np.maximum(d[0] * d[0], d[1] * d[1]))
    v = ep_sum(sq, -1, any_tree)
    v = np.maximum(0.0, v[0]) / D, v[1] / D
    inv = 1.0 / np.sqrt(v[1] + eps), 1.0 / np.sqrt(v[0] + eps)
    t = ep_mulw(ep_mul(d, (inv[0][..., None], inv[1][..., None])), g)
    return t[0] + b, t[1] + b


def ep_scores(q, k, scale, bias, any_tree=True):
    """One query row: dot = sum_t q_t k_t in t order; s = dot * scale + bias; q (lo, hi) [DH], k (lo, hi) [nk, DH]."""
    lo, hi = np.zeros(k[0].shape[0]), np.zeros(k[0].shape[0])
    for t in range(q[0].shape[0]):
        p = ep_mul((q[0][t], q[1][t]), (k[0][:, t], k[1][:, t]))
        lo, hi = lo + p[0], hi + p[1]
    mq, mk = np.maximum(np.abs(q[0]), np.abs(q[1])), np.maximum(np.abs(k[0]), np.abs(k[1]))
    lo, hi = _ep_tree(lo, hi, q[0].shape[0], mk @ mq * float_up(1 + 4 * q[0].shape[0] * U), any_tree)
    lo, hi = ep_mulw((lo, hi), scale)
    return lo + bias, hi + bias


def _ep_exp(d, nc, C):
    from .composer import _exp_bounds
    lo, hi = _exp_bounds(d[0], C)[0], _exp_bounds(d[1], C)[1]
    p = nc.exp.bound(FLOAT, hi)
    return np.maximum(0.0, np.nextafter(lo - p, -np.inf)), np.nextafter(hi + p, np.inf)


def ep_softmax(s, nc, C, any_tree=True):
    """`softmaxRowInplace`: m = max; e = Math.exp(s - m) (premise); the numerator stored RN32; S = the sum of the
    UNROUNDED e in order; inv = 1/S; p = stored e * inv (pre-store). s (lo, hi) [..., n]."""
    m = s[0].max(axis=-1, keepdims=True), s[1].max(axis=-1, keepdims=True)
    e = _ep_exp((s[0] - m[1], s[1] - m[0]), nc, C)
    num = rn32(e[0]), rn32(e[1])
    S = ep_sum(e, -1, any_tree)
    n = e[0].shape[-1]
    s0 = np.maximum(S[0], np.nextafter(e[0].max(axis=-1) * float_dn(1 - gamma(max(n - 1, 1))), -np.inf))
    inv_hi = np.where(s0 > 0, 1.0 / np.where(s0 > 0, s0, 1.0), np.inf)  # any tree of nonnegatives >= (1 - gamma) max
    inv = (1.0 / S[1])[..., None], inv_hi[..., None]
    return num[0] * inv[0], np.where(num[1] > 0, num[1] * inv[1], 0.0)


def ep_blend(p, v):
    """merged[c] += p_j v_jc in j order, every partial sum stored RN32 (the stores fix the order): p (lo, hi)
    [..., nk], v (lo, hi) [..., nk, DH] (broadcast against p's leading axes); returns the POST-store interval
    [..., DH]."""
    lo = hi = 0.0
    for j in range(v[0].shape[-2]):
        q = ep_mul((p[0][..., j, None], p[1][..., j, None]), (v[0][..., j, :], v[1][..., j, :]))
        lo, hi = rn32(lo + q[0]), rn32(hi + q[1])
    return lo, hi


def ep_gelu(x, cof, nc, C):
    """`erf.ts` + `ops.gelu` op for op at the ends (the Clenshaw by corner products, Math.exp within the premise)."""
    s12 = math.sqrt(0.5)
    xs = x[0] * s12, x[1] * s12
    z = (np.where(xs[0] >= 0, xs[0], np.where(xs[1] <= 0, -xs[1], 0.0)), np.maximum(-xs[0], xs[1]))
    t = 2.0 / (2.0 + z[1]), 2.0 / (2.0 + z[0])
    u = 4.0 * t[0] - 2.0, 4.0 * t[1] - 2.0
    d = dd = (np.zeros_like(x[0]), np.zeros_like(x[0]))
    for j in range(len(cof) - 1, 0, -1):
        p = ep_mul(u, d)
        d, dd = ((p[0] - dd[1]) + cof[j], (p[1] - dd[0]) + cof[j]), d
    ud = ep_mul(u, d)
    E = ((-(z[1] * z[1]) + 0.5 * (cof[0] + ud[0])) - dd[1], (-(z[0] * z[0]) + 0.5 * (cof[0] + ud[1])) - dd[0])
    e = _ep_exp(E, nc, C)
    c = t[0] * e[0], t[1] * e[1]
    pos, neg = xs[0] >= 0, xs[1] < 0
    rl = np.where(pos, 1.0 - c[1], np.where(neg, c[0] - 1.0, np.minimum(1.0 - c[1], c[0] - 1.0)))
    rh = np.where(pos, 1.0 - c[0], np.where(neg, c[1] - 1.0, np.maximum(1.0 - c[0], c[1] - 1.0)))
    return ep_mul((0.5 * x[0], 0.5 * x[1]), (1.0 + rl, 1.0 + rh))


class _RunErr:
    """Running-error arithmetic for `enclosures.gelu_cheb_formula` (the js32 dialect's engine GELU), vectorized: a
    quantity is (lo, hi, E) -- [lo, hi] holds its REAL value for every input in the input interval (outward natural
    extension) and E >= |native - real| there, the native value being the printed binary64 operation on the native
    operands. Per operation y = op(a, b): |y_nat - y| <= |fl(op(a_nat, b_nat)) - op(a_nat, b_nat)| + |op(a_nat,
    b_nat) - op(a, b)|, the first u |.| (+ eta/2 for a product or quotient), the second by the operands' errors
    (add: Ea + Eb; mul: Ea (Mb + Eb) + Ma Eb; c / a, a > Ea: |c| Ea / ((a - Ea) a)); Math.exp within its premise k
    ulp* plus e^(hi + E) E (the mean value); 1/sqrt 2 real against Math.SQRT1_2 native. E is rounded up everywhere."""

    def __init__(self, C, nc: NativeClass):
        from .composer import _exp_bounds
        self.C, self.k, self.exp_b = C, nc.exp.ulps, _exp_bounds
        s12 = math.sqrt(0.5)                                        # (A4) Math.SQRT1_2: the nearest double to 1/sqrt 2
        self.s12n = s12
        self.d12 = max(abs(s12 - C["S12"][0]), abs(s12 - C["S12"][1]))
        self.d12 = float_up(Fraction(self.d12)) if self.d12 else 0.0
        self.u, self.he = float_up(U), float_up(HALF_ETA)

    @staticmethod
    def _up(x):
        return np.nextafter(x, np.inf)

    @staticmethod
    def _dn(x):
        return np.nextafter(x, -np.inf)

    @staticmethod
    def M(a):
        return np.maximum(np.abs(a[0]), np.abs(a[1]))

    def _rnd(self, E, mag):
        """E + u (mag): the rounding of a result whose native magnitude is at most mag."""
        up = self._up
        return up(E + up(self.u * mag))

    def const(self, c):
        return np.float64(c), np.float64(c), 0.0

    def neg(self, a):
        return -a[1], -a[0], a[2]

    def add(self, a, b):
        up, dn = self._up, self._dn
        lo, hi = dn(a[0] + b[0]), up(a[1] + b[1])
        E = up(a[2] + b[2])
        return lo, hi, self._rnd(E, up(self.M((lo, hi)) + E))

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def mul(self, a, b):
        up = self._up
        lo, hi = _imul_f(a, b)
        Ma, Mb = self.M(a), self.M(b)
        E = up(up(a[2] * up(Mb + b[2])) + up(Ma * b[2]))
        return lo, hi, up(self._rnd(E, up(up(Ma + a[2]) * up(Mb + b[2]))) + self.he)

    def add_c(self, a, c):
        up, dn = self._up, self._dn
        lo, hi = dn(a[0] + c), up(a[1] + c)
        return lo, hi, self._rnd(a[2], up(self.M((lo, hi)) + a[2]))

    def rsub_c(self, c, a):
        return self.add_c(self.neg(a), c)

    def rdiv(self, c, a):
        up, dn = self._up, self._dn
        m = dn(a[0] - a[2])
        if np.any(m <= 0):
            raise Refusal("nonpositive-divisor", "the G_NR divisor's native value may reach 0")
        lo, hi = dn(c / a[1]), up(c / a[0])
        E = up(up(abs(c) * a[2]) / dn(m * a[0]))
        return lo, hi, up(self._rnd(E, up(abs(c) / m)) + self.he)

    def scale(self, a, p):
        up, dn = self._up, self._dn
        return dn(a[0] * p), up(a[1] * p), up(up(a[2] * p) + self.he)

    def mul_s12(self, a):
        up = self._up
        lo, hi = _imul_f(a, self.C["S12"])
        Ma = self.M(a)
        E = up(up(a[2] * self.s12n) + up(Ma * self.d12))
        return lo, hi, up(self._rnd(E, up(up(Ma + a[2]) * self.s12n)) + self.he)

    def exp(self, a):
        up = self._up
        lo, hi = self.exp_b(a[0], self.C)[0], self.exp_b(a[1], self.C)[1]
        top = self.exp_b(up(a[1] + a[2]), self.C)[1]
        prem = up(up(self.k * float_up(ULP_REL) * top) + self.k * float_up(ETA))
        return lo, hi, up(prem + up(top * a[2]))


def _imul_f(a, b):
    p = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (np.nextafter(np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3])), -np.inf),
            np.nextafter(np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3])), np.inf))


def gelu_cheb_contact(lo, hi, cof, nc: NativeClass, C):
    """The js32 engine GELU's contact over [lo, hi] elementwise: sup |G_nat(x) - G_NR(x)| by `_RunErr` on each sign
    branch the interval meets (the native and real branch agree: fl(x SQRT1_2) keeps the sign of x, and at x = 0 both
    give 0), BEFORE the output store (the caller adds `store_contact`). C: the float engine's constants (its 1/sqrt 2
    bracket and exp)."""
    from verification_kernel.certificates.enclosures import gelu_cheb_formula
    Ar = _RunErr(C, nc)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    E = np.zeros(lo.shape)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        for sg, sel in ((-1, lo < 0), (1, hi >= 0)):
            if sel.any():
                a, b = (lo[sel], np.minimum(hi[sel], 0.0)) if sg < 0 else (np.maximum(lo[sel], 0.0), hi[sel])
                E[sel] = np.maximum(E[sel], gelu_cheb_formula(Ar, (a, b, 0.0), sg, cof)[2])
    if not np.all(np.isfinite(E)):
        raise Refusal("nan-input", "the G_NR running error is not finite")
    return E


# ---- the platform and the premises, read on this host --------------------------------------------------------------

def platform_check() -> Verdict:
    """(A1) on this host, through numpy's vectorized paths: ties to even, gradual underflow (no flush-to-zero, no
    denormals-are-zero), directed neighbours, correctly rounded division and sqrt on known cases."""
    one = np.ones(64)
    sub = np.full(64, 2.0 ** -1022)
    tiny = np.full(64, 2.0 ** -1074)
    em = {
        "tie_to_even_fails": Fraction(int(np.sum(one + 2.0 ** -53 != 1.0))
                                      + int(np.sum((one + 2.0 ** -52) + 2.0 ** -53 != 1.0 + 2.0 ** -51))),
        "flush_to_zero_fails": Fraction(int(np.sum(sub * 0.5 != 2.0 ** -1023)) + int(np.sum(tiny * 1.0 != 2.0 ** -1074))
                                        + int(np.sum(tiny + tiny != 2.0 ** -1073))),
        "nextafter_fails": Fraction(int(np.sum(np.nextafter(one, np.inf) != 1.0 + 2.0 ** -52))
                                    + int(np.sum(np.nextafter(one, -np.inf) != 1.0 - 2.0 ** -53))),
        "rounding_fails": Fraction(int(np.sum(one / 3.0 != float.fromhex("0x1.5555555555555p-2")))
                                   + int(np.sum(np.sqrt(one * 2.0) != float.fromhex("0x1.6a09e667f3bcdp+0")))
                                   + int(np.sum(np.sqrt(one * 3.0) != float.fromhex("0x1.bb67ae8584caap+0")))),
    }
    return decide("premise-check+written-theorem", "(A1) IEEE binary64 round-to-nearest-even with gradual underflow",
                  em, [(k.replace("_fails", ""), k, "==", 0) for k in em])


# ======================================================================================================================
#  THE f32 DIALECT: every operation one IEEE binary32 operation (2026-10-31; benchmark model's declared local realization)
# ======================================================================================================================
#
# THE CLASS N32(premises). Every execution of a declared convolutional program (`convnet.py`) in which
#   (C1) every elementwise +, -, *, /, sqrt is ONE IEEE 754 binary32 operation, round-to-nearest-even, with gradual
#        underflow and no overflow -- checked on this host by `platform_check32`, the no-overflow part by the composer
#        (every enclosure below 2^100);
#   (C2) every reduction (a convolution's or a linear map's dot product with its bias, a spatial sum) is evaluated in
#        SOME binary32 summation tree, each product rounded once (the drawer's sequential order is one such tree);
#   (C3) exp and tanh return within k ulp32* of the REAL function at their native argument, ulp32*(y) = 2^-22 |y| +
#        2^-149 (at least one binary32 ulp in every convention). A PREMISE (`Ulp32Premise`), emitted by every native
#        verdict and never checked by it; `sample_ulps32` reads it at sample points as evidence only. Its binary32
#        domain is finite: `native_premises.discharged_f32` returns the class with (C3) DISCHARGED where a recorded
#        exhaustive scan of the host's kernels matches this host;
#   (C4) the stored constants (a batch norm's denominator s = fl(sqrt(fl(v + eps)))) are the binary32 values the
#        source computes, computed HERE by the same IEEE operations (C1).
# The per-operation bounds, each the distance between an operation's native output and the REAL operation on its own
# native inputs (derived from the binary32 standard model, u32 = 2^-24, eta32 = 2^-149: T2 of
# `mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md`): `dot_contact_f32` (any tree of n leaves, C2),
# `add_contact_f32`, `mul_contact_f32`, `mean_contact_f32` (the spatial mean), `bn_contact_f32` (the eval batch norm with
# its stored denominator), `logistic_contact_f32` (refused where exp32 could overflow: the argument's hull below -80),
# `tanh_contact_f32` (the premise itself); ReLU, gathers and slices are exact.

ETA32 = Fraction(1, 1 << 149)            # the smallest binary32 subnormal
MAG_CAP32 = Fraction(1 << 100)           # (C1) no overflow: every enclosure below 2^100
ULP32_REL = Fraction(1, 1 << 22)         # ulp32*(y) = 2^-22 |y| + 2^-149 >= one binary32 ulp of y
LOGISTIC_FLOOR = -80.0                   # exp32(-x) finite for x >= -80 (e^80 < 2^116 < FLT_MAX)


def gamma_f32(n: int) -> Fraction:
    """gamma32_n = n u32 / (1 - n u32)."""
    if n <= 0:
        return Fraction(0)
    if n * U32 >= 1:
        raise Refusal("gamma-domain", f"n u32 >= 1 at n = {n}")
    return n * U32 / (1 - n * U32)


@dataclass(frozen=True)
class Ulp32Premise:
    """(C3) for one native binary32 kernel: |f_nat(x) - f(x)| <= ulps * ulp32*(f(x)). ASSUMED unless `status` is
    "discharged" (`native_premises.discharged_f32`: every finite binary32 input checked on this host, `record` the
    check and its exact maximum)."""

    function: str
    ulps: int
    status: str = "assumed"
    record: str = ""

    def __post_init__(self):
        _premise_init(self)

    @property
    def discharged(self) -> bool:
        return self.status == "discharged"

    def scaled(self, factor: int) -> "Ulp32Premise":
        return _premise_scaled(self, factor)

    def bound(self, A, fmag):
        k = self.ulps
        return A.add(A.mul(A.c(k * ULP32_REL), fmag), A.c(k * ETA32))


@dataclass(frozen=True)
class NativeF32:
    """The native binary32 class N32: (C1), (C2), (C4) as declared above and the (C3) budgets, emitted by every native
    verdict (`premise_ulps32[...]`) and named in its notes."""

    exp: Ulp32Premise = Ulp32Premise("exp32", 4)
    tanh: Ulp32Premise = Ulp32Premise("tanh32", 4)
    dialect: str = "f32"

    @property
    def js32(self) -> bool:
        return False

    def premises(self) -> dict:
        em = {f"premise_ulps32[{p.function}]": Fraction(p.ulps) for p in (self.exp, self.tanh)}
        em.update({f"premise_discharged[{p.function}]": Fraction(int(p.discharged)) for p in (self.exp, self.tanh)})
        em["dialect_f32"] = Fraction(1)
        return em

    def notes(self) -> str:
        return ("native class N32: every operation one IEEE binary32 operation, round-to-nearest with gradual underflow "
                "(C1; platform_check32), any binary32 summation tree, products rounded once (C2), the source's binary32 "
                f"constants (C4); {_premise_notes((self.exp, self.tanh), 'ulp32*', '(C3)')}, ulp32*(y) = 2^-22|y| + "
                "2^-149")

    def scaled(self, factor: int) -> "NativeF32":
        return NativeF32(self.exp.scaled(factor), self.tanh.scaled(factor))


F32 = NativeF32()


def dot_contact_f32(A, n: int, s):
    """Any binary32 tree of n leaves (products rounded once; a bias a leaf): gamma32_n s + n eta32, s >= sum|leaf|."""
    return A.add(A.mul(A.c(gamma_f32(n)), s), A.c(n * ETA32))


def add_contact_f32(A, r):
    return A.mul(A.c(U32), r)


def mul_contact_f32(A, r):
    return A.add(A.mul(A.c(U32), r), A.c(ETA32 / 2))


def mean_contact_f32(A, S: int, s):
    """fl(fl_tree(sum of S) / S) against the real mean, s >= sum|x|: gamma32_S s / S + eta32/2."""
    return A.add(A.mul(A.c(gamma_f32(S) / S), s), A.c(ETA32 / 2))


@dataclass(frozen=True)
class BNConstants32:
    """Per channel: a = g / sqrt(v + eps) enclosed, the native denominator s = fl32(sqrt(fl32(v + eps))) (C4), Lam
    from kappa = sqrt(v + eps) / s enclosed, and E = |g|(1 + u32) eta32/2 + eta32/2."""

    a_lo: np.ndarray
    a_hi: np.ndarray
    s: np.ndarray
    lam: np.ndarray
    E: np.ndarray


def bn_constants32(var, gamma_, eps, rsqrt) -> BNConstants32:
    """`rsqrt(q)` -> (lo, hi) exact rationals with lo <= 1/sqrt(q) <= hi (the kernel's squaring-verified enclosure);
    var, gamma_ binary32 arrays, eps a binary32 scalar, all exact as stored."""
    var32, g32, e32 = np.asarray(var, np.float32), np.asarray(gamma_, np.float32), np.float32(eps)
    s32 = np.sqrt(np.add(var32, e32, dtype=np.float32))
    a_lo, a_hi, lam, E = [], [], [], []
    for v, g, s in zip(var32.tolist(), g32.tolist(), s32.tolist()):
        lo, hi = rsqrt(Fraction(v) + Fraction(float(e32)))                     # 1/S in [lo, hi]
        G, sq = Fraction(g), Fraction(s)
        ends = (G * lo, G * hi)
        a_lo.append(float_dn(min(ends)))
        a_hi.append(float_up(max(ends)))
        k_lo, k_hi = 1 / (hi * sq), 1 / (lo * sq)                               # kappa = S / s
        lam.append(float_up(max(k_hi * (1 + U32) ** 3 - 1, 1 - k_lo * (1 - U32) ** 3, Fraction(0))))
        E.append(float_up(abs(G) * (1 + U32) * ETA32 / 2 + ETA32 / 2))
    f = lambda a: np.asarray(a, np.float64)
    return BNConstants32(f(a_lo), f(a_hi), s32.astype(np.float64), f(lam), f(E))


def bn_contact_f32(A, lam, E, amag, cmag, ymag):
    """(1 + u32)(|a| |x - mu| Lam + E) + u32 |y| at |a| <= amag, |x - mu| <= cmag, |y| <= ymag (per coordinate)."""
    return A.add(A.mul(A.c(1 + U32), A.add(A.mul(A.mul(amag, cmag), lam), E)), A.mul(A.c(U32), ymag))


def logistic_contact_f32(A, nc: NativeF32, smag):
    """sigma_max ((1 + u32) / ((1 - th)(1 - u32)) - 1) + eta32/2, th = k (2^-22 + 2^-149)."""
    th = nc.exp.ulps * (ULP32_REL + ETA32)
    rho = (1 + U32) / ((1 - th) * (1 - U32)) - 1
    return A.add(A.mul(A.c(rho), smag), A.c(ETA32 / 2))


def tanh_contact_f32(A, nc: NativeF32, tmag):
    return nc.tanh.bound(A, tmag)


def platform_check32() -> Verdict:
    """(C1) on this host, through numpy's vectorized float32 paths: ties to even, gradual underflow (no flush-to-zero),
    correctly rounded division and sqrt on known cases."""
    f = np.float32
    one = np.ones(64, f)
    sub = np.full(64, f(2.0 ** -126))
    tiny = np.full(64, f(2.0 ** -149))
    em = {
        "tie_to_even_fails": Fraction(int(np.sum(one + f(2.0 ** -24) != f(1.0)))
                                      + int(np.sum((one + f(2.0 ** -23)) + f(2.0 ** -24) != f(1.0 + 2.0 ** -22)))),
        "flush_to_zero_fails": Fraction(int(np.sum(sub * f(0.5) != f(2.0 ** -127))) + int(np.sum(tiny * f(1.0) != tiny))
                                        + int(np.sum(tiny + tiny != f(2.0 ** -148)))),
        "rounding_fails": Fraction(int(np.sum(one / f(3.0) != f(float.fromhex("0x1.555556p-2"))))
                                   + int(np.sum(np.sqrt(one * f(2.0)) != f(float.fromhex("0x1.6a09e6p+0"))))
                                   + int(np.sum(np.sqrt(one * f(3.0)) != f(float.fromhex("0x1.bb67aep+0"))))),
    }
    return decide("premise-check+written-theorem", "(C1) IEEE binary32 round-to-nearest-even with gradual underflow",
                  em, [(k.replace("_fails", ""), k, "==", 0) for k in em])


def sample_ulps32(fn: str, xs) -> dict:
    """EVIDENCE for a (C3) premise, never proof: numpy's float32 kernel (on the whole array, its vectorized path)
    against the kernel's exact enclosure of the real function at each binary32 sample, in units of ulp32*."""
    from verification_kernel.certificates.enclosures import exp_enclosure, tanh_enclosure
    x32 = np.asarray(xs, np.float32).ravel()
    if fn not in ("exp32", "tanh32"):
        raise Refusal("unknown-function", fn)
    nat = np.exp(x32) if fn == "exp32" else np.tanh(x32)
    worst, at = Fraction(0), None
    for x, y in zip(x32.tolist(), nat.astype(np.float64).tolist()):
        v = exp_enclosure(Fraction(x), bits=60) if fn == "exp32" else tanh_enclosure(Fraction(x), bits=60)
        lo, hi = v.emitted["lo"], v.emitted["hi"]
        err = max(abs(Fraction(y) - lo), abs(Fraction(y) - hi))
        unit = ULP32_REL * min(abs(lo), abs(hi)) + ETA32
        if err / unit > worst:
            worst, at = err / unit, x
    return {"function": fn, "n": int(x32.size), "max_ulps32": float(worst), "at": at}
