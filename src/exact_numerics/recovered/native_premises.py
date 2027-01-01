"""recovered/native_premises.py -- THE NATIVE PREMISES: DISCHARGED WHERE A FINITE EXACT CHECK REACHES, TYPED WHERE IT
DOES NOT (2026-10-31).

`native_bounds.py` proves the native contact bounds of three native classes -- N (binary64, the GPT-2-form recon), its
js32 dialect (Nano's engine) and N32 (binary32, benchmark model's drawer) -- CONDITIONAL on typed premises it emits and
never checks: (A3)/(B3)/(C3) the transcendental kernels within k ulp* of the real function, and, for the affine checker,
(Z0) the host's BLAS products and numpy reductions are summation trees. This module takes each premise to the
strongest form a finite exact check gives it. `_check_recovered_premises.py` gates it on planted ground truth.

THE BINARY32 KERNELS (C3) -- DISCHARGED BY EXHAUSTION. A binary32 kernel has 2^32 inputs, 2^32 - 2^24 of them finite.
`scan_f32` runs the HOST'S kernel exactly as the drawer calls it (numpy's float32 ufunc on a contiguous array) on
every finite input of a bit-pattern range and compares each result with a PROVED float64 enclosure of the real
function at that input:

  exp    `composer._exp_bounds`: range reduction k = rint(x / ln 2), k ln2_hi exact, ln 2 - ln2_hi bracketed, the
         degree-13 Taylor polynomial with interval coefficients and its Lagrange remainder, times 2^k -- every basic
         operation one IEEE binary64 operation rounded outward (A1, `platform_check`), the constants' kernel verdicts
         in the scan's ledger. Relative width at most 1.4e-15 = 1.1e-8 ulp32.
  tanh   odd; for 0 <= a < 2^-4 the Leibniz bracket S_6 <= tanh a <= S_5 of the alternating Taylor series (tanh x =
         sum_n (-1)^(n+1) c_n x^(2n-1), c_n = 2 (4^n - 1) zeta(2n) / pi^(2n), so c_(n+1) / c_n <= 5 / pi^2 and the terms
         decrease in magnitude for |x| < 1: the partial sums bracket the sum); for a >= 2^-4, tanh a = (1 - E) / (1 + E)
         with E = e^(-2a) by `_exp_bounds` (1 - E >= 0.117, so the relative width stays below 1e-14).

So the scan's verdict is a FACT about the host's kernel on its whole finite domain -- not a sample -- resting on (A1)
alone. Its measures, each bracketed (an upper bound from the enclosure's far end over its least magnitude, a lower
bound from the distance to the enclosure over its greatest; the brackets differ by the enclosure's width, < 2^-20):

  ulp32*  |y - f(x)| / (2^-22 |f(x)| + 2^-149) -- the premise's own unit (`native_bounds.Ulp32Premise`; between two and
          four binary32 ulps, at least one in every convention);
  ulp32   |y - f(x)| / ulp32(f(x)), ulp32(t) = 2^(max(floor(log2 |t|), -126) - 23) -- the conventional unit;
  CR      y = RN32(f(x)), decided where the enclosure's two ends round to one binary32 value.

exp's domain is the finite inputs whose real exp lies at or below FLT_MAX; above it the scan counts the inputs whose
native value is not the IEEE overflow result (+inf, or FLT_MAX below the rounding midpoint). The certificates use
x <= 80 (`native_bounds.LOGISTIC_FLOOR`). `exhaustive_f32` is the recorded run (all 2^32 patterns, multiprocessing); a
gate cell scans slices. The recorded results live in `RECORDED_F32` with the host they were measured on: exp32 at most
0.8918806 ulp32* (2.5407613 ulp32, at x = -62.02950668334961), tanh32 at most 0.4568672 ulp32* (the conventional
maximum 1.3735998 ulp32 at x = 0.5025483965873718) -- both under 1 ulp32*, so the premise holds at k = 1 as well.

THE HOST (`host_fingerprint`). numpy dispatches float32 exp and tanh to SIMD kernels chosen per build and per CPU
target (this host: numpy 2.4.0, dispatch target X86_V3 = AVX2 + FMA3). The scan runs the contiguous path; strided,
0-d and short-array calls agreed with it bit for bit at 100 000 samples (evidence of path independence, not a proof).
A discharge holds on a host whose key matches the record (numpy version, the dispatch targets found, OS, machine) and
NOWHERE ELSE: `discharged_f32` returns the class with DISCHARGED premises only there, and the ASSUMED class otherwise.

SUMMATION TREES (A2, C2, Z0) -- THE PREMISE REPLACED BY THE BOUND THE PROOFS USE. Every proof in `native_bounds` uses
one fact per reduction: its native output lies within gamma_n sum |leaf| + n eta of the exact sum of its leaves (the
order-free bound). "Is a summation tree" is a structural claim about a black-box library and no finite test proves it;
"lies within the order-free bound" is a property of the executed VALUES and is checked here, product by product:

  `seq_matmul`, `seq_matmul_upper`, `seq_sum`  the checker's products and reductions in an order this module controls
                (sequential, elementwise IEEE operations: (A1) alone) -- the Z0-free replacements for numpy/BLAS;
  `audit_product`  an executed product P (BLAS, a library, any engine) against the order-free bound of the EXACT
                product of its operands: an error-free reference (Veltkamp splits make every partial product exact;
                Knuth's TwoSum makes every addition exact; the compensation's own roundings are summed upward) brackets
                A B, and the verdict decides |P - A B| <= gamma_n sum |a b| + n eta entrywise. A member of the
                bound-defined class N' (which contains every summation tree, extended accumulators and compensated
                sums) passes; Strassen-type or reduced-precision products that break the componentwise bound fail.
  `audit_sum`   an executed sum of n stored values against gamma_(n-1) sum |x| (a layer norm's moments, a softmax row).
  `audit_recon_gpt2`  the GPT-2-form recon's decision path at one input, tied to `recon_forward` bit for bit, every
                reduction audited and every exp / tanh / x ** 3 call checked at its executed argument: the recon's
                execution there is a member of N by its values.

Where the reductions are sequential by SOURCE (benchmark model's drawer `F32Replay._dot`, Nano's engine in ECMAScript's
left-to-right order) no summation premise is needed: one order is one tree, by (A1)/(C1). Where the native runs BLAS
(the GPT-2-form recon) (A2) is checked by values at each audited input and stays a premise elsewhere; where the affine
checker does (`affine.py`), (Z0) stays a premise until its products are routed through the `seq_*` functions -- the page
`RECOVERED_COMPUTATION_PREMISES.md` lists the sites and the cost.

THE FLOAT64 KERNELS (A3, B3) -- EVIDENCE, TYPED, AND THE EXECUTED ARGUMENTS CHECKED. 2^64 inputs admit no
exhaustion. `sample_evidence` reads a kernel's values (`native_values`: numpy's float64 exp / tanh / x ** 3, the NeoX
recon's erf, or Node's Math.exp / Math.tanh) at declared arguments against the kernel's exact-rational enclosures
(`enclosures.exp_enclosure`, `tanh_enclosure`, `erf_enclosure`, bits = 80; x^3 exactly) and returns a
"sampled-premise-evidence" verdict: it can refute a premise, never prove it, and the premise stays ASSUMED in every
native verdict. `executed_arguments_check` does the same at EVERY argument a declared finite set of executions
computed: a pass makes those executions members of the class at every kernel call (an "executed-membership-check"),
while the class's premise stays ASSUMED. `audit_recon_gpt2` reads the GPT-2-form recon's exp / tanh / x ** 3
arguments, `audit_erf_neox` the NeoX recon's erf arguments (the erf GELU every NeoX native verdict's premise names).

BLIND CLASS. An exhaustive verdict is about the kernel this process executed, on this host, through this call path; a
different numpy build, dispatch target or call path is a different kernel. It cannot see a kernel that changes its
result with state (the FP environment, a JIT tier). `audit_product` is about the product it was handed; that P is
the product the certificate's native executed is the caller's binding (`audit_recon_gpt2` makes it by re-executing the
recon's own expressions and tying the logits bit for bit).
"""
from __future__ import annotations

import json
import math
import platform
import time
from fractions import Fraction

import numpy as np

try:
    from . import composer as CP
except ImportError:
    CP = None  # type: ignore[assignment]
from . import native_bounds as NB
from verification_kernel.certificates.core import Refusal, Verdict, decide

_up = (lambda x: np.nextafter(x, np.inf)) if CP is None else CP._up
_dn = (lambda x: np.nextafter(x, -np.inf)) if CP is None else CP._dn
FINITE_F32 = (1 << 32) - (1 << 24)                 # the finite binary32 bit patterns
FLT_MAX = float(np.finfo(np.float32).max)
F32_OVF_MID = (2.0 - 2.0 ** -24) * 2.0 ** 127      # RN32(t) = +inf iff t >= this (no real exp lands on it)
ULP32_REL = 2.0 ** -22                              # ulp32*(y) = 2^-22 |y| + 2^-149 (`native_bounds.ULP32_REL`)
ETA32 = 2.0 ** -149
SERIES_MAX = 2.0 ** -4                              # tanh: the Leibniz bracket below, (1 - E) / (1 + E) above
_TANH_CO = ((1, 3), (2, 15), (17, 315), (62, 2835), (1382, 155925))      # c_2 .. c_6
HIST_EDGES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, math.inf)                # conventional-ulp32 histogram (upper bounds)
F32_FUNCTIONS = ("exp32", "tanh32")


# ======================================================================================================================
#  THE HOST
# ======================================================================================================================

def host_fingerprint() -> dict:
    """The kernel-identifying facts of this process: numpy's version and SIMD dispatch, the OS and the machine (the
    `key` a recorded discharge must match), with the CPU and Python for the record."""
    from numpy._core._multiarray_umath import __cpu_baseline__, __cpu_dispatch__, __cpu_features__
    found = [t for t in __cpu_dispatch__ if __cpu_features__.get(t)]
    key = {"numpy": np.__version__, "simd_baseline": list(__cpu_baseline__), "simd_dispatch_found": found,
           "system": platform.system(), "machine": platform.machine()}
    return {"key": key, "processor": platform.processor(), "python": platform.python_version(),
            "release": f"{platform.release()} {platform.version()}"}


def host_matches(record_key: dict) -> bool:
    return host_fingerprint()["key"] == record_key


# ======================================================================================================================
#  THE PROVED FLOAT64 REFERENCES (A1 only)
# ======================================================================================================================

_C = {}


def constants():
    """The float engine's constants and the kernel verdicts they rest on (`composer._float_constants`)."""
    if "c" not in _C:
        led = CP.Ledger()
        _C["c"] = CP._float_constants(led)
        _C["taken"], _C["failed"] = led.taken, len(led.failed)
    return _C["c"]


def constants_ledger() -> tuple:
    """(verdicts taken, verdicts failed) for the references' constants."""
    constants()
    return _C["taken"], _C["failed"]


def exp_ref(x, C=None):
    """(lo, hi) with lo <= e^x <= hi at every float64 x (the composer's proved enclosure)."""
    return CP._exp_bounds(np.asarray(x, np.float64), constants() if C is None else C)


def _tanh_series(a):
    """0 <= a < 2^-4: (lower of S_6, upper of S_5), the Leibniz bracket of tanh a, every operation rounded outward."""
    a2l, a2h = np.maximum(0.0, _dn(a * a)), _up(a * a)
    pl, ph = a, a
    t = []
    for p, q in _TANH_CO:
        pl, ph = np.maximum(0.0, _dn(pl * a2l)), _up(ph * a2h)              # a^(2n-1), n = 2 .. 6
        t.append((np.maximum(0.0, _dn(NB.float_dn(Fraction(p, q)) * pl)), _up(NB.float_up(Fraction(p, q)) * ph)))
    lo, hi = a, a                                                           # S_5 = a - t2 + t3 - t4 + t5
    for j, (tl, th) in enumerate(t[:4]):
        lo, hi = (_dn(lo - th), _up(hi - tl)) if j % 2 == 0 else (_dn(lo + tl), _up(hi + th))
    return _dn(lo - t[4][1]), hi                                            # S_6 = S_5 - t6


def tanh_ref(x, C=None, series: bool = True):
    """(lo, hi) with lo <= tanh x <= hi at every float64 x. `series=False` drops the small-argument branch (the gate's
    loose adversary: (1 - E) / (1 + E) loses relative precision as a -> 0)."""
    C = constants() if C is None else C
    x = np.asarray(x, np.float64)
    a = np.abs(x)
    El, Eh = CP._exp_bounds(-2.0 * a, C)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo = np.maximum(0.0, _dn(_dn(1.0 - Eh) / _up(1.0 + Eh)))
        hi = np.minimum(1.0, _up(_up(1.0 - El) / _dn(1.0 + El)))
    if series:
        small = a < SERIES_MAX
        if small.any():
            sl, sh = _tanh_series(a[small])
            lo, hi = lo.copy(), hi.copy()
            lo[small], hi[small] = sl, sh
    neg = x < 0
    return np.where(neg, -hi, lo), np.where(neg, -lo, hi)


REFS = {"exp32": exp_ref, "tanh32": tanh_ref}
KERNELS = {"exp32": np.exp, "tanh32": np.tanh}


# ======================================================================================================================
#  THE MEASURES
# ======================================================================================================================

def _ulp32_of(m):
    """ulp32 of magnitudes m >= 0 (float64): 2^(max(floor(log2 m), -126) - 23); 2^-149 at m = 0."""
    _, e = np.frexp(m)
    return np.where(m > 0, np.ldexp(1.0, np.maximum(e - 1, -126) - 23), ETA32)


def measure(y, lo, hi):
    """Per input: the native y (float64 holding a binary32 value) against the enclosure [lo, hi] of f(x). Returns
    (star_hi, star_lo, ulp_hi, ulp_lo, cr): upper and lower bounds of the error in ulp32* and in ulp32, and the CR
    class (1 correctly rounded, 0 not, -1 undecided). Every bound rounded the safe way."""
    with np.errstate(invalid="ignore", over="ignore"):
        e_hi = np.maximum(_up(np.abs(y - lo)), _up(np.abs(y - hi)))
        e_lo = np.maximum(0.0, np.maximum(_dn(lo - y), _dn(y - hi)))
        same = (lo > 0) | (hi < 0)
        fmin = np.where(same, np.minimum(np.abs(lo), np.abs(hi)), 0.0)
        fmax = np.maximum(np.abs(lo), np.abs(hi))
        u_lo = _dn(_dn(ULP32_REL * fmin) + ETA32)
        u_hi = _up(_up(ULP32_REL * fmax) + ETA32)
        star_hi, star_lo = _up(e_hi / u_lo), np.maximum(0.0, _dn(e_lo / u_hi))
        ulp_hi, ulp_lo = _up(e_hi / _ulp32_of(fmin)), np.maximum(0.0, _dn(e_lo / _ulp32_of(fmax)))
        rl, rh = lo.astype(np.float32).astype(np.float64), hi.astype(np.float32).astype(np.float64)
    cr = np.where(rl == rh, (y == rl).astype(np.int8), np.int8(-1))
    return star_hi, star_lo, ulp_hi, ulp_lo, cr


def _empty_stats():
    return {"patterns": 0, "finite": 0, "domain": 0, "overflow": 0, "overflow_bad": 0, "straddle": 0,
            "max_star_hi": 0.0, "at_star_hi": None, "max_star_lo": 0.0, "at_star_lo": None,
            "max_ulp_hi": 0.0, "at_ulp_hi": None, "max_ulp_lo": 0.0,
            "cr": 0, "not_cr": 0, "undecided": 0, "max_ref_width_star": 0.0,
            "hist_ulp": [0] * (len(HIST_EDGES) - 1)}


def merge(a: dict, b: dict) -> dict:
    """Two slice statistics into one (counts summed, maxima with their witnesses)."""
    out = dict(a)
    for k in ("patterns", "finite", "domain", "overflow", "overflow_bad", "straddle", "cr", "not_cr", "undecided"):
        out[k] = a[k] + b[k]
    for k, at in (("max_star_hi", "at_star_hi"), ("max_star_lo", "at_star_lo"), ("max_ulp_hi", "at_ulp_hi")):
        if b[k] > a[k] or a[at] is None:
            out[k], out[at] = b[k], b[at]
    out["max_ulp_lo"] = max(a["max_ulp_lo"], b["max_ulp_lo"])
    out["max_ref_width_star"] = max(a["max_ref_width_star"], b["max_ref_width_star"])
    out["hist_ulp"] = [p + q for p, q in zip(a["hist_ulp"], b["hist_ulp"])]
    return out


def scan_f32(fn: str, start: int, stop: int, kernel=None, chunk: int = 1 << 16, C=None) -> dict:
    """The kernel against the proved reference on every finite binary32 input whose bit pattern lies in
    [start, stop). `kernel` (default: the host's numpy float32 ufunc) takes a contiguous float32 array and returns
    float32 -- a planted kernel replaces it in the gate. Returns the slice statistics (`merge` combines slices)."""
    if fn not in F32_FUNCTIONS:
        raise Refusal("unknown-function", fn)
    if not 0 <= start <= stop <= 1 << 32:
        raise Refusal("bad-range", f"[{start}, {stop})")
    kernel = KERNELS[fn] if kernel is None else kernel
    ref = REFS[fn]
    C = constants() if C is None else C
    st = _empty_stats()
    for s in range(start, stop, chunk):
        bits = np.arange(s, min(s + chunk, stop), dtype=np.uint64).astype(np.uint32)
        x32 = bits.view(np.float32)
        fin = np.isfinite(x32)
        st["patterns"] += int(bits.size)
        x32 = np.ascontiguousarray(x32[fin])
        if x32.size == 0:
            continue
        b = bits[fin]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            y32 = np.asarray(kernel(x32), np.float32)
        x, y = x32.astype(np.float64), y32.astype(np.float64)
        lo, hi = ref(x, C)
        st["finite"] += int(x.size)
        if fn == "exp32":
            over = lo > FLT_MAX
            strad = (lo <= FLT_MAX) & (hi > FLT_MAX)
            dom = hi <= FLT_MAX
            ok_ovf = np.where(lo >= F32_OVF_MID, y == np.inf, np.where(hi < F32_OVF_MID, y == FLT_MAX,
                                                                       (y == np.inf) | (y == FLT_MAX)))
            st["overflow"] += int(over.sum())
            st["overflow_bad"] += int((over & ~ok_ovf).sum()) + int((strad & ~((y == FLT_MAX) | (y == np.inf)) &
                                                                      ~(y <= FLT_MAX)).sum())
            st["straddle"] += int(strad.sum())
            dom = dom | (strad & np.isfinite(y))
            hi = np.where(strad, FLT_MAX, hi)            # a straddle with a finite native value: the domain's part
        else:
            dom = np.ones(x.shape, bool)
        if not dom.any():
            continue
        y, lo, hi, b = y[dom], lo[dom], hi[dom], b[dom]
        st["domain"] += int(y.size)
        star_hi, star_lo, ulp_hi, ulp_lo, cr = measure(y, lo, hi)
        for k, at, v in (("max_star_hi", "at_star_hi", star_hi), ("max_star_lo", "at_star_lo", star_lo),
                         ("max_ulp_hi", "at_ulp_hi", ulp_hi)):
            i = int(np.argmax(v))
            if v[i] > st[k] or st[at] is None:
                st[k], st[at] = float(v[i]), int(b[i])
        st["max_ulp_lo"] = max(st["max_ulp_lo"], float(ulp_lo.max()))
        st["cr"] += int((cr == 1).sum())
        st["not_cr"] += int((cr == 0).sum())
        st["undecided"] += int((cr == -1).sum())
        with np.errstate(over="ignore", invalid="ignore"):
            fmin = np.where((lo > 0) | (hi < 0), np.minimum(np.abs(lo), np.abs(hi)), 0.0)
            w = _up(_up(hi - lo) / _dn(_dn(ULP32_REL * fmin) + ETA32))
        st["max_ref_width_star"] = max(st["max_ref_width_star"], float(w.max()))
        h, _ = np.histogram(ulp_hi, bins=np.array(HIST_EDGES))
        st["hist_ulp"] = [p + int(q) for p, q in zip(st["hist_ulp"], h)]
    return st


def bits_to_f32(b) -> float:
    return float(np.array([b], np.uint32).view(np.float32)[0])


# ======================================================================================================================
#  THE RECORDED RUN (all 2^32 patterns; not a gate cell)
# ======================================================================================================================

def _scan_task(args):
    fn, s, e = args
    return scan_f32(fn, s, e)


def _sha(path) -> str:
    import hashlib
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def exhaustive_f32(fns=F32_FUNCTIONS, workers: int = 24, block: int = 1 << 24, out: str | None = None) -> dict:
    """The recorded run: `scan_f32` over every bit pattern of each function, in `block`-sized tasks over ONE process
    pool (every worker imports this module once, at the start). Returns {fn: record} and, with `out` (a directory),
    writes `EXHAUSTIVE_<fn>.json`: the merged statistics, the host fingerprint, the sources' sha256, the wall time."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    here = os.path.dirname(os.path.abspath(__file__))
    src = {f: _sha(os.path.join(here, f)) for f in ("native_premises.py", "composer.py", "native_bounds.py")}
    tasks = [(fn, s, min(s + block, 1 << 32)) for fn in fns for s in range(0, 1 << 32, block)]
    st = {fn: _empty_stats() for fn in fns}
    t0, done = time.time(), {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for (fn, _, _), r in zip(tasks, ex.map(_scan_task, tasks)):
            st[fn] = merge(st[fn], r)
            done[fn] = round(time.time() - t0, 1)
    recs = {}
    for fn in fns:
        s = st[fn]
        recs[fn] = {"function": fn, "kernel": f"numpy.{'exp' if fn == 'exp32' else 'tanh'} on contiguous float32",
                    "stats": s, "host": host_fingerprint(), "sources_sha256": src, "seconds_at_done": done[fn],
                    "at_star_hi_x": None if s["at_star_hi"] is None else bits_to_f32(s["at_star_hi"]),
                    "at_ulp_hi_x": None if s["at_ulp_hi"] is None else bits_to_f32(s["at_ulp_hi"]),
                    "date": time.strftime("%Y-%m-%d")}
        if out:
            with open(os.path.join(out, f"EXHAUSTIVE_{fn}.json"), "w") as fh:
                json.dump(recs[fn], fh, indent=1)
    return recs


# ======================================================================================================================
#  THE VERDICTS AND THE DISCHARGED CLASS
# ======================================================================================================================

# The recorded run of 2026-10-31 (`exhaustive_f32`, 24 workers, 481.5 s for exp32 and 921.2 s to the end of tanh32),
# its records as `exhaustive_f32` wrote them (EXHAUSTIVE_exp32.json sha256 3417d73e...73f8, EXHAUSTIVE_tanh32.json
# 3c1c7a80...92e9; the page RECOVERED_COMPUTATION_PREMISES.md); `sources_sha256` names the module bytes that ran.
RECORDED_F32: dict = {'exp32': {'function': 'exp32',
               'kernel': 'numpy.exp on contiguous float32',
               'stats': {'patterns': 4294967296,
                         'finite': 4278190080,
                         'domain': 3258020376,
                         'overflow': 1020169704,
                         'overflow_bad': 0,
                         'straddle': 0,
                         'max_star_hi': 0.8918806271363209,
                         'at_star_hi': 3262651959,
                         'max_star_lo': 0.8918806219055806,
                         'at_star_lo': 3262651959,
                         'max_ulp_hi': 2.540761314332486,
                         'at_ulp_hi': 3262651959,
                         'max_ulp_lo': 2.540761299431323,
                         'cr': 3048234787,
                         'not_cr': 209785587,
                         'undecided': 2,
                         'max_ref_width_star': 5.660362994382451e-09,
                         'hist_ulp': [3048234787, 166666195, 40259486, 2834869, 25039, 0, 0]},
               'host': {'key': {'numpy': '2.4.0',
                                'simd_baseline': ['X86_V2'],
                                'simd_dispatch_found': ['X86_V3'],
                                'system': 'Windows',
                                'machine': 'AMD64'},
                        'processor': 'AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD',
                        'python': '3.14.2',
                        'release': '11 10.0.26300'},
               'sources_sha256': {'native_premises.py': '00cb8938923b1c8481a6d0f4feddd9f761c622382f65a4b561d777b464034a9f',
                                  'composer.py': 'd2a9c5a859c4018b3bbdb5066dc2967ab700aaf8706266f59aad076388f1d3ea',
                                  'native_bounds.py': 'a1e475bdc385523ed2e8a8be6a202ff5a9abe8ffc1e48bded65531a7d8962326'},
               'seconds_at_done': 481.5,
               'at_star_hi_x': -62.02950668334961,
               'at_ulp_hi_x': -62.02950668334961,
               'date': '2026-10-31'},
     'tanh32': {'function': 'tanh32',
                'kernel': 'numpy.tanh on contiguous float32',
                'stats': {'patterns': 4294967296,
                          'finite': 4278190080,
                          'domain': 4278190080,
                          'overflow': 0,
                          'overflow_bad': 0,
                          'straddle': 0,
                          'max_star_hi': 0.45686722945511193,
                          'at_star_hi': 1057796738,
                          'max_star_lo': 0.45686722107688477,
                          'at_star_lo': 1057796738,
                          'max_ulp_hi': 1.3735997714102273,
                          'at_ulp_hi': 1057007363,
                          'max_ulp_lo': 1.373599741607904,
                          'cr': 4214872424,
                          'not_cr': 63317654,
                          'undecided': 2,
                          'max_ref_width_star': 3.870530738455786e-08,
                          'hist_ulp': [4214872424, 62782816, 534840, 0, 0, 0, 0]},
                'host': {'key': {'numpy': '2.4.0',
                                 'simd_baseline': ['X86_V2'],
                                 'simd_dispatch_found': ['X86_V3'],
                                 'system': 'Windows',
                                 'machine': 'AMD64'},
                         'processor': 'AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD',
                         'python': '3.14.2',
                         'release': '11 10.0.26300'},
                'sources_sha256': {'native_premises.py': '00cb8938923b1c8481a6d0f4feddd9f761c622382f65a4b561d777b464034a9f',
                                   'composer.py': 'd2a9c5a859c4018b3bbdb5066dc2967ab700aaf8706266f59aad076388f1d3ea',
                                   'native_bounds.py': 'a1e475bdc385523ed2e8a8be6a202ff5a9abe8ffc1e48bded65531a7d8962326'},
                'seconds_at_done': 921.2,
                'at_star_hi_x': 0.5495988130569458,
                'at_ulp_hi_x': 0.5025483965873718,
                'date': '2026-10-31'}}


def scan_verdict(fn: str, st: dict, budget: int = 4, patterns: int = 1 << 32, host_key: dict | None = None,
                 theorem: str | None = None) -> Verdict:
    """The decisive check of a scan: every pattern of the range scanned (`patterns`; the full domain 2^32, of which
    2^32 - 2^24 finite), its maximum (the bracket's UPPER end) within `budget` ulp32*, IEEE overflow above exp's domain,
    the references' constants verified, and -- with `host_key` -- the scan measured on this host."""
    taken, failed = constants_ledger()
    em = {"patterns_scanned": Fraction(st["patterns"]), "finite_inputs_scanned": Fraction(st["finite"]),
          "domain_inputs": Fraction(st["domain"]), "max_ulps32_star": Fraction(st["max_star_hi"]),
          "max_ulps32_star_lower": Fraction(st["max_star_lo"]), "max_ulps32": Fraction(st["max_ulp_hi"]),
          "max_ulps32_lower": Fraction(st["max_ulp_lo"]), "budget_ulps32_star": Fraction(budget),
          "overflow_inputs": Fraction(st["overflow"]), "overflow_bad": Fraction(st["overflow_bad"]),
          "not_correctly_rounded": Fraction(st["not_cr"]), "rounding_undecided": Fraction(st["undecided"]),
          "reference_width_ulps32_star": Fraction(st["max_ref_width_star"]),
          "reference_constants_failed": Fraction(failed)}
    claims = [("every pattern of the range scanned", "patterns_scanned", "==", patterns),
              ("the maximum error within the budget", "max_ulps32_star", "<=", budget),
              ("IEEE overflow above exp's domain", "overflow_bad", "==", 0),
              ("the reference resolves the maximum", "reference_width_ulps32_star", "<=", Fraction(1, 1 << 20)),
              ("the references' constants hold", "reference_constants_failed", "==", 0)]
    if patterns == 1 << 32:
        claims.append(("every finite binary32 input", "finite_inputs_scanned", "==", FINITE_F32))
    if host_key is not None:
        em["host_key_matches"] = Fraction(int(host_matches(host_key)))
        claims.append(("measured on this host", "host_key_matches", "==", 1))
    th = theorem or f"(C3) {fn} within {budget} ulp32* of the real function on {patterns} binary32 patterns"
    return decide("exhaustive-premise-check", th, em, claims,
                  "a check of every input against a proved float64 enclosure (A1 only); about this host's kernel")


def f32_verdict(rec: dict, budget: int = 4) -> Verdict:
    """The recorded exhaustive run of one function as a verdict about THIS host's kernel."""
    return scan_verdict(rec["function"], rec["stats"], budget, 1 << 32, rec["host"]["key"],
                        f"(C3) {rec['function']} within {budget} ulp32* of the real function on every finite binary32 "
                        f"input ({rec['kernel']})")


def discharge_record(rec: dict) -> str:
    st, key = rec["stats"], rec["host"]["key"]
    return (f"exhaustive: all {st['finite']} finite binary32 inputs, numpy {key['numpy']} "
            f"{'/'.join(key['simd_dispatch_found']) or 'baseline'} {key['system']} {key['machine']}; max "
            f"{st['max_star_hi']:.6f} ulp32* = {st['max_ulp_hi']:.6f} ulp32, scan {rec['date']}")


def discharged_f32(budget: int = 4, records: dict | None = None):
    """N32 with each (C3) premise DISCHARGED where its recorded exhaustive run's verdict holds on this host (the same
    numpy, dispatch target, OS and machine), and ASSUMED otherwise. Returns (class, {fn: verdict or None})."""
    records = RECORDED_F32 if records is None else records
    ps, vs = {}, {}
    for fn in F32_FUNCTIONS:
        rec = records.get(fn)
        v = f32_verdict(rec, budget) if rec else None
        vs[fn] = v
        ps[fn] = (NB.Ulp32Premise(fn, budget, "discharged", discharge_record(rec)) if v is not None and v.holds
                  else NB.Ulp32Premise(fn, budget))
    return NB.NativeF32(ps["exp32"], ps["tanh32"]), vs


# ======================================================================================================================
#  SUMMATION TREES: THE CHECKER'S OWN ORDER (A1 only), AND THE EXECUTED PRODUCT AGAINST THE ORDER-FREE BOUND
# ======================================================================================================================

def seq_sum(a, axis: int = -1):
    """(s, e): s = the sum along `axis` in index order (one IEEE addition per term, A1), e >= |s - exact| =
    gamma_(n-1) sum |a| (a sum of n stored values: n - 1 roundings, no eta), every bound rounded up."""
    a = np.moveaxis(np.asarray(a, np.float64), axis, -1)
    n = a.shape[-1]
    s, t = np.zeros(a.shape[:-1]), np.zeros(a.shape[:-1])
    for i in range(n):
        s += a[..., i]
        t += np.abs(a[..., i])
    if n <= 1:
        return s, np.zeros_like(s)
    g, inv, _, _ = CP._g(n - 1)
    return s, _up(g * _up(t * inv))


def _seq_rows(A, B, signed: bool, threads: int | None = None):
    """The i-order accumulation of A B (signed) and of |A| |B| (always), row block by row block: every entry is the
    same sequence of IEEE operations whatever the blocking, so the blocks run in threads (numpy releases the GIL in
    its elementwise loops) and the result is identical to one sequential pass."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    n, m = A.shape[-1], B.shape[1]
    A2 = A.reshape(-1, n)
    rows = A2.shape[0]
    P = np.zeros((rows, m)) if signed else None
    S = np.zeros((rows, m))
    aB = np.abs(B)
    r = max(1, 40000 // max(m, 1))                                 # a block's accumulators stay in cache

    def work(r0):
        a = np.ascontiguousarray(A2[r0:r0 + r].T)
        aa = np.abs(a)
        t = np.empty((a.shape[1], m))
        s = S[r0:r0 + r]
        p = P[r0:r0 + r] if signed else None
        for i in range(n):
            if signed:
                np.multiply(a[i][:, None], B[i], out=t)
                p += t
            np.multiply(aa[i][:, None], aB[i], out=t)
            s += t

    k = threads or min(4, os.cpu_count() or 1)                     # the per-call overhead holds the GIL
    with ThreadPoolExecutor(max_workers=k) as ex:
        list(ex.map(work, range(0, rows, r)))
    shape = A.shape[:-1] + (m,)
    return (P.reshape(shape) if signed else None), S.reshape(shape), n


def seq_matmul(A, B, threads: int | None = None):
    """(P, E): P = sum_i A[..., i] B[i] accumulated in i order (one IEEE product and one IEEE sum per term, A1) and
    E >= |P - A B| entrywise: gamma_n S + n eta, S >= sum_i |A_i B_i| (`dot_contact`'s bound for this one tree)."""
    P, S, n = _seq_rows(A, B, True, threads)
    g, inv, _, ne = CP._g(max(n, 1))
    S = _up(_up(S + ne) * inv)
    return P, _up(_up(g * S) + ne)


def seq_matmul_upper(V, W, threads: int | None = None):
    """An upper bound of the exact V W for V, W >= 0 (i order, A1): `affine._mm` without BLAS."""
    _, S, n = _seq_rows(V, W, False, threads)
    _, inv, _, ne = CP._g(max(n, 1))
    return _up(_up(S + ne) * inv)


_SPLIT = 134217729.0          # 2^27 + 1: Veltkamp's split of a binary64 into two halves of at most 26 bits
_TINY = 2.0 ** -485           # |a|, |b| >= this: e_a + e_b >= -970, so Dekker's product is error-free
_HUGE = 2.0 ** 995            # |a| below this: the split's (2^27 + 1) a cannot overflow


def _split(a):
    c = _SPLIT * a
    h = c - (c - a)
    return h, a - h


def _two_sum(a, b):
    """Knuth's TwoSum: a + b = t + e exactly (RN binary64, every finite pair without overflow)."""
    t = a + b
    bb = t - a
    return t, (a - (t - bb)) + (b - bb)


def _ef_product(A, B):
    """(s, c, d) with |A B - (s + c)| <= d entrywise (A B the EXACT product), by error-free transformations: Dekker's
    x + y = a b (Veltkamp halves; exact for every pair with |a|, |b| in [2^-485, 2^995)), TwoSum s + x = t + e, so
    A B = s + sum_i (e_i + y_i) exactly; the compensation c is summed in RN, each addition off by at most u |its
    result|, R >= the sum of those results (rounded up), d = u R rounded up."""
    p, n = A.shape
    m = B.shape[1]
    s, c, R = np.zeros((p, m)), np.zeros((p, m)), np.zeros((p, m))
    for i in range(n):
        a, b = A[:, i:i + 1], B[i][None, :]
        ah, al = _split(a)
        bh, bl = _split(b)
        x = a * b
        y = al * bl - (((x - ah * bh) - al * bh) - ah * bl)
        s, e = _two_sum(s, x)
        c = c + e
        R = _up0(R + np.abs(c))
        c = c + y
        R = _up0(R + np.abs(c))
    return s, c, _umul(R)


def _up0(v):
    """Upward rounding of a SUM of nonnegative terms: an exact zero stays zero (an addition is exact at 0)."""
    return np.where(v == 0, 0.0, _up(v))


def _umul(v):
    """An upper bound of u v for v >= 0 (zero at v = 0, where the product is exact)."""
    return np.where(v == 0, 0.0, _up(NB.float_up(NB.U) * v))


def _distance_upper(P, s, c, d):
    """An upper bound of |P - X| for every X with |X - (s + c)| <= d: P - s = t + e exactly (TwoSum), w = fl(e - c),
    z = fl(t + w); |P - (s + c)| <= |z| + u |z| + u |w| (two RN additions, each off by u |its result|)."""
    t, e = _two_sum(P, -s)
    w = e - c
    z = t + w
    az, aw = np.abs(z), np.abs(w)
    return _up0(_up0(_up0(az + _umul(az)) + _umul(aw)) + d)


def _ef_sum(X):
    """(s, c, d) with |sum_i X[..., i] - (s + c)| <= d: the TwoSum chain (exact) and its compensation's roundings."""
    s, c, R = np.zeros(X.shape[:-1]), np.zeros(X.shape[:-1]), np.zeros(X.shape[:-1])
    for i in range(X.shape[-1]):
        s, e = _two_sum(s, X[..., i])
        c = c + e
        R = _up0(R + np.abs(c))
    return s, c, _umul(R)


def audit_sum(x, s=None, axis: int = -1, theorem: str | None = None) -> Verdict:
    """(A2) for a sum of n STORED values (a layer norm's moments, a softmax row's sum): the executed s (default
    numpy's `np.add.reduce`, the reduction under `x.mean` and `x.sum`) within gamma_(n-1) sum |x| of the EXACT sum,
    entry by entry (n - 1 roundings and no eta: a sum of stored values is exact in the subnormal range) -- the bound
    `native_bounds` uses for these sums. The exact sum is bracketed by the TwoSum chain."""
    x = np.moveaxis(np.asarray(x, np.float64), axis, -1)
    s = np.add.reduce(x, axis=-1) if s is None else np.asarray(s, np.float64).reshape(x.shape[:-1])
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(s))):
        raise Refusal("nan-input", "a non-finite term or sum")
    n = x.shape[-1]
    if n <= 1:
        outside = int(np.sum(s != (x[..., 0] if n == 1 else 0.0)))
        ratio = 0.0
    else:
        lhs = _distance_upper(s, *_ef_sum(x))
        T = np.zeros(x.shape[:-1])
        for i in range(n):
            T += np.abs(x[..., i])
        _, _, inv1p, _ = CP._g(n - 1)
        rhs = np.maximum(0.0, _dn(NB.float_dn(NB.gamma(n - 1)) * np.maximum(0.0, _dn(T * inv1p))))
        outside = int(np.sum(lhs > rhs))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = float(np.max(np.where(lhs == 0, 0.0, lhs / rhs), initial=0.0))
    em = {"entries": Fraction(s.size), "entries_outside": Fraction(outside), "worst_error_over_bound": Fraction(ratio),
          "leaves": Fraction(n)}
    return decide("executed-membership-check",
                  theorem or "the executed sum within the order-free bound gamma_(n-1) sum|x| of the exact sum",
                  em, [("every entry inside the order-free bound", "entries_outside", "==", 0)],
                  "a check of the executed values (error-free reference, A1 only), not of the library's structure")


def audit_product(A, B, P=None, bias=None, theorem: str | None = None) -> Verdict:
    """(A2) / (C2) / (Z0) BY VALUES: the executed product P (default: `A @ B` here, the host's BLAS through numpy;
    with `bias`, `A @ B + bias`, the bias one more leaf) against the order-free bound of the EXACT product of its
    operands, entry by entry: |P - A B| <= gamma_n sum_i |a_i b_i| + n eta. The exact product is bracketed by
    `_ef_product` (pairs with a factor below 2^-485 go to an allowance, bounded above by `seq_matmul_upper`); the
    left side is bounded above and the right below, so a pass is a proof for these values and a fail a refutation up
    to the bracket (< 2^-100 of the bound). Emits the entries, the entries outside, and the worst error over bound."""
    A, B = np.atleast_2d(np.asarray(A, np.float64)), np.asarray(B, np.float64)
    vec = B.ndim == 1
    B = B[:, None] if vec else B
    if P is None:
        P = A @ B if bias is None else A @ B + np.asarray(bias, np.float64)
    P = np.asarray(P, np.float64).reshape(A.shape[0], B.shape[1])
    if bias is not None:
        A = np.concatenate([A, np.ones((A.shape[0], 1))], axis=1)
        B = np.concatenate([B, np.asarray(bias, np.float64).reshape(1, -1)], axis=0)
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B)) and np.all(np.isfinite(P))):
        raise Refusal("nan-input", "a non-finite operand or result")
    n = A.shape[1]
    ma, mb = float(np.abs(A).max(initial=0.0)), float(np.abs(B).max(initial=0.0))
    if ma >= _HUGE or mb >= _HUGE or ma * mb * n >= 2.0 ** 1000:
        raise Refusal("audit-range", "operands too large for the error-free split")
    At = np.where((A != 0) & (np.abs(A) < _TINY), A, 0.0)
    Bt = np.where((B != 0) & (np.abs(B) < _TINY), B, 0.0)
    As, Bs = A - At, B - Bt
    allow = (_up(seq_matmul_upper(np.abs(At), np.abs(B)) + seq_matmul_upper(np.abs(As), np.abs(Bt)))
             if (At.any() or Bt.any()) else 0.0)
    lhs = _up(_distance_upper(P, *_ef_product(As, Bs)) + allow)
    S, t = np.zeros_like(P), np.empty_like(P)
    aA, aB = np.abs(A), np.abs(B)
    for i in range(n):
        np.multiply(aA[:, i:i + 1], aB[i], out=t)
        S += t
    _, _, inv1p, _ = CP._g(n)
    eta_n = NB.float_dn(n * NB.ETA)
    S_lo = np.maximum(0.0, _dn(_dn(S - NB.float_up(n * NB.ETA)) * inv1p))
    rhs = _dn(_dn(NB.float_dn(NB.gamma(n)) * S_lo) + eta_n)
    out = lhs > rhs
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = float(np.max(np.where(lhs == 0, 0.0, lhs / rhs), initial=0.0))
    em = {"entries": Fraction(P.size), "entries_outside": Fraction(int(out.sum())),
          "worst_error_over_bound": Fraction(ratio), "leaves": Fraction(n),
          "allowance_pairs": Fraction(int(np.count_nonzero(At)) + int(np.count_nonzero(Bt)))}
    return decide("executed-membership-check",
                  theorem or "the executed product within the order-free bound gamma_n sum|a b| + n eta of the exact "
                  "product, entry by entry", em, [("every entry inside the order-free bound", "entries_outside", "==", 0)],
                  "a check of the executed values (error-free reference, A1 only), not of the library's structure")


def _merge_audits(vs, theorem: str) -> Verdict:
    """Many per-reduction membership verdicts as one: the entries and the entries outside summed, the worst ratio."""
    em = {"reductions": Fraction(len(vs)), "entries": sum((v.emitted["entries"] for v in vs), Fraction(0)),
          "entries_outside": sum((v.emitted["entries_outside"] for v in vs), Fraction(0)),
          "worst_error_over_bound": max((v.emitted["worst_error_over_bound"] for v in vs), default=Fraction(0)),
          "failed_reductions": Fraction(sum(1 for v in vs if not v.holds))}
    return decide("executed-membership-check", theorem, em,
                  [("every reduction inside its order-free bound", "entries_outside", "==", 0),
                   ("inhabited", "reductions", ">", 0)],
                  "every reduction of the declared execution checked by its values (error-free references, A1 only)")


def audit_recon_gpt2(model, ids, workers: int = 1) -> dict:
    """THE GPT-2-FORM RECON'S MEMBERSHIP IN N, BY VALUES, AT ONE INPUT: `backends.gpt2.recon_forward`'s decision path
    re-executed with the SAME numpy expressions (the same kernels on the same operands), tied to it bit for bit at
    the logits and at every intermediate the audit reads, every reduction audited against the order-free bound
    `native_bounds`' proofs use (`audit_product` for each matmul, its bias a leaf; `audit_sum` for each layer norm's
    two moments and each softmax row's sum), and every transcendental call checked at its executed argument against
    the exact enclosures (np.exp at the softmax's finite arguments, np.tanh at the GELU's, x ** 3 at the GELU's
    cube). Refuses an erf-GELU config. Returns {"tie": bool, "reductions": Verdict, "exp" / "tanh" / "pow3":
    Verdict}: with all holding, the recon's execution at `ids` is a member of N by its values ((A2) and (A3) checked
    there; (A1) is `platform_check`, (A4) the source's constants)."""
    from ..atoms import attn_pattern, attn_scores_qk, ln_forward
    from ..backends.gpt2 import gelu_new, npd, recon_forward
    cfg = model.config
    if getattr(cfg, "activation_function", "gelu_new") == "gelu":
        raise Refusal("gelu-form", "the erf GELU (its kernel premise is not audited here)")
    ref_logits = recon_forward(model, list(ids))[0]
    L, NH, D = cfg.n_layer, cfg.n_head, cfg.n_embd
    DH, eps = D // NH, cfg.layer_norm_epsilon
    aud, args, tie = [], {"exp": [], "tanh": [], "pow3": []}, [True]

    def ln(x, g, b):
        s1 = np.add.reduce(x, axis=-1)
        aud.append(audit_sum(x, s1))
        mu = x.mean(-1, keepdims=True)
        q = (x - mu) ** 2
        s2 = np.add.reduce(q, axis=-1)
        aud.append(audit_sum(q, s2))
        tie[0] &= bool(np.array_equal(mu, (s1 / x.shape[-1])[:, None])
                       and np.array_equal(q.mean(-1, keepdims=True), (s2 / x.shape[-1])[:, None]))
        return ln_forward(x, g, b, eps)

    def lin(a, W, b=None):
        P = a @ W if b is None else a @ W + b
        aud.append(audit_product(a, W, P, bias=b))
        return P

    m = model
    wte, wpe, U = npd(m.transformer.wte.weight), npd(m.transformer.wpe.weight), npd(m.lm_head.weight)
    n = len(ids)
    x = wte[list(ids)] + wpe[np.arange(n)]
    for i in range(L):
        h_ = m.transformer.h[i]
        h = ln(x, npd(h_.ln_1.weight), npd(h_.ln_1.bias))
        qkv = lin(h, npd(h_.attn.c_attn.weight), npd(h_.attn.c_attn.bias))
        Q, K, V = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        z = np.zeros((n, D))
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            a = Q[:, sl] @ K[:, sl].T
            aud.append(audit_product(Q[:, sl], K[:, sl].T, a))
            sc = attn_scores_qk(Q[:, sl], K[:, sl], DH)
            tie[0] &= bool(np.array_equal(np.where(np.isfinite(sc), a / math.sqrt(DH), sc), sc))
            d = sc - np.nanmax(np.where(np.isfinite(sc), sc, -np.inf), axis=1, keepdims=True)
            args["exp"].append(d[np.isfinite(d)])
            e = np.exp(d)
            e[~np.isfinite(sc)] = 0.0
            aud.append(audit_sum(e, np.add.reduce(e, axis=1)))
            pat = attn_pattern(sc)
            tie[0] &= bool(np.array_equal(pat, e / e.sum(axis=1, keepdims=True)))
            z[:, sl] = lin(pat, V[:, sl])
        x = x + lin(z, npd(h_.attn.c_proj.weight), npd(h_.attn.c_proj.bias))
        pre = lin(ln(x, npd(h_.ln_2.weight), npd(h_.ln_2.bias)), npd(h_.mlp.c_fc.weight), npd(h_.mlp.c_fc.bias))
        args["pow3"].append(pre.ravel())
        args["tanh"].append((np.sqrt(2.0 / np.pi) * (pre + 0.044715 * pre ** 3)).ravel())
        x = x + lin(gelu_new(pre), npd(h_.mlp.c_proj.weight), npd(h_.mlp.c_proj.bias))
    logits = lin(ln(x, npd(m.transformer.ln_f.weight), npd(m.transformer.ln_f.bias)), U.T)
    tie[0] &= bool(np.array_equal(logits, ref_logits))
    out = {"tie": tie[0], "reductions": _merge_audits(aud, f"every reduction of the recon at {list(ids)} inside its "
                                                           "order-free bound")}
    for fn in ("exp", "tanh", "pow3"):
        xs = np.unique(np.concatenate(args[fn]))
        out[fn] = executed_arguments_check(fn, xs, native_values(fn, xs, "numpy"), kernel=f"numpy {fn} in the recon",
                                           workers=workers)
    return out


def audit_erf_neox(model, ids, workers: int = 1) -> Verdict:
    """(A3) FOR THE erf KERNEL AT THE EXECUTED ARGUMENTS of the GPT-NeoX recon at one input: `backends.neox.recon_neox`'s
    GELU pre-activations at every block, the argument t = pre / sqrt(2.0) as `neox.gelu` computes it, and the recon's
    erf there (`native_values("erf")`), every one against the exact erf enclosure (`executed_arguments_check`). A pass
    makes the recon's execution at `ids` a member of N at every erf call (the class's premise stays ASSUMED)."""
    from ..backends.neox import recon_neox
    internals = recon_neox(model, list(ids))[3]
    xs = np.unique(np.concatenate([(np.asarray(internals[i]["pre"], np.float64) / math.sqrt(2.0)).ravel()
                                   for i in sorted(internals)]))
    return executed_arguments_check("erf", xs, native_values("erf", xs), kernel="the NeoX recon's erf", workers=workers)


# ======================================================================================================================
#  THE FLOAT64 KERNELS: EVIDENCE, TYPED
# ======================================================================================================================

F64_FUNCTIONS = ("exp", "tanh", "pow3", "erf")
_NODE_EVAL = ("const fs=require('fs');const [fn,i,o]=process.argv.slice(1);const b=fs.readFileSync(i);"
              "const x=new Float64Array(b.buffer,b.byteOffset,b.byteLength/8);const y=new Float64Array(x.length);"
              "const f={exp:Math.exp,tanh:Math.tanh}[fn];for(let k=0;k<x.length;k++)y[k]=f(x[k]);"
              "fs.writeFileSync(o,Buffer.from(y.buffer));")


def native_values(fn: str, xs, source: str = "numpy"):
    """The native kernel's values at binary64 arguments: the recon's own float64 kernels as it calls them (`np.exp`,
    `np.tanh`, `x ** 3`, and the NeoX recon's `backends.neox.erf`), or Node's `Math.exp` / `Math.tanh` (the engine's,
    through a `node` subprocess)."""
    xs = np.ascontiguousarray(np.asarray(xs, np.float64))
    if source == "numpy":
        if fn == "erf":
            from ..backends.neox import erf
            return np.asarray(erf(xs), np.float64)
        with np.errstate(over="ignore", under="ignore"):
            return {"exp": np.exp, "tanh": np.tanh, "pow3": lambda v: v ** 3}[fn](xs)
    if source == "node":
        if fn not in ("exp", "tanh"):
            raise Refusal("unknown-function", f"node {fn}")
        import os
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            i, o = os.path.join(d, "x.f64"), os.path.join(d, "y.f64")
            xs.tofile(i)
            subprocess.run(["node", "-e", _NODE_EVAL, fn, i, o], check=True)
            return np.fromfile(o, np.float64)
    raise Refusal("unknown-source", source)


def _ulp64_of(m: Fraction) -> Fraction:
    if m == 0:
        return NB.ETA
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fraction(2) ** e > m:
        e -= 1
    return Fraction(2) ** (max(e, -1022) - 52)


def _evidence_task(args):
    """(worst ulp*, its argument, worst ulp64, samples checked, non-finite native values) on one chunk, exactly."""
    from verification_kernel.certificates.enclosures import erf_enclosure, exp_enclosure, tanh_enclosure
    fn, xs, ys = args
    worst, at, wulp, n, nonfinite = Fraction(0), None, Fraction(0), 0, 0
    for x, y in zip(xs, ys):
        if not math.isfinite(y):
            nonfinite += 1
            continue
        if fn == "pow3":
            lo = hi = Fraction(x) ** 3
        else:
            v = {"exp": exp_enclosure, "tanh": tanh_enclosure, "erf": erf_enclosure}[fn](Fraction(x), bits=80)
            lo, hi = v.emitted["lo"], v.emitted["hi"]
        err = max(abs(Fraction(y) - lo), abs(Fraction(y) - hi))
        fmin = min(abs(lo), abs(hi)) if (lo > 0 or hi < 0) else Fraction(0)
        r = err / (NB.ULP_REL * fmin + NB.ETA)
        n += 1
        wulp = max(wulp, err / _ulp64_of(fmin))
        if r > worst or at is None:
            worst, at = r, x
    return worst, at, wulp, n, nonfinite


def sample_evidence(fn: str, xs, ys, budget: int = 4, kernel: str = "", workers: int = 1) -> Verdict:
    """EVIDENCE for an (A3) / (B3) premise, never a proof: the native values ys at the binary64 arguments xs against
    the kernel's exact-rational enclosures (bits = 80), in ulp* = 2^-51|f| + 2^-1074 (the premise's unit) and in ulp64.
    A non-finite native value (exp past its overflow threshold) is counted, not measured. The verdict's kind says
    what it is: it can refute the premise at a sample, and a pass is a statement about the samples alone."""
    em = _exact_errors(fn, xs, ys, workers)
    em["budget_ulps_star"] = Fraction(budget)
    n = int(em["samples"])
    return decide("sampled-premise-evidence", f"(A3) {kernel or fn} within {budget} ulp* at {n} sampled arguments", em,
                  [("every sample within the budget", "max_ulps_star", "<=", budget), ("inhabited", "samples", ">", 0)],
                  "EVIDENCE, NOT A PROOF: a statement about the sampled arguments; the premise stays ASSUMED")


def _exact_errors(fn: str, xs, ys, workers: int = 1) -> dict:
    """The exact error of each native value against the kernel's exact enclosure, in ulp* and ulp64: the maxima, the
    argument of the ulp* maximum, the count, the non-finite native values (chunks over a process pool)."""
    xs, ys = [float(v) for v in np.ravel(xs)], [float(v) for v in np.ravel(ys)]
    k = max(1, workers)
    step = max(1, -(-len(xs) // (k * 8)))
    tasks = [(fn, xs[i:i + step], ys[i:i + step]) for i in range(0, len(xs), step)]
    if k > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=k) as ex:
            res = list(ex.map(_evidence_task, tasks))
    else:
        res = [_evidence_task(t) for t in tasks]
    worst, at, wulp, n, nf = Fraction(0), None, Fraction(0), 0, 0
    for w, a, u, m, f in res:
        if a is not None and (w > worst or at is None):
            worst, at = w, a
        wulp, n, nf = max(wulp, u), n + m, nf + f
    return {"samples": Fraction(n), "nonfinite_native": Fraction(nf), "max_ulps_star": worst, "max_ulps64": wulp,
            "at": Fraction(at) if at is not None else Fraction(0)}


def executed_arguments_check(fn: str, xs, ys, budget: int = 4, kernel: str = "", workers: int = 1) -> Verdict:
    """(A3) / (B3) AT THE EXECUTED ARGUMENTS: the native values ys at EVERY argument a declared finite set of native
    executions computed (the caller's binding: xs is that set, ys the kernel's values there) against the exact
    enclosures. A pass makes each of those executions a member of its class at every kernel call -- the premise for
    the class stays ASSUMED, the executions' membership is checked. Kind `executed-membership-check`."""
    em = _exact_errors(fn, xs, ys, workers)
    em["budget_ulps_star"] = Fraction(budget)
    n = int(em["samples"])
    return decide("executed-membership-check", f"{kernel or fn} within {budget} ulp* at all {n} executed arguments", em,
                  [("every executed argument within the budget", "max_ulps_star", "<=", budget),
                   ("no non-finite native value", "nonfinite_native", "==", 0), ("inhabited", "samples", ">", 0)],
                  "a check of every executed kernel call against exact enclosures; about the declared executions only")


def default_samples(fn: str, n: int, seed: int = 0):
    """The declared argument design: the ranges the certificates' kernels see (softmax d <= 0 and the G_NR exponent
    for exp, the GELU's tanh argument, the GELU's cube, the erf GELU's x / sqrt 2), log-uniform magnitudes across
    binades, and binade edges."""
    rng = np.random.default_rng(seed)
    q = n // 4
    edges = np.array([s * np.nextafter(2.0 ** e, d) for e in range(-30, 9) for s in (1, -1) for d in (0, np.inf)])
    if fn == "exp":
        parts = [-rng.uniform(0, 40, q), -np.exp2(rng.uniform(-60, np.log2(745), q)), rng.uniform(-1, 1, q),
                 rng.uniform(-745, 709, n - 3 * q)]
    elif fn == "tanh":
        parts = [rng.uniform(-20, 20, q), rng.choice([-1, 1], q) * np.exp2(rng.uniform(-60, 4, q)),
                 rng.uniform(-1, 1, q), rng.uniform(-400, 400, n - 3 * q)]
    elif fn == "erf":                                   # the erf GELU's argument x / sqrt 2
        parts = [rng.uniform(-8, 8, q), rng.choice([-1, 1], q) * np.exp2(rng.uniform(-60, 3, q)),
                 rng.uniform(-1, 1, q), rng.uniform(-40, 40, n - 3 * q)]
    else:
        parts = [rng.uniform(-30, 30, q), rng.choice([-1, 1], q) * np.exp2(rng.uniform(-300, 300, q)),
                 rng.uniform(-1, 1, q), rng.uniform(-1e5, 1e5, n - 3 * q)]
    return np.concatenate(parts + [edges])


if __name__ == "__main__":
    import argparse
    import os
    ap = argparse.ArgumentParser(description="the recorded runs of the native premises")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--scan", action="store_true", help="the exhaustive binary32 scans")
    ap.add_argument("--fns", default=",".join(F32_FUNCTIONS))
    ap.add_argument("--evidence", type=int, default=0, help="float64 evidence: samples per kernel")
    a = ap.parse_args()
    if a.scan:
        for fn, rec in exhaustive_f32(tuple(a.fns.split(",")), a.workers, out=a.out).items():
            s = rec["stats"]
            print(fn, rec["seconds_at_done"], "s; finite", s["finite"], "domain", s["domain"], "max ulp32*",
                  s["max_star_hi"], "at", rec["at_star_hi_x"], "max ulp32", s["max_ulp_hi"], "at", rec["at_ulp_hi_x"],
                  flush=True)
    if a.evidence:
        out = {"host": host_fingerprint(), "date": time.strftime("%Y-%m-%d"), "samples_per_kernel": a.evidence}
        for src, fns in (("numpy", F64_FUNCTIONS), ("node", ("exp", "tanh"))):
            for fn in fns:
                xs = default_samples(fn, a.evidence, seed=7)
                t0 = time.time()
                v = sample_evidence(fn, xs, native_values(fn, xs, src), kernel=f"{src} {fn}", workers=a.workers)
                out[f"{src}:{fn}"] = {k: float(x) for k, x in v.emitted.items()} | {"holds": v.holds,
                                                                                     "seconds": round(time.time() - t0, 1)}
                print(src, fn, out[f"{src}:{fn}"], flush=True)
        with open(os.path.join(a.out, "EVIDENCE_f64.json"), "w") as fh:
            json.dump(out, fh, indent=1)
