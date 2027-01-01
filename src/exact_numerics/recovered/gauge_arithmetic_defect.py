"""Unified executable gauge-quotiented arithmetic defect, multi-prime CRT rank & quantization escape auditor.

Backed by Lean 4 theorems in:
    AtlasTheory.SelfReference.GaugeQuotientedArithmeticDefectAndUnifiedWalls
    AtlasTheory.SelfReference.DiophantineNeuralBridges
    AtlasTheory.SelfReference.PeriodicDeltaNetModularCoercivityAndAbcPolynomialWalls

Pure stdlib + NumPy, zero organism dependencies, -O safe.
"""

from fractions import Fraction
import math
import numpy as np


def chebyshev_translation_gauge(scores):
    """Exact optimal translation gauge c* = -(max + min)/2 across arbitrary finite vocabulary V.

    Returns exact intrinsic height (zmax - zmin)/2, optimal shift c*, shifted scores, and
    the removable DC-offset inflation ratio max|z| / intrinsic_height.
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Expected nonempty finite 1D score vector")
    zmax = float(np.max(arr))
    zmin = float(np.min(arr))
    intrinsic = 0.5 * (zmax - zmin)
    shift = -0.5 * (zmax + zmin)
    centered = arr + shift
    raw_max_abs = float(np.max(np.abs(arr)))
    inflation = (raw_max_abs / intrinsic) if intrinsic > 0.0 else (1.0 if raw_max_abs == 0.0 else math.inf)
    return {
        "zmax": zmax,
        "zmin": zmin,
        "optimal_shift": shift,
        "intrinsic_height": intrinsic,
        "centered_max_abs": float(np.max(np.abs(centered))),
        "raw_max_abs": raw_max_abs,
        "gauge_inflation_ratio": inflation,
        "centered": centered,
    }


def equilibrate_bilinear_pair(u, v):
    """Diagonal-gauge equilibration separating removable gauge slack from irreducible Higham cancellation.

    For any nonzero diagonal gauge s, exact dot = sum(u_i v_i) and Higham budget = sum(|u_i v_i|)
    are identically invariant. Setting s_i = sqrt(|v_i| / |u_i|) on active coordinates attains
    exact equality ||S u||_2 * ||S^-1 v||_2 == (||S u||_2^2 + ||S^-1 v||_2^2) / 2 == sum(|u_i v_i|).
    """
    ua = np.asarray(u, dtype=np.float64)
    va = np.asarray(v, dtype=np.float64)
    if ua.ndim != 1 or ua.shape != va.shape or ua.size == 0:
        raise ValueError("Expected matching nonempty 1D vectors u and v")
    exact_dot = float(np.dot(ua, va))
    higham_l1 = float(np.sum(np.abs(ua * va)))
    raw_norm_prod = float(np.linalg.norm(ua) * np.linalg.norm(va))
    raw_amgm = 0.5 * float(np.dot(ua, ua) + np.dot(va, va))

    s = np.ones_like(ua)
    active = (ua != 0.0) & (va != 0.0)
    s[active] = np.sqrt(np.abs(va[active]) / np.abs(ua[active]))
    u_eq = s * ua
    v_eq = va / s
    eq_norm_prod = float(np.linalg.norm(u_eq) * np.linalg.norm(v_eq))
    eq_amgm = 0.5 * float(np.dot(u_eq, u_eq) + np.dot(v_eq, v_eq))
    removable_slack = (raw_norm_prod / higham_l1) if higham_l1 > 0.0 else 1.0
    irreducible_cancel = (higham_l1 / abs(exact_dot)) if exact_dot != 0.0 else (1.0 if higham_l1 == 0.0 else math.inf)
    return {
        "exact_dot": exact_dot,
        "higham_l1_budget": higham_l1,
        "raw_norm_product": raw_norm_prod,
        "raw_amgm_energy": raw_amgm,
        "equilibrated_scale": s,
        "equilibrated_norm_product": eq_norm_prod,
        "equilibrated_amgm_energy": eq_amgm,
        "removable_gauge_slack": removable_slack,
        "irreducible_cancellation_ratio": irreducible_cancel,
    }


def _is_prime(n):
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _next_odd_primes(start):
    cand = max(3, int(start) | 1)
    while True:
        if _is_prime(cand):
            yield cand
        cand += 2


def det_mod_prime(int_matrix, prime):
    """Exact determinant of an integer square matrix modulo a prime (pure integer Gaussian elimination)."""
    n = len(int_matrix)
    if n == 0:
        return 1 % prime
    work = [[int(x) % prime for x in row] for row in int_matrix]
    if any(len(row) != n for row in work):
        raise ValueError("Expected a square integer matrix")
    det = 1
    for col in range(n):
        pivot_row = None
        for r in range(col, n):
            if work[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            return 0
        if pivot_row != col:
            work[col], work[pivot_row] = work[pivot_row], work[col]
            det = (-det) % prime
        pivot = work[col][col]
        det = (det * pivot) % prime
        inv_p = pow(pivot, -1, prime)
        row_c = work[col]
        for r in range(col + 1, n):
            factor = (work[r][col] * inv_p) % prime
            if factor:
                row_r = work[r]
                for k in range(col + 1, n):
                    row_r[k] = (row_r[k] - factor * row_c[k]) % prime
                row_r[col] = 0
    return det


def int_matrix_row_l1_volume(int_matrix):
    """Exact integer product prod_i sum_j |N_{ij}| (factorial-free determinant ceiling)."""
    vol = 1
    for row in int_matrix:
        vol *= sum(abs(int(x)) for x in row)
    return vol


def exact_integer_rank_crt(int_matrix, *, start_prime=65537):
    """Two-sided exact CRT nonsingularity decision procedure for square integer matrices.

    Backed by `multi_prime_crt_det_ne_zero_iff`:
      - If ANY odd prime p yields det(N mod p) != 0, returns full_rank=True with witness prime p
        and exact factorial-free gauge-invariant coercivity floor 1 / prod_i ||N_i||_1.
      - If det(N mod p) == 0 for a prime set P whose product strictly exceeds prod_i ||N_i||_1,
        returns full_rank=False with an exact CRT proof of det(N) == 0.
    """
    n = len(int_matrix)
    if n == 0:
        raise ValueError("Expected nonempty square integer matrix")
    if any(len(row) != n for row in int_matrix):
        raise ValueError("Expected square integer matrix")
    vol = int_matrix_row_l1_volume(int_matrix)
    if vol == 0:
        return {
            "full_rank": False,
            "width": n,
            "row_l1_volume": 0,
            "primes_checked": [],
            "witness_prime": None,
            "witness_det_mod": 0,
            "gauge_invariant_defect_floor": Fraction(0),
            "reason": "zero row forces det(N) == 0",
        }
    checked = []
    prod_p = 1
    for p in _next_odd_primes(start_prime):
        d = det_mod_prime(int_matrix, p)
        checked.append(p)
        if d != 0:
            return {
                "full_rank": True,
                "width": n,
                "row_l1_volume": vol,
                "log2_row_l1_volume": math.log2(vol),
                "primes_checked": checked,
                "witness_prime": p,
                "witness_det_mod": d,
                "gauge_invariant_defect_floor": Fraction(1, vol),
            }
        prod_p *= p
        if prod_p > vol:
            return {
                "full_rank": False,
                "width": n,
                "row_l1_volume": vol,
                "log2_row_l1_volume": math.log2(vol),
                "primes_checked": checked,
                "prime_product": prod_p,
                "witness_prime": None,
                "witness_det_mod": 0,
                "gauge_invariant_defect_floor": Fraction(0),
                "reason": "prod(primes) > prod_i ||N_i||_1 and det == 0 mod every p",
            }


def ml_quantization_alphabet(kind):
    """Return exact positive finite rational values for standard ML quantization formats."""
    if kind == "INT4_pos":
        return tuple(Fraction(i) for i in range(1, 8))
    if kind == "FP4_E2M1_pos":
        return (Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2),
                Fraction(3), Fraction(4), Fraction(6))
    if kind == "FP8_E4M3_pos":
        vals = []
        for e in range(16):
            for m in range(8):
                if (e == 0 and m == 0) or (e == 15 and m == 7):
                    continue
                v = Fraction(m, 8) * Fraction(1, 64) if e == 0 else Fraction(8 + m, 8) * (Fraction(2) ** (e - 7))
                vals.append(v)
        return tuple(sorted(set(vals)))
    raise ValueError(f"Unknown ML quantization alphabet: {kind!r}")


def audit_quantization_alphabet_escape(alphabet):
    """Exact sum-product out-of-alphabet escape counts for a finite rational quantization set A."""
    a_set = {Fraction(x) for x in alphabet}
    if not a_set:
        raise ValueError("Alphabet must be nonempty")
    sums = {x + y for x in a_set for y in a_set}
    prods = {x * y for x in a_set for y in a_set}
    add_escape = len(sums - a_set)
    mul_escape = len(prods - a_set)
    n = len(a_set)
    return {
        "alphabet_size": n,
        "sumset_size": len(sums),
        "prodset_size": len(prods),
        "add_escape_count": add_escape,
        "mul_escape_count": mul_escape,
        "add_escape_fraction": Fraction(add_escape, len(sums)),
        "mul_escape_fraction": Fraction(mul_escape, len(prods)),
        "max_expansion_ratio": Fraction(max(len(sums), len(prods)), n),
    }


def certify_contractive_lockin(y_inf, threshold, envelope_a, rho):
    """Exact finite lock-in step T* where |y(t) - y_inf| <= A * rho^t < |y_inf - threshold|."""
    y_inf = float(y_inf)
    threshold = float(threshold)
    envelope_a = float(envelope_a)
    rho = float(rho)
    if envelope_a < 0.0 or not (0.0 <= rho < 1.0):
        raise ValueError("Need envelope_a >= 0 and 0 <= rho < 1")
    gap = abs(y_inf - threshold)
    if gap == 0.0:
        return None
    if envelope_a == 0.0 or envelope_a < gap:
        t_star = 0
    elif rho == 0.0:
        t_star = 1
    else:
        # Need A * rho^t < gap  <=>  t > log(gap / A) / log(rho)
        t_star = int(math.floor(math.log(gap / envelope_a) / math.log(rho))) + 1
        while t_star > 0 and envelope_a * (rho ** (t_star - 1)) < gap:
            t_star -= 1
        while not (envelope_a * (rho ** t_star) < gap):
            t_star += 1
    return {
        "steady_state_side": "above" if y_inf > threshold else "below",
        "steady_state_gap": gap,
        "lockin_step": t_star,
        "envelope_at_lockin": envelope_a * (rho ** t_star),
    }
