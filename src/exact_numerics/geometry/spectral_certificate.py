"""Certified spectral norms, Neumann right-inverse realization, margin closure, and GELU tail enclosures.

Lifted 2026-11-28 (Phoenix D3, Cluster C2) from the retired GPT-2 MLP10
transcoder contract modules into a general, transcoder-free geometry owner.
All bounds pay outward binary64 rounding and SVD/inverse residuals explicitly.
"""
from fractions import Fraction as Q
import hashlib
import math

import numpy as np

from ..construct import native_roundoff as N, rational_enclosure as E

EPS = 1e-5
UROUND = 2.0 ** -53
SQRT_EPS_LOWER = math.nextafter(math.sqrt(EPS), -math.inf)


class Refusal(ValueError):
    pass


def need(condition, reason):
    if not condition:
        raise Refusal(reason)


def array(value, ndim, name):
    result = np.asarray(value, dtype=np.float64)
    need(result.ndim == ndim and result.size > 0 and np.isfinite(result).all(),
         f"Finite {ndim}-dimensional {name} required")
    return result


def upward(value):
    need(math.isfinite(float(value)) and value >= 0, "Finite nonnegative bound")
    return math.nextafter(float(value), math.inf)


def add(*values):
    result = 0.0
    for value in values:
        result = upward(result + value)
    return result


def mul(*values):
    result = 1.0
    for value in values:
        result = upward(result * value)
    return result


def gamma(n):
    need(type(n) is int and 0 < n < 2 ** 50, "Supported operation count")
    return upward(n * UROUND / (1.0 - n * UROUND))


def upper(x):
    a = np.asarray(x, dtype=float)
    need(np.isfinite(a).all() and np.all(a >= 0), "Finite nonnegative bound required")
    return np.nextafter(a * (1 + 16 * UROUND), math.inf)


def positive_sum(a, axis=None):
    a = np.asarray(a, dtype=float)
    need(np.isfinite(a).all() and np.all(a >= 0), "Positive bound sum")
    n = a.size if axis is None else a.shape[axis]
    return upper(np.sum(a, axis=axis) / (1 - gamma(max(1, n + 2))))


def norm_upper(a):
    a = np.asarray(a, dtype=float)
    return float(upper(np.sqrt(float(positive_sum(upper(a * a)))) / (1 - UROUND)))


def positive_dot(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    need(np.all(a >= 0) and np.all(b >= 0), "Positive matrix bound")
    n = a.shape[-1]
    return upper((a @ b) / (1 - gamma(2 * n + 4)))


def dense_error(magnitudes, errors, weight, bias):
    """Vectorized form of the owned native_roundoff.dense inequality."""
    w = np.abs(np.asarray(weight, dtype=float))
    bias = np.abs(bias)
    mags = upper(positive_dot(np.asarray(magnitudes), w) + bias)
    incoming = positive_dot(np.asarray(errors), w)
    error = upper(incoming + gamma(2 * w.shape[0] + 2) * upper(mags + incoming) + 1e-290)
    return mags, error


def certified_spectral(a):
    """SVD operator-norm upper bound with reconstruction and orthogonality residuals paid."""
    a = array(a, 2, "spectral matrix")
    m, n = a.shape
    left, values, right = np.linalg.svd(a, full_matrices=False)
    k = len(values)
    scaled = left * values
    rebuilt = scaled @ right
    mag = positive_dot(upper(np.abs(left) * values), np.abs(right))
    reconstruction = norm_upper(a - rebuilt) + gamma(2 * k + 8) * norm_upper(mag) + gamma(4) * norm_upper(a)
    eye = np.eye(k)
    el = norm_upper(left.T @ left - eye) + gamma(2 * m + 8) * norm_upper(positive_dot(abs(left.T), abs(left)))
    er = norm_upper(right @ right.T - eye) + gamma(2 * n + 8) * norm_upper(positive_dot(abs(right), abs(right.T)))
    bound = add(mul(float(values[0]), float(upper(math.sqrt(1 + el))), float(upper(math.sqrt(1 + er)))), reconstruction)
    return {
        "upper": bound,
        "largest_computed_singular": float(values[0]),
        "reconstruction_upper": reconstruction,
        "left_orthogonality_upper": el,
        "right_orthogonality_upper": er,
        "shape": [m, n],
    }


def sigma_exact(row):
    row = tuple(Q(float(x)) for x in row)
    mean = sum(row) / len(row)
    return E.Interval.point(sum((x - mean) ** 2 for x in row) / len(row) + Q(EPS)).sqrt()


def centered(row):
    row = np.asarray(row, dtype=float)
    return row - row.mean(-1, keepdims=True)


def center_contact(row):
    row = np.asarray(row, dtype=float)
    return mul(math.sqrt(row.shape[-1]), gamma(row.shape[-1] + 4),
               add(1.0, float(np.max(abs(row)))))


def tail_radius(delta, sigma_m, sigma_f, win_norm, wout_norm, gain, width):
    need(delta >= 0 and all(math.isfinite(float(x)) and x > 0 for x in
         (sigma_m, sigma_f, win_norm, wout_norm, gain)), "Finite positive tail premises")
    root = math.nextafter(math.sqrt(width), -math.inf)
    sm = max(SQRT_EPS_LOWER, math.nextafter(sigma_m - math.nextafter(delta / root, math.inf), -math.inf))
    lm = mul(1.75, win_norm, wout_norm, gain, math.nextafter(1 / sm, math.inf))
    radius = mul(add(1, lm), delta)
    sf = max(SQRT_EPS_LOWER, math.nextafter(sigma_f - math.nextafter(radius / root, math.inf), -math.inf))
    return {
        "input_radius": delta,
        "mlp_scale_lower": sm,
        "mlp_lipschitz_upper": lm,
        "final_residual_radius": radius,
        "final_scale_lower": sf,
        "normalized_radius": mul(radius, math.nextafter(1 / sf, math.inf)),
    }


def endpoint_radius(h, h0, tests, tests0, test_errors, test_errors0, wout_norm):
    """Anchored GELU Lipschitz enclosure; no changed nonlinear response."""
    dg = upper(abs(tests - tests0) + test_errors + test_errors0
               + UROUND * upper(abs(tests) + abs(tests0)) + 1e-290)
    response = mul(1.75, wout_norm, norm_upper(dg))
    joint = add(norm_upper(centered(h) - centered(h0)), center_contact(h), center_contact(h0))
    raw = add(norm_upper(h - h0), mul(gamma(4), norm_upper(abs(h) + abs(h0))))
    return {
        "centered": add(joint, response),
        "absolute": add(raw, response),
        "test_distance_upper": norm_upper(dg),
    }


def signed_tail_enclosure(h, h0, r0, g, g0, eg, eg0, er0, weight):
    """Finite signed Taylor enclosure with global curvature <= 3, not a fit."""
    c = 0.7978845608028654
    a = 0.044715
    t = np.tanh(c * (g0 + a * g0 * g0 * g0))
    derivative = 0.5 * (1 + t) + 0.5 * g0 * (1 - t * t) * c * (1 + 3 * a * g0 * g0)
    x = N.as_bound(float(abs(g0).max()))
    argument = N.as_bound(c) * (x + N.as_bound(a) * x * x * x)
    tb = N.Bound(1, argument.error + 4 * N.U + N.ETA)
    sb = (N.as_bound(1) + tb * tb).restrict(1)
    db = (N.as_bound(0.5) * (N.as_bound(1) + tb)
          + N.as_bound(0.5) * x * sb * N.as_bound(c) * (N.as_bound(1) + N.as_bound(3) * N.as_bound(a) * x * x))
    de = math.nextafter(float(db.error), math.inf)
    dg = g - g0
    edg = upper(eg + eg0 + UROUND * upper(abs(g) + abs(g0)) + 1e-290)
    dx = upper(abs(dg) + edg)
    remainder = upper(1.75 * edg + upper(3 * eg0 + de) * dx + 1.5 * upper(dx * dx))
    linear = derivative * dg
    le = upper(UROUND * upper(abs(derivative) * abs(dg)) + 1e-290)
    _, doterror = dense_error(abs(linear), le, weight, np.zeros(weight.shape[1]))
    message = linear @ weight
    dh = h - h0
    estimate = r0 + dh + message
    addition = upper(gamma(5) * upper(abs(r0) + abs(h) + abs(h0) + abs(message)) + 1e-290)
    error = upper(er0 + positive_dot(remainder, abs(weight)) + doterror + addition)
    sigma = sigma_exact(estimate)
    radius = norm_upper(error)
    displacement = math.nextafter(radius / math.nextafter(math.sqrt(len(h)), -math.inf), math.inf)
    return {
        "estimate": estimate,
        "errors": error,
        "scale_lower": max(SQRT_EPS_LOWER, math.nextafter(float(sigma.lower) - displacement, -math.inf)),
        "scale_upper": add(float(sigma.upper), displacement),
        "remainder_norm_upper": radius,
        "original_derivative_error_max": de,
    }


def certify_margins(scores, errors):
    scores = np.asarray(scores, dtype=float)
    errors = np.asarray(errors, dtype=float)
    need(scores.ndim == 1 and scores.shape == errors.shape and len(scores) > 1
         and np.isfinite(scores).all() and np.isfinite(errors).all() and np.all(errors >= 0),
         "Complete finite score and error roster")
    winner = int(scores.argmax())
    margins = np.nextafter(scores[winner] - scores, -math.inf)
    lower = np.nextafter(np.nextafter(margins - errors[winner], -math.inf) - errors, -math.inf)
    lower[winner] = math.inf
    return {
        "reference_winner": winner,
        "certified_same_winner": bool(np.all(lower > 0)),
        "minimum_winner_margin_lower": float(np.min(lower)),
        "unresolved_rival_count": int(np.count_nonzero(lower <= 0)),
        "unresolved_rival_sample": np.flatnonzero(lower <= 0)[:16].astype(int).tolist(),
        "tie_rule": "lowest token ID; overlapping enclosures never invent a tie proof",
    }


def realize_field(response, weight, bias, desired_delta):
    """Physical output-store realization with Neumann right-inverse certificate and FP32 residual."""
    a = array(response, 2, "protected responses")
    w = array(weight, 2, "output weight")
    b = array(bias, 1, "output bias")
    e = array(desired_delta, 2, "desired field change")
    aug = np.column_stack((a, np.ones(len(a))))
    need(w.shape == (a.shape[1], len(b)) and e.shape == (len(a), len(b)), "Source realization dimensions")
    _, sv, _ = np.linalg.svd(aug, full_matrices=False)
    need(sv[-1] > 0 and sv[0] / sv[-1] < 1e10, "Original response lacks an admitted well-conditioned right inverse")
    right = np.linalg.lstsq(aug, np.eye(len(aug)), rcond=None)[0]
    product = aug @ right
    inverse_residual = add(
        norm_upper(product - np.eye(len(aug))),
        mul(gamma(2 * aug.shape[1] + 8), norm_upper(positive_dot(abs(aug), abs(right)))),
        mul(gamma(4), norm_upper(product) + math.sqrt(len(aug))),
    )
    # ||A R - I|| < 1 proves full row rank by the Neumann inverse theorem.
    need(inverse_residual < 1, "Right-inverse residual does not certify source reachability")
    delta = np.linalg.lstsq(aug, e, rcond=None)[0]
    target = np.vstack((w, b)) + delta
    physical = target.astype(np.float32)
    need(np.isfinite(physical).all(), "Finite physical stores required")
    residual = aug @ (physical.astype(float) - np.vstack((w, b))) - e
    return {
        "weight": physical[:-1],
        "bias": physical[-1],
        "ideal_realization_residual": float(np.max(abs(aug @ delta - e))),
        "physical_field_residual_norm": norm_upper(residual),
        "physical_field_residual_max": float(abs(residual).max()),
        "response_condition": float(sv[0] / sv[-1]),
        "right_inverse_rank": len(sv),
        "right_inverse_identity_residual_upper": inverse_residual,
        "physical_sha256": hashlib.sha256(physical.tobytes()).hexdigest(),
    }
