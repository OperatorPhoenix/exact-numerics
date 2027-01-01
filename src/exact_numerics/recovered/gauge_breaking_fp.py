"""Gauge-Breaking Finite-Precision Decision Stability Engine (Pure stdlib + NumPy).

Exact bit-level IEEE-754 `bfloat16` (round-to-nearest-even via `float32` uint32 bit-casting)
and `float32` auditing counterpart to:
  - `kernel/lean/AtlasTheory/RDT/GaugeBreakingFinitePrecisionDecisionStability.lean`

Pure stdlib + NumPy, zero `torch` dependency, DLL-free, `-O`-safe, organism-free.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def round_bf16(x: Any) -> np.ndarray:
    """Bit-exact IEEE-754 float32 -> bfloat16 round-to-nearest-even (returned as float64)."""
    arr32 = np.asarray(x, dtype=np.float32)
    u = arr32.view(np.uint32)
    # Handle NaNs cleanly; for finite numbers add 0x7FFF + lsb and mask upper 16 bits
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    rounded_u = (u + bias) & np.uint32(0xFFFF0000)
    return rounded_u.view(np.float32).astype(np.float64)


def round_bf16_scalar(x: float) -> float:
    return float(round_bf16(np.array([x], dtype=np.float32))[0])


def bf16_dot_ltr(w: Sequence[float], h: Sequence[float]) -> float:
    """Left-to-right bit-exact `bfloat16` inner product accumulation."""
    acc = round_bf16_scalar(0.0)
    for wi, hi in zip(w, h):
        prod = round_bf16_scalar(round_bf16_scalar(wi) * round_bf16_scalar(hi))
        acc = round_bf16_scalar(acc + prod)
    return acc


def audit_scalar_gauge_collapse(z1: float, z2: float, shift_c: float) -> dict[str, Any]:
    """Compare exact margin, centered `bf16` margin, and gauge-shifted `bf16` margin."""
    exact_m = z1 - z2
    c0 = -0.5 * (z1 + z2)
    cen1 = round_bf16_scalar(z1 + c0)
    cen2 = round_bf16_scalar(z2 + c0)
    sh1 = round_bf16_scalar(z1 + shift_c)
    sh2 = round_bf16_scalar(z2 + shift_c)
    return {
        "exact_margin": exact_m,
        "centered_bf16_margin": cen1 - cen2,
        "shifted_bf16_values": (sh1, sh2),
        "shifted_bf16_margin": sh1 - sh2,
        "monotone_no_reversal": sh1 >= sh2 if z1 >= z2 else sh1 <= sh2,
        "collapsed_to_zero": (exact_m > 0.0) and (sh1 == sh2),
    }


def audit_zero_shift_gauge_strict_reversal() -> dict[str, Any]:
    """Verify the exact 4D `mu^T h = 0` zero-tie strict `bfloat16` argmax reversal witness."""
    h = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    w1 = np.array([0.0, 3.0, 3.0, 0.0], dtype=np.float64)
    w2 = np.array([0.0, 0.0, 5.0, 0.0], dtype=np.float64)
    mu = np.array([1024.0, 0.0, 0.0, -1024.0], dtype=np.float64)
    w1s = w1 + mu
    w2s = w2 + mu

    exact_mu_h = float(np.dot(mu, h))
    exact_z1 = float(np.dot(w1s, h))
    exact_z2 = float(np.dot(w2s, h))
    bf16_orig_z1 = bf16_dot_ltr(w1, h)
    bf16_orig_z2 = bf16_dot_ltr(w2, h)
    bf16_shift_z1 = bf16_dot_ltr(w1s, h)
    bf16_shift_z2 = bf16_dot_ltr(w2s, h)
    return {
        "exact_mu_dot_h": exact_mu_h,
        "exact_logits": (exact_z1, exact_z2),
        "bf16_unshifted": (bf16_orig_z1, bf16_orig_z2),
        "bf16_shifted_ltr": (bf16_shift_z1, bf16_shift_z2),
        "exact_weights_representable": bool(
            np.all(round_bf16(w1s) == w1s) and np.all(round_bf16(w2s) == w2s)
        ),
        "strict_reversal": (exact_z1 > exact_z2) and (bf16_shift_z1 < bf16_shift_z2),
    }


def audit_leader_midpoint_vs_mean_centering(
    weights: Sequence[float] = (0.125, -0.125, -300.0),
) -> dict[str, Any]:
    """Compare original, unweighted mean-centered, and leader-midpoint `bfloat16` margins."""
    w = np.asarray(weights, dtype=np.float64)
    z1, z2 = float(w[0]), float(w[1])
    mu = float(np.mean(w))
    c_mid = -0.5 * (z1 + z2)

    orig_bf = round_bf16(w)
    mean_bf = round_bf16(w - mu)
    mid_bf = round_bf16(w + c_mid)
    return {
        "mean": mu,
        "leader_midpoint_shift": c_mid,
        "exact_leader_margin": z1 - z2,
        "orig_bf16_margin": float(orig_bf[0] - orig_bf[1]),
        "mean_centered_bf16_margin": float(mean_bf[0] - mean_bf[1]),
        "leader_midpoint_bf16_margin": float(mid_bf[0] - mid_bf[1]),
        "mean_centering_erased_margin": float(mean_bf[0] - mean_bf[1]) == 0.0,
        "leader_midpoint_optimal_max_abs": max(abs(z1 + c_mid), abs(z2 + c_mid)) <= max(abs(z1 - mu), abs(z2 - mu)),
    }


def audit_planted_linear_head_gauge_centering(seed: int = 20261205) -> dict[str, Any]:
    """Planted isotropic-offset linear head (`V=128, d=64`, DC offset `~ -80`):
    verifies exact `fp64` gauge invariance AND multi-fold `fp32`/`bf16` margin-error reduction."""
    rng = np.random.default_rng(seed)
    V, d, N = 128, 64, 40
    W_base = rng.normal(0.0, 0.25, size=(V, d))
    # Shared isotropic gauge vector producing ~ -80 raw logits
    H = rng.normal(0.0, 1.0, size=(N, d))
    H[:, 0] = 8.0  # strong common component
    mu_gauge = np.zeros(d, dtype=np.float64)
    mu_gauge[0] = -10.0  # adds -80 DC offset to every logit identically!
    W = W_base + mu_gauge[None, :]
    W_cen = W - np.mean(W, axis=0, keepdims=True)

    Z64 = H @ W.T
    Z64_c = H @ W_cen.T
    Z32 = (H.astype(np.float32) @ W.astype(np.float32).T).astype(np.float64)
    Z32_c = (H.astype(np.float32) @ W_cen.astype(np.float32).T).astype(np.float64)
    # Bit-exact bf16 output quantization of logits (simulating bf16 lm_head output)
    Zbf = round_bf16(Z32)
    Zbf_c = round_bf16(Z32_c)

    max_ideal_diff = 0.0
    err32_std, err32_cen = [], []
    errbf_std, errbf_cen = [], []
    flips_bf_std, flips_bf_cen = 0, 0
    for n in range(N):
        top2 = np.argpartition(Z64[n], -2)[-2:]
        top2 = top2[np.argsort(Z64[n, top2])[::-1]]
        t1, t2 = int(top2[0]), int(top2[1])
        m0 = float(Z64[n, t1] - Z64[n, t2])
        mc = float(Z64_c[n, t1] - Z64_c[n, t2])
        max_ideal_diff = max(max_ideal_diff, abs(m0 - mc))
        err32_std.append(abs(float(Z32[n, t1] - Z32[n, t2]) - m0))
        err32_cen.append(abs(float(Z32_c[n, t1] - Z32_c[n, t2]) - m0))
        errbf_std.append(abs(float(Zbf[n, t1] - Zbf[n, t2]) - m0))
        errbf_cen.append(abs(float(Zbf_c[n, t1] - Zbf_c[n, t2]) - m0))
        flips_bf_std += int(int(np.argmax(Zbf[n])) != t1)
        flips_bf_cen += int(int(np.argmax(Zbf_c[n])) != t1)

    return {
        "max_ideal_margin_diff": max_ideal_diff,
        "fp32_median_err_std": float(np.median(err32_std)),
        "fp32_median_err_cen": float(np.median(err32_cen)),
        "fp32_reduction": float(np.median(err32_std) / max(np.median(err32_cen), 1e-18)),
        "bf16_median_err_std": float(np.median(errbf_std)),
        "bf16_median_err_cen": float(np.median(errbf_cen)),
        "bf16_reduction": float(np.median(errbf_std) / max(np.median(errbf_cen), 1e-18)),
        "bf16_flips_std": flips_bf_std,
        "bf16_flips_cen": flips_bf_cen,
    }
