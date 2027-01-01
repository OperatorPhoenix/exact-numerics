"""Deterministic wall-to-chamber strictification for literal ReLU endpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .native import NativeRead, native_read


@dataclass(frozen=True)
class GateStrictification:
    epsilon: float
    epsilon_exponent: int
    minimum_nonzero_gate: float
    maximum_directional_gate_change: float
    terminal_lipschitz_bound: float
    source_minimum_margin: float
    result: NativeRead

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["result"] = asdict(self.result)
        return payload


def _strictification_radius(
    inputs: np.ndarray,
    targets: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    source: NativeRead,
    chunk_size: int,
) -> tuple[np.ndarray, float, float, float, float]:
    d = w_down.shape[0]
    n = 2 * d
    denominator = float(2 * n + 1)
    shore_direction = np.arange(1, n + 1, dtype=np.float64) / denominator
    direction = np.concatenate((shore_direction, shore_direction))

    row_distances = np.sum(
        np.abs(w_down[:, None, :] - w_down[None, :, :]),
        axis=2,
    )
    target_row_bound = np.max(row_distances, axis=1)

    minimum_nonzero_gate = math.inf
    maximum_directional_gate_change = 0.0
    terminal_lipschitz_bound = 0.0
    for start in range(0, targets.size, chunk_size):
        stop = min(targets.size, start + chunk_size)
        xc = inputs[start:stop]
        pre = w_up[:, xc[:, 0]].T + w_up[:, n + xc[:, 1]].T
        absolute = np.abs(pre)
        nonzero = absolute[absolute > 0.0]
        if nonzero.size:
            minimum_nonzero_gate = min(
                minimum_nonzero_gate,
                float(np.min(nonzero)),
            )

        delta = (
            shore_direction[xc[:, 0]]
            + shore_direction[xc[:, 1]]
        )
        maximum_directional_gate_change = max(
            maximum_directional_gate_change,
            float(np.max(delta)),
        )
        terminal_lipschitz_bound = max(
            terminal_lipschitz_bound,
            float(
                np.max(
                    delta * target_row_bound[targets[start:stop]],
                )
            ),
        )

    gate_radius = math.inf
    if math.isfinite(minimum_nonzero_gate):
        gate_radius = (
            minimum_nonzero_gate
            / (2.0 * maximum_directional_gate_change)
        )
    margin_radius = math.inf
    if terminal_lipschitz_bound > 0.0:
        margin_radius = (
            source.min_margin
            / (2.0 * terminal_lipschitz_bound)
        )
    radius = min(gate_radius, margin_radius)
    if not math.isfinite(radius):
        radius = 1.0
    if not radius > 0.0:
        raise ValueError("strictification radius is not positive")
    return (
        direction,
        radius,
        minimum_nonzero_gate,
        maximum_directional_gate_change,
        terminal_lipschitz_bound,
    )


def strictify_zero_gates(
    inputs: np.ndarray,
    targets: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, GateStrictification]:
    """Open every zero gate inside an explicit terminal-safe radius.

    The perturbation adds ``epsilon * (a + 1) / (4d + 1)`` to every row
    potential at row ``a`` and the analogous positive quantity to every
    column potential. Every zero preactivation therefore moves strictly
    positive. Existing gate signs are retained by the nonzero-gate radius.
    ReLU is one-Lipschitz, so the decoder-row L1 bound retains every terminal
    wall.
    """
    x = np.asarray(inputs, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)
    up = np.asarray(w_up, dtype=np.float64)
    down = np.asarray(w_down, dtype=np.float64)
    source = native_read(x, y, up, down, chunk_size=chunk_size)
    if source.correct != source.total or source.min_margin <= 0.0:
        raise ValueError("source is not an all-correct positive-margin endpoint")
    if source.strict_pass:
        return up.copy(), GateStrictification(
            epsilon=0.0,
            epsilon_exponent=0,
            minimum_nonzero_gate=source.min_gate_clearance,
            maximum_directional_gate_change=0.0,
            terminal_lipschitz_bound=0.0,
            source_minimum_margin=source.min_margin,
            result=source,
        )

    (
        direction,
        radius,
        minimum_nonzero_gate,
        maximum_directional_gate_change,
        terminal_lipschitz_bound,
    ) = _strictification_radius(
        x,
        y,
        up,
        down,
        source,
        chunk_size,
    )
    exponent = math.floor(math.log2(radius)) - 1
    last_read: NativeRead | None = None
    last_epsilon = 0.0
    for offset in (0, 1):
        trial_exponent = exponent + offset
        epsilon = math.ldexp(1.0, trial_exponent)
        if epsilon > radius:
            continue
        candidate = up + epsilon * direction[None, :]
        read = native_read(
            x,
            y,
            candidate,
            down,
            chunk_size=chunk_size,
        )
        last_read = read
        last_epsilon = epsilon
        if read.strict_pass:
            return candidate, GateStrictification(
                epsilon=epsilon,
                epsilon_exponent=trial_exponent,
                minimum_nonzero_gate=minimum_nonzero_gate,
                maximum_directional_gate_change=(
                    maximum_directional_gate_change
                ),
                terminal_lipschitz_bound=terminal_lipschitz_bound,
                source_minimum_margin=source.min_margin,
                result=read,
            )
    raise RuntimeError(
        "mathematically safe perturbation did not open a floating chamber; "
        f"epsilon={last_epsilon}, read={last_read}"
    )
