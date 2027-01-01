"""Independent literal forward and terminal-cone verification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


@dataclass(frozen=True)
class NativeRead:
    correct: int
    total: int
    min_margin: float
    min_gate_clearance: float
    tie_count: int
    mask_patterns: int
    fan_closure_residual: float
    weights_digest: str

    @property
    def strict_pass(self) -> bool:
        return (
            self.correct == self.total
            and self.min_margin > 0.0
            and self.min_gate_clearance > 0.0
            and self.tie_count == 0
        )


def weights_digest(w_up: np.ndarray, w_down: np.ndarray) -> str:
    payload = (
        np.asarray(w_up, dtype="<f8").tobytes(order="C")
        + np.asarray(w_down, dtype="<f8").tobytes(order="C")
    )
    return hashlib.sha256(payload).hexdigest()


def native_read(
    inputs: np.ndarray,
    targets: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    chunk_size: int = 8192,
) -> NativeRead:
    """Recompute a literal bias-free forward from stored weights only.

    The read is streamed over facts.  In particular, it never forms the
    ``facts x classes x gates`` fan tensor; that tensor would exceed memory at
    the assigned width 256.  The closure residual is instead recomputed from
    the direct target/rival dot products in each chunk.
    """
    x = np.asarray(inputs, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)
    up = np.asarray(w_up, dtype=np.float64)
    down = np.asarray(w_down, dtype=np.float64)
    d = down.shape[0]
    n = 2 * d
    if up.shape != (d, 2 * n) or down.shape != (d, d):
        raise ValueError(f"weight shapes are {up.shape}, {down.shape}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    correct = 0
    minimum_margin = np.inf
    minimum_gate_clearance = np.inf
    ties = 0
    closure = 0.0
    mask_keys: set[bytes] = set()
    for start in range(0, y.size, chunk_size):
        stop = min(y.size, start + chunk_size)
        xc = x[start:stop]
        yc = y[start:stop]
        pre = up[:, xc[:, 0]].T + up[:, n + xc[:, 1]].T
        hidden = np.maximum(pre, 0.0)
        logits = hidden @ down.T
        rows = np.arange(stop - start)
        target_logits = logits[rows, yc]
        rivals = logits.copy()
        rivals[rows, yc] = -np.inf
        margin = target_logits - np.max(rivals, axis=1)
        prediction = np.argmax(logits, axis=1)
        row_max = np.max(logits, axis=1, keepdims=True)

        correct += int(np.count_nonzero(prediction == yc))
        minimum_margin = min(minimum_margin, float(np.min(margin)))
        minimum_gate_clearance = min(
            minimum_gate_clearance,
            float(np.min(np.abs(pre))),
        )
        ties += int(
            np.count_nonzero(np.sum(logits == row_max, axis=1) > 1)
        )

        direct_target = np.sum(hidden * down[yc], axis=1)
        direct_wall = direct_target[:, None] - hidden @ down.T
        ordinary_wall = target_logits[:, None] - logits
        closure = max(
            closure,
            float(
                np.max(
                    np.abs(direct_wall - ordinary_wall),
                    initial=0.0,
                )
            ),
        )

        packed = np.packbits(pre > 0.0, axis=1)
        for row in np.unique(packed, axis=0):
            mask_keys.add(row.tobytes())

    return NativeRead(
        correct=correct,
        total=int(y.size),
        min_margin=minimum_margin,
        min_gate_clearance=minimum_gate_clearance,
        tie_count=ties,
        mask_patterns=len(mask_keys),
        fan_closure_residual=float(closure),
        weights_digest=weights_digest(up, down),
    )
