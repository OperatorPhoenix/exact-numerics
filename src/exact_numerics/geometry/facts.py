"""Pinned challenge relation generation and hashing (zero-torch pure-NumPy implementation)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


DATA_SEED = 42
ASSIGNED_WIDTHS = (16, 32, 64, 128, 256)


@dataclass(frozen=True)
class ChallengeFacts:
    d: int
    inputs: np.ndarray
    targets: np.ndarray
    relation: np.ndarray
    digest: str


def fact_digest(inputs: np.ndarray, targets: np.ndarray) -> str:
    payload = (
        np.asarray(inputs, dtype="<i8").tobytes(order="C")
        + np.asarray(targets, dtype="<i8").tobytes(order="C")
    )
    return hashlib.sha256(payload).hexdigest()


def generate_prefix_facts(
    d: int,
    n_facts: int,
    data_seed: int = DATA_SEED,
) -> ChallengeFacts:
    """Generate deterministic challenge fact table using pure NumPy PCG64 (zero torch)."""
    if d < 2:
        raise ValueError(f"d must be at least two, got {d}")
    n = 2 * d
    if n_facts < 1 or n_facts > n * n:
        raise ValueError(f"n_facts={n_facts} is outside [1, {n * n}]")
    rng = np.random.default_rng(int(data_seed))
    targets = np.arange(n_facts, dtype=np.int64) % d
    grid_a, grid_b = np.meshgrid(np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64), indexing="ij")
    all_inputs = np.stack([grid_a.ravel(), grid_b.ravel()], axis=1)
    selection = rng.permutation(n * n)[:n_facts]
    inputs = all_inputs[selection]
    order = np.argsort(targets, kind="mergesort")
    inputs_np = np.ascontiguousarray(inputs[order], dtype=np.int64)
    targets_np = np.ascontiguousarray(targets[order], dtype=np.int64)
    relation = np.full((n, n), -1, dtype=np.int64)
    relation[inputs_np[:, 0], inputs_np[:, 1]] = targets_np
    return ChallengeFacts(
        d=d,
        inputs=inputs_np,
        targets=targets_np,
        relation=relation,
        digest=fact_digest(inputs_np, targets_np),
    )


def generate_facts(d: int, data_seed: int = DATA_SEED) -> ChallengeFacts:
    """Generate full 4*d*d challenge relation deterministically on CPU."""
    return generate_prefix_facts(d, 4 * d * d, data_seed)
