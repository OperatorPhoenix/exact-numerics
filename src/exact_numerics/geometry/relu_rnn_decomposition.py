"""Construction-scoped decomposition for finite bias-free ReLU RNN charts.

The honest domain is a scalar-input, one-layer recurrence with zero initial
state and a linear readout::

    z_t = W_ih x_t + W_hh h_{t-1}
    h_t = ReLU(z_t)
    y   = W_out h_{T-1}.

For a fixed activation mask this module records the forward coefficient maps,
the reverse truth/rival covectors, final-unit payloads, activation routing
events, and the complete activation/decision/truth wall roster.  The canonical
``atoms.cone_maps`` and ``atoms.rnn_forward`` implementations remain the
owners; the small tagged recurrence here exists because those APIs do not
return event identities or reverse/payload records.  Every repeated quantity
is tied back to the owners by an explicit residual.

This is construction-only.  It does not enumerate a general high-dimensional
fan, infer a quotient, or provide an M16 population integral.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Mapping, Sequence

import numpy as np

try:
    from ..atoms import cone_maps, rnn_forward
except ImportError:
    cone_maps = None  # type: ignore[assignment]
    rnn_forward = None  # type: ignore[assignment]


Array = np.ndarray


@dataclass(frozen=True)
class RoutingEventRecord:
    """One tagged ReLU boundary/routing event in the unrolled recurrence."""

    time: int
    unit: int
    active: bool
    witness_preactivation: float
    raw_covector: Array
    oriented_covector: Array


@dataclass(frozen=True)
class FinalUnitPayloadRecord:
    """One final hidden unit's additive payload for an ordered class margin."""

    truth: int
    rival: int
    unit: int
    readout_coefficient: float
    hidden_covector: Array
    payload_covector: Array


@dataclass(frozen=True)
class BackwardMarginRecord:
    """Reverse-mode compilation of one ordered truth-minus-rival margin."""

    truth: int
    rival: int
    output_hidden_covector: Array
    hidden_adjoint_by_time: Array
    gate_adjoint_by_time: Array
    input_covector: Array
    direct_covector: Array
    equality_residual: float


@dataclass(frozen=True)
class NumericalRankReceipt:
    """Deterministic float64 rank/Gram receipt for an explicit wall matrix."""

    rank: int
    tolerance: float
    singular_values: Array
    reconstruction_residual: float
    projector_idempotence_residual: float
    gram_symmetry_residual: float
    gram_min_eigenvalue: float


@dataclass(frozen=True)
class WallBlock:
    """One provenance-preserving block of the complete wall roster."""

    name: str
    labels: tuple[str, ...]
    matrix: Array
    gram: Array
    rank: NumericalRankReceipt


@dataclass(frozen=True)
class WallRoster:
    """Activation, decision, and optional order-truth walls plus Gram blocks."""

    blocks: tuple[WallBlock, ...]
    full_matrix: Array
    full_rank: NumericalRankReceipt
    gram_blocks: Mapping[tuple[str, str], Array]
    cross_transpose_residual: float


@dataclass(frozen=True)
class S1ConeMeasureReceipt:
    """Exact finite-boundary angular receipt for a central cone in R^2."""

    angle: float
    fraction: float
    boundary_angles: tuple[float, ...]
    feasible_intervals: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ReLURNNChartCompilation:
    """All construction records and closure residuals for one strict chart."""

    witness: Array
    masks: Array
    mask_key: tuple[tuple[bool, ...], ...]
    preactivation_maps: Array
    hidden_maps: Array
    final_hidden_map: Array
    logit_map: Array
    native_preactivations: Array
    native_hidden_states: Array
    native_logits: Array
    compiled_logits: Array
    native_prediction: int
    routing_events: tuple[RoutingEventRecord, ...]
    payloads: tuple[FinalUnitPayloadRecord, ...]
    backward_margins: tuple[BackwardMarginRecord, ...]
    wall_roster: WallRoster
    closure_residuals: Mapping[str, float]


def _max_abs(value: Array) -> float:
    value = np.asarray(value, dtype=np.float64)
    return float(np.max(np.abs(value))) if value.size else 0.0


def _native_trace(
    witness: Array,
    W_ih: Array,
    W_hh: Array,
) -> tuple[Array, Array]:
    """Local trace needed for tags; final output is tied to ``rnn_forward``."""

    T = witness.shape[0]
    d = W_hh.shape[0]
    z_trace = np.zeros((T, d), dtype=np.float64)
    h_trace = np.zeros((T, d), dtype=np.float64)
    h = np.zeros(d, dtype=np.float64)
    for t in range(T):
        z = W_ih[:, 0] * witness[t] + W_hh @ h
        h = np.maximum(z, 0.0)
        z_trace[t] = z
        h_trace[t] = h
    return z_trace, h_trace


def _rank_receipt(matrix: Array) -> NumericalRankReceipt:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("rank receipt requires a matrix")
    if matrix.size == 0:
        return NumericalRankReceipt(
            rank=0,
            tolerance=0.0,
            singular_values=np.empty(0, dtype=np.float64),
            reconstruction_residual=0.0,
            projector_idempotence_residual=0.0,
            gram_symmetry_residual=0.0,
            gram_min_eigenvalue=0.0,
        )

    u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
    scale = float(singular_values[0]) if singular_values.size else 0.0
    tolerance = max(matrix.shape) * np.finfo(np.float64).eps * scale
    rank = int(np.count_nonzero(singular_values > tolerance))
    reconstructed = (u * singular_values) @ vh
    if rank:
        basis = vh[:rank]
        projector = basis.T @ basis
    else:
        projector = np.zeros((matrix.shape[1], matrix.shape[1]), dtype=np.float64)
    gram = matrix @ matrix.T
    min_eigenvalue = float(np.linalg.eigvalsh(gram).min()) if gram.size else 0.0
    return NumericalRankReceipt(
        rank=rank,
        tolerance=float(tolerance),
        singular_values=singular_values.copy(),
        reconstruction_residual=_max_abs(reconstructed - matrix),
        projector_idempotence_residual=_max_abs(projector @ projector - projector),
        gram_symmetry_residual=_max_abs(gram - gram.T),
        gram_min_eigenvalue=min_eigenvalue,
    )


def _wall_block(name: str, labels: Sequence[str], rows: Sequence[Array], T: int) -> WallBlock:
    matrix = (
        np.stack([np.asarray(row, dtype=np.float64) for row in rows])
        if rows
        else np.empty((0, T), dtype=np.float64)
    )
    return WallBlock(
        name=name,
        labels=tuple(labels),
        matrix=matrix,
        gram=matrix @ matrix.T,
        rank=_rank_receipt(matrix),
    )


def _wall_roster(
    routing_events: Sequence[RoutingEventRecord],
    logit_map: Array,
    *,
    include_order_truth: bool,
) -> WallRoster:
    T = logit_map.shape[1]
    n_classes = logit_map.shape[0]

    activation = _wall_block(
        "activation",
        [f"activation:t{event.time}:u{event.unit}" for event in routing_events],
        [event.raw_covector for event in routing_events],
        T,
    )
    decision_pairs = list(combinations(range(n_classes), 2))
    decision = _wall_block(
        "decision_pair",
        [f"decision:{a}-{b}" for a, b in decision_pairs],
        [logit_map[a] - logit_map[b] for a, b in decision_pairs],
        T,
    )

    truth_rows: list[Array] = []
    truth_labels: list[str] = []
    if include_order_truth:
        if n_classes != T:
            raise ValueError("order-truth walls require one output class per input position")
        eye = np.eye(T, dtype=np.float64)
        for a, b in combinations(range(T), 2):
            truth_rows.append(eye[a] - eye[b])
            truth_labels.append(f"truth_order:{a}-{b}")
    truth = _wall_block("truth_pair", truth_labels, truth_rows, T)

    blocks = (activation, decision, truth)
    full_matrix = np.concatenate([block.matrix for block in blocks], axis=0)
    gram_blocks: dict[tuple[str, str], Array] = {}
    for left in blocks:
        for right in blocks:
            gram_blocks[(left.name, right.name)] = left.matrix @ right.matrix.T
    cross_residual = 0.0
    for left in blocks:
        for right in blocks:
            cross_residual = max(
                cross_residual,
                _max_abs(
                    gram_blocks[(left.name, right.name)]
                    - gram_blocks[(right.name, left.name)].T
                ),
            )
    return WallRoster(
        blocks=blocks,
        full_matrix=full_matrix,
        full_rank=_rank_receipt(full_matrix),
        gram_blocks=gram_blocks,
        cross_transpose_residual=cross_residual,
    )


def _backward_margin(
    truth: int,
    rival: int,
    masks: Array,
    W_ih: Array,
    W_hh: Array,
    W_out: Array,
    direct_covector: Array,
) -> BackwardMarginRecord:
    T, d = masks.shape
    output_hidden = W_out[truth] - W_out[rival]
    hidden_adjoint = np.zeros((T, d), dtype=np.float64)
    gate_adjoint = np.zeros((T, d), dtype=np.float64)
    input_covector = np.zeros(T, dtype=np.float64)
    adjoint = output_hidden.copy()
    for t in range(T - 1, -1, -1):
        hidden_adjoint[t] = adjoint
        gated = adjoint * masks[t]
        gate_adjoint[t] = gated
        input_covector[t] = float(gated @ W_ih[:, 0])
        adjoint = gated @ W_hh
    return BackwardMarginRecord(
        truth=truth,
        rival=rival,
        output_hidden_covector=output_hidden.copy(),
        hidden_adjoint_by_time=hidden_adjoint,
        gate_adjoint_by_time=gate_adjoint,
        input_covector=input_covector,
        direct_covector=np.asarray(direct_covector, dtype=np.float64).copy(),
        equality_residual=_max_abs(input_covector - direct_covector),
    )


def compile_bias_free_relu_rnn_chart(
    W_ih: Array,
    W_hh: Array,
    W_out: Array,
    witness: Array,
    *,
    include_order_truth: bool = False,
) -> ReLURNNChartCompilation:
    """Compile one witness-selected chart and emit its non-cancelling receipts.

    ``include_order_truth`` adds every input-coordinate tie wall ``e_a-e_b``.
    It is task semantics rather than RNN architecture, so it is explicit and
    requires ``n_outputs == T``.
    """

    W_ih = np.asarray(W_ih, dtype=np.float64)
    W_hh = np.asarray(W_hh, dtype=np.float64)
    W_out = np.asarray(W_out, dtype=np.float64)
    witness = np.asarray(witness, dtype=np.float64).reshape(-1)
    T = witness.shape[0]
    d = W_hh.shape[0]
    if W_ih.shape != (d, 1) or W_hh.shape != (d, d) or W_out.ndim != 2 or W_out.shape[1] != d:
        raise ValueError("expected W_ih[d,1], W_hh[d,d], and W_out[n_classes,d]")

    native_preactivations, native_hidden_states = _native_trace(witness, W_ih, W_hh)
    masks = native_preactivations > 0.0

    preactivation_maps = np.zeros((T, d, T), dtype=np.float64)
    hidden_maps = np.zeros((T, d, T), dtype=np.float64)
    routing_events: list[RoutingEventRecord] = []
    hidden_map = np.zeros((d, T), dtype=np.float64)
    for t in range(T):
        preactivation_map = np.outer(W_ih[:, 0], np.eye(T, dtype=np.float64)[t]) + W_hh @ hidden_map
        preactivation_maps[t] = preactivation_map
        for unit in range(d):
            sign = 1.0 if masks[t, unit] else -1.0
            routing_events.append(
                RoutingEventRecord(
                    time=t,
                    unit=unit,
                    active=bool(masks[t, unit]),
                    witness_preactivation=float(native_preactivations[t, unit]),
                    raw_covector=preactivation_map[unit].copy(),
                    oriented_covector=(sign * preactivation_map[unit]).copy(),
                )
            )
        hidden_map = masks[t, :, None] * preactivation_map
        hidden_maps[t] = hidden_map

    owner_rows, owner_logit_map = cone_maps(W_ih, W_hh, W_out, masks, T=T)
    _, owner_hidden_map = cone_maps(W_ih, W_hh, np.eye(d, dtype=np.float64), masks, T=T)
    logit_map = W_out @ hidden_map
    owner_oriented = (
        np.stack([sign * row for sign, row in owner_rows])
        if owner_rows
        else np.empty((0, T), dtype=np.float64)
    )
    local_oriented = np.stack(
        [event.oriented_covector for event in routing_events if np.linalg.norm(event.raw_covector) > 1e-12]
    ) if any(np.linalg.norm(event.raw_covector) > 1e-12 for event in routing_events) else np.empty((0, T))

    native_logits = np.asarray(
        rnn_forward(witness[None, :], W_ih, W_hh, W_out)[0],
        dtype=np.float64,
    )
    compiled_logits = logit_map @ witness

    payloads: list[FinalUnitPayloadRecord] = []
    backward_margins: list[BackwardMarginRecord] = []
    payload_residual = 0.0
    backward_native_residual = 0.0
    n_classes = W_out.shape[0]
    for truth in range(n_classes):
        for rival in range(n_classes):
            if truth == rival:
                continue
            direct_covector = logit_map[truth] - logit_map[rival]
            payload_sum = np.zeros(T, dtype=np.float64)
            for unit in range(d):
                coefficient = float(W_out[truth, unit] - W_out[rival, unit])
                payload = coefficient * hidden_map[unit]
                payload_sum += payload
                payloads.append(
                    FinalUnitPayloadRecord(
                        truth=truth,
                        rival=rival,
                        unit=unit,
                        readout_coefficient=coefficient,
                        hidden_covector=hidden_map[unit].copy(),
                        payload_covector=payload.copy(),
                    )
                )
            payload_residual = max(payload_residual, _max_abs(payload_sum - direct_covector))
            backward = _backward_margin(
                truth,
                rival,
                masks,
                W_ih,
                W_hh,
                W_out,
                direct_covector,
            )
            backward_margins.append(backward)
            native_margin = float(native_logits[truth] - native_logits[rival])
            backward_native_residual = max(
                backward_native_residual,
                abs(float(backward.input_covector @ witness) - native_margin),
            )

    wall_roster = _wall_roster(
        routing_events,
        logit_map,
        include_order_truth=include_order_truth,
    )
    owner_row_residual = (
        _max_abs(local_oriented - owner_oriented)
        if local_oriented.shape == owner_oriented.shape
        else math.inf
    )
    closure_residuals = {
        "native_preactivation": _max_abs(
            np.einsum("tdk,k->td", preactivation_maps, witness) - native_preactivations
        ),
        "native_hidden": _max_abs(
            np.einsum("tdk,k->td", hidden_maps, witness) - native_hidden_states
        ),
        "native_logits": _max_abs(compiled_logits - native_logits),
        "owner_signed_rows": owner_row_residual,
        "owner_hidden_map": _max_abs(hidden_map - owner_hidden_map),
        "owner_logit_map": _max_abs(logit_map - owner_logit_map),
        "readout_factorization": _max_abs(logit_map - W_out @ hidden_map),
        "payload_sum": payload_residual,
        "backward_margin": max(
            (record.equality_residual for record in backward_margins),
            default=0.0,
        ),
        "backward_native_margin": backward_native_residual,
        "gram_cross_transpose": wall_roster.cross_transpose_residual,
        "gram_full_symmetry": wall_roster.full_rank.gram_symmetry_residual,
        "svd_full_reconstruction": wall_roster.full_rank.reconstruction_residual,
        "row_projector_idempotence": wall_roster.full_rank.projector_idempotence_residual,
    }
    return ReLURNNChartCompilation(
        witness=witness.copy(),
        masks=masks.copy(),
        mask_key=tuple(tuple(bool(value) for value in row) for row in masks),
        preactivation_maps=preactivation_maps,
        hidden_maps=hidden_maps,
        final_hidden_map=hidden_map.copy(),
        logit_map=logit_map.copy(),
        native_preactivations=native_preactivations,
        native_hidden_states=native_hidden_states,
        native_logits=native_logits,
        compiled_logits=compiled_logits,
        native_prediction=int(np.argmax(native_logits)),
        routing_events=tuple(routing_events),
        payloads=tuple(payloads),
        backward_margins=tuple(backward_margins),
        wall_roster=wall_roster,
        closure_residuals=closure_residuals,
    )


def cone_measure_s1(constraints: Array, *, tolerance: float = 1e-12) -> S1ConeMeasureReceipt:
    """Measure ``{x in R^2 : constraints @ x >= 0}`` by finite ray intervals.

    Every nonzero row contributes its two antipodal boundary rays.  Constraint
    truth is constant on each open interval between consecutive rays, so one
    midpoint decides the whole interval.  Boundary rays have zero isotropic
    measure.  This is a finite construction, not a grid, search, or estimator.
    """

    constraints = np.asarray(constraints, dtype=np.float64)
    if constraints.ndim != 2 or constraints.shape[1] != 2:
        raise ValueError("S1 cone constraints must have shape [n,2]")
    norms = np.linalg.norm(constraints, axis=1)
    rows = constraints[norms > tolerance]
    if not len(rows):
        return S1ConeMeasureReceipt(
            angle=2.0 * math.pi,
            fraction=1.0,
            boundary_angles=(),
            feasible_intervals=((0.0, 2.0 * math.pi),),
        )
    rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)

    raw_angles: list[float] = []
    for a, b in rows:
        for ray in ((-b, a), (b, -a)):
            raw_angles.append(float(math.atan2(ray[1], ray[0]) % (2.0 * math.pi)))
    raw_angles.sort()
    angular_tolerance = 32.0 * np.finfo(np.float64).eps
    angles: list[float] = []
    for angle in raw_angles:
        if not angles or angle - angles[-1] > angular_tolerance:
            angles.append(angle)
    if len(angles) > 1 and angles[0] + 2.0 * math.pi - angles[-1] <= angular_tolerance:
        angles.pop()

    feasible: list[tuple[float, float]] = []
    total = 0.0
    for index, left in enumerate(angles):
        right = angles[(index + 1) % len(angles)]
        if index == len(angles) - 1:
            right += 2.0 * math.pi
        midpoint = 0.5 * (left + right)
        direction = np.array([math.cos(midpoint), math.sin(midpoint)], dtype=np.float64)
        if np.all(rows @ direction >= -tolerance):
            feasible.append((left, right))
            total += right - left
    total = min(2.0 * math.pi, max(0.0, total))
    return S1ConeMeasureReceipt(
        angle=float(total),
        fraction=float(total / (2.0 * math.pi)),
        boundary_angles=tuple(angles),
        feasible_intervals=tuple(feasible),
    )


__all__ = [
    "RoutingEventRecord",
    "FinalUnitPayloadRecord",
    "BackwardMarginRecord",
    "NumericalRankReceipt",
    "WallBlock",
    "WallRoster",
    "S1ConeMeasureReceipt",
    "ReLURNNChartCompilation",
    "compile_bias_free_relu_rnn_chart",
    "cone_measure_s1",
]
