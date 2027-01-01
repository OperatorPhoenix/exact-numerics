"""Exact certificates for strict feasibility of rational homogeneous H-cones.

Floating-point linear programming is used only to propose a sparse witness or
Gordan support.  Every returned FEASIBLE or EMPTY verdict is replayed with
``Fraction`` arithmetic.  If neither exact certificate can be recovered, the
result is explicitly UNRESOLVED.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from typing import Literal, Sequence

import numpy as np
try:
    from scipy.optimize import linprog
except ImportError:
    linprog = None  # type: ignore[assignment]

from verification_kernel.atlas.linear_packets import LinearSystem


ExactRow = tuple[Fraction, ...]
ExactRows = tuple[ExactRow, ...]


class ExactHomogeneousFeasibilityRefusal(ValueError):
    """The offered rational H-system is malformed."""


class ExactHomogeneousFeasibilityResidual(AssertionError):
    """One purported exact witness or Gordan certificate failed replay."""


@dataclass(frozen=True, slots=True)
class ExactStrictConeCertificate:
    status: Literal["FEASIBLE", "EMPTY", "UNRESOLVED"]
    dimension: int
    row_count: int
    witness: ExactRow | None = None
    gordan_row_indices: tuple[int, ...] = ()
    gordan_coefficients: tuple[Fraction, ...] = ()
    float_role: str = "SUPPORT_PROPOSAL_ONLY"

    def __post_init__(self) -> None:
        if self.dimension <= 0 or self.row_count <= 0:
            raise ExactHomogeneousFeasibilityRefusal("positive H-system shape required")
        if self.status == "FEASIBLE":
            if self.witness is None or len(self.witness) != self.dimension:
                raise ExactHomogeneousFeasibilityResidual("feasible certificate witness")
            if self.gordan_row_indices or self.gordan_coefficients:
                raise ExactHomogeneousFeasibilityResidual("feasible certificate carries Gordan data")
        elif self.status == "EMPTY":
            if self.witness is not None:
                raise ExactHomogeneousFeasibilityResidual("empty certificate carries witness")
            if not self.gordan_row_indices or len(self.gordan_row_indices) != len(self.gordan_coefficients):
                raise ExactHomogeneousFeasibilityResidual("empty certificate Gordan packet")
        elif self.status == "UNRESOLVED":
            if self.witness is not None or self.gordan_row_indices or self.gordan_coefficients:
                raise ExactHomogeneousFeasibilityResidual("unresolved certificate carries a verdict")
        else:
            raise ExactHomogeneousFeasibilityRefusal("unknown strict-cone status")


def _rows(packet: Sequence[Sequence[Fraction]]) -> ExactRows:
    rows = tuple(tuple(Fraction(value) for value in row) for row in packet)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ExactHomogeneousFeasibilityRefusal("nonempty rectangular H-system required")
    return rows


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _normalized_float_rows(rows: ExactRows) -> np.ndarray:
    packet = []
    for row in rows:
        scale = max(abs(value) for value in row)
        if scale == 0:
            packet.append([0.0] * len(row))
        else:
            packet.append([float(value / scale) for value in row])
    return np.asarray(packet, dtype=np.float64)


def _exact_gordan_on_support(
    rows: ExactRows, support: Sequence[int]
) -> tuple[tuple[int, ...], tuple[Fraction, ...]] | None:
    packet = tuple(dict.fromkeys(int(index) for index in support))
    if not packet:
        return None
    system = LinearSystem(len(packet))
    for coordinate in range(len(rows[0])):
        system.add_row(
            {
                local: rows[index][coordinate]
                for local, index in enumerate(packet)
                if rows[index][coordinate]
            },
            Fraction(0),
        )
    system.add_row({local: Fraction(1) for local in range(len(packet))}, Fraction(1))
    solution = system.solve()
    if not solution.solvable or solution.particular is None or solution.dimension != 0:
        return None
    coefficients = tuple(solution.particular)
    if any(value < 0 for value in coefficients) or sum(coefficients, Fraction(0)) != 1:
        return None
    replay = tuple(
        sum(
            (coefficient * rows[index][coordinate]
             for index, coefficient in zip(packet, coefficients, strict=True)),
            Fraction(0),
        )
        for coordinate in range(len(rows[0]))
    )
    if any(replay):
        return None
    positive = tuple(
        (index, coefficient)
        for index, coefficient in zip(packet, coefficients, strict=True)
        if coefficient > 0
    )
    if not positive:
        return None
    return tuple(index for index, _ in positive), tuple(value for _, value in positive)


def _candidate_supports(values: np.ndarray, dimension: int) -> tuple[tuple[int, ...], ...]:
    order = tuple(int(index) for index in np.argsort(-values))
    positive = tuple(index for index in order if values[index] > 1e-10)
    pool = tuple(index for index in order[: min(len(order), max(dimension + 4, len(positive)))])
    candidates: list[tuple[int, ...]] = []
    if positive:
        candidates.append(positive)
    maximum = min(dimension + 1, len(pool))
    minimum = max(1, min(len(positive), maximum) - 2)
    if len(pool) <= dimension + 4:
        for size in range(minimum, maximum + 1):
            candidates.extend(combinations(pool, size))
    return tuple(dict.fromkeys(candidates))


def strict_homogeneous_cone_certificate(
    packet: Sequence[Sequence[Fraction]],
) -> ExactStrictConeCertificate:
    """Certify ``exists x: row.x > 0`` or its Gordan alternative exactly."""

    rows = _rows(packet)
    dimension = len(rows[0])
    zero_index = next((index for index, row in enumerate(rows) if not any(row)), None)
    if zero_index is not None:
        return ExactStrictConeCertificate(
            "EMPTY",
            dimension,
            len(rows),
            gordan_row_indices=(zero_index,),
            gordan_coefficients=(Fraction(1),),
        )

    normalized = _normalized_float_rows(rows)
    constraints = np.column_stack((-normalized, np.ones(len(rows))))
    proposal = linprog(
        np.r_[np.zeros(dimension), -1.0],
        A_ub=constraints,
        b_ub=np.zeros(len(rows)),
        bounds=[(-1.0, 1.0)] * dimension + [(0.0, 1.0)],
        method="highs",
    )
    if proposal.success and proposal.x[-1] > 1e-10:
        candidates = (
            tuple(Fraction(float(value)) for value in proposal.x[:dimension]),
            tuple(Fraction(float(value)).limit_denominator(10**12) for value in proposal.x[:dimension]),
        )
        for witness in candidates:
            if all(_dot(row, witness) > 0 for row in rows):
                return ExactStrictConeCertificate(
                    "FEASIBLE", dimension, len(rows), witness=witness
                )

    # Gordan's theorem: strict feasibility fails iff a nonzero nonnegative
    # combination of the H rows is exactly zero.  The LP suggests only its
    # sparse support; the dependence and nonnegativity are recovered exactly.
    equality = np.vstack((normalized.T, np.ones(len(rows))))
    rhs = np.r_[np.zeros(dimension), 1.0]
    for attempt in range(4):
        objective = np.asarray(
            [((index + 3) * (attempt + 5)) % (len(rows) + 11) + 1 for index in range(len(rows))],
            dtype=np.float64,
        )
        alternative = linprog(
            objective,
            A_eq=equality,
            b_eq=rhs,
            bounds=(0.0, None),
            method="highs",
        )
        if not alternative.success:
            continue
        for support in _candidate_supports(alternative.x, dimension):
            exact = _exact_gordan_on_support(rows, support)
            if exact is not None:
                indices, coefficients = exact
                return ExactStrictConeCertificate(
                    "EMPTY",
                    dimension,
                    len(rows),
                    gordan_row_indices=indices,
                    gordan_coefficients=coefficients,
                )

    return ExactStrictConeCertificate("UNRESOLVED", dimension, len(rows))


def replay_strict_homogeneous_cone_certificate(
    packet: Sequence[Sequence[Fraction]], certificate: ExactStrictConeCertificate
) -> bool:
    rows = _rows(packet)
    if certificate.dimension != len(rows[0]) or certificate.row_count != len(rows):
        return False
    if certificate.status == "FEASIBLE":
        if not (certificate.witness is not None):
            raise AssertionError('certificate.witness is not None')
        return all(_dot(row, certificate.witness) > 0 for row in rows)
    if certificate.status == "EMPTY":
        if any(not 0 <= index < len(rows) for index in certificate.gordan_row_indices):
            return False
        if any(value <= 0 for value in certificate.gordan_coefficients):
            return False
        replay = tuple(
            sum(
                (coefficient * rows[index][coordinate]
                 for index, coefficient in zip(
                     certificate.gordan_row_indices,
                     certificate.gordan_coefficients,
                     strict=True,
                 )),
                Fraction(0),
            )
            for coordinate in range(len(rows[0]))
        )
        return not any(replay)
    return certificate.status == "UNRESOLVED"


__all__ = [
    "ExactHomogeneousFeasibilityRefusal",
    "ExactHomogeneousFeasibilityResidual",
    "ExactStrictConeCertificate",
    "replay_strict_homogeneous_cone_certificate",
    "strict_homogeneous_cone_certificate",
]
