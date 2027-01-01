"""Alternating-rectangle clip law and exact rational blocking-circuit certificates.

The literal architecture makes every preactivation additive,

    z_{ab,j} = u_j(a) + v_j(b),

so on any rectangle ``R = (a,a';b,b')`` the four preactivations of one unit
obey the exact identity

    z_{ab,j} + z_{a'b',j} = z_{ab',j} + z_{a'b,j}.                       (R.1)

Define the rectangle's *clip defect* in unit ``j``

    delta_j(R) = h_{ab,j} + h_{a'b',j} - h_{ab',j} - h_{a'b,j},          (R.2)

with ``h = [z]_+``.  Writing ``[z]_+ = z + [-z]_+`` and applying (R.1),

    delta_j(R) = nu_{ab,j} + nu_{a'b',j} - nu_{ab',j} - nu_{a'b,j},      (R.3)

where ``nu = [-z]_+ >= 0`` is the mass the gate discards.  The defect is
therefore a pure function of the *clipping*: a unit whose four rectangle
preactivations share one sign contributes exactly zero.

This module implements the exact consequences of (R.1)--(R.3) recorded in
Section 19 of ``theory/MATCHING_BATCH_COMPILER.md``.  Every arithmetic step is
performed over :class:`fractions.Fraction`, so float artifacts are read as the
exact dyadic rationals they literally are and no tolerance appears anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator, Sequence

import numpy as np


def _fraction_matrix(values: np.ndarray) -> list[list[Fraction]]:
    """Read an integer or float array as exact rationals.

    IEEE-754 doubles are exact dyadic rationals, so this conversion is lossless
    and introduces no tolerance.  Integer numerator arrays convert exactly too.
    """

    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError("expected a two-dimensional weight array")
    if np.issubdtype(array.dtype, np.integer):
        return [[Fraction(int(value)) for value in row] for row in array]
    if np.issubdtype(array.dtype, np.floating):
        if not np.isfinite(array).all():
            raise ValueError("weight array contains a non-finite entry")
        return [[Fraction(float(value)) for value in row] for row in array]
    raise TypeError(f"unsupported weight dtype {array.dtype}")


@dataclass(frozen=True)
class AlternatingRectangle:
    """Four present cells carrying exactly two classes in alternating position.

    ``(row, col)`` and ``(row_other, col_other)`` carry class ``target``;
    ``(row, col_other)`` and ``(row_other, col)`` carry class ``rival``.
    """

    row: int
    row_other: int
    col: int
    col_other: int
    target: int
    rival: int

    def __post_init__(self) -> None:
        if self.target == self.rival:
            raise ValueError("an alternating rectangle needs two distinct classes")
        if self.row == self.row_other or self.col == self.col_other:
            raise ValueError("an alternating rectangle needs two distinct lines")

    @property
    def diagonal(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """The two cells of class ``target``."""

        return ((self.row, self.col), (self.row_other, self.col_other))

    @property
    def cross(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """The two cells of class ``rival``."""

        return ((self.row, self.col_other), (self.row_other, self.col))

    @property
    def signed_cells(self) -> tuple[tuple[tuple[int, int], int], ...]:
        """The four cells with the ``+1/-1`` signs they carry in (R.2)."""

        return (
            ((self.row, self.col), +1),
            ((self.row_other, self.col_other), +1),
            ((self.row, self.col_other), -1),
            ((self.row_other, self.col), -1),
        )

    @property
    def walls(self) -> tuple[tuple[tuple[int, int], int, int], ...]:
        """The four ``(cell, target, rival)`` walls the rectangle constrains.

        These are genuine members of the complete terminal packet: each cell is
        paired with the *other* class of the rectangle as its rival.
        """

        return (
            ((self.row, self.col), self.target, self.rival),
            ((self.row_other, self.col_other), self.target, self.rival),
            ((self.row, self.col_other), self.rival, self.target),
            ((self.row_other, self.col), self.rival, self.target),
        )


def _column_buckets(
    rel: np.ndarray,
    present: np.ndarray,
    row: int,
    row_other: int,
) -> dict[tuple[int, int], list[int]]:
    """Group columns by the ordered class pair the two rows read there.

    Column ``b`` lands in bucket ``(class(row, b), class(row_other, b))``.  A
    rectangle on this row pair is exactly one column from bucket ``(y, c)``
    paired with one from the transposed bucket ``(c, y)``, ``y != c``.
    """

    buckets: dict[tuple[int, int], list[int]] = {}
    usable = present[row] & present[row_other]
    for col in np.flatnonzero(usable):
        key = (int(rel[row, col]), int(rel[row_other, col]))
        if key[0] == key[1]:
            continue
        buckets.setdefault(key, []).append(int(col))
    return buckets


def alternating_rectangles(
    relation: np.ndarray,
    *,
    absent: int = -1,
) -> tuple[AlternatingRectangle, ...]:
    """Enumerate every alternating rectangle of present cells.

    ``relation[a, b]`` is the class of cell ``(a, b)``, or ``absent`` when the
    cell is not part of the current prefix.  Absent cells never take part in a
    rectangle, so the census is exactly the current obligation set.

    The enumeration pairs transposed column buckets rather than scanning the
    ``n^2`` column pairs of each row pair, so it costs ``O(n^3)`` overall and
    stays practical at the assigned width 256.
    """

    rel = np.asarray(relation, dtype=np.int64)
    if rel.ndim != 2 or rel.shape[0] != rel.shape[1]:
        raise ValueError("relation must be a square matrix")
    n = rel.shape[0]
    present = rel != absent

    found: list[AlternatingRectangle] = []
    for row in range(n):
        for row_other in range(row + 1, n):
            buckets = _column_buckets(rel, present, row, row_other)
            for (target, rival), columns in buckets.items():
                # Take each unordered class pair once.
                if target > rival:
                    continue
                partners = buckets.get((rival, target))
                if not partners:
                    continue
                for col in columns:
                    for col_other in partners:
                        found.append(
                            AlternatingRectangle(
                                row=row,
                                row_other=row_other,
                                col=col,
                                col_other=col_other,
                                target=target,
                                rival=rival,
                            )
                        )
    return tuple(found)


def rectangle_census(relation: np.ndarray, *, absent: int = -1) -> int:
    """Count alternating rectangles without materializing them.

    This is a pure property of the relation: it needs no weights and is the
    exact size of the Section 19.3 clip obligation at that prefix.
    """

    rel = np.asarray(relation, dtype=np.int64)
    if rel.ndim != 2 or rel.shape[0] != rel.shape[1]:
        raise ValueError("relation must be a square matrix")
    n = rel.shape[0]
    present = rel != absent

    total = 0
    for row in range(n):
        for row_other in range(row + 1, n):
            buckets = _column_buckets(rel, present, row, row_other)
            for (target, rival), columns in buckets.items():
                if target > rival:
                    continue
                partners = buckets.get((rival, target))
                if partners:
                    total += len(columns) * len(partners)
    return total


def preactivation(
    w_up: Sequence[Sequence[Fraction]],
    cell: tuple[int, int],
) -> list[Fraction]:
    """Exact literal preactivation vector ``z_{cell}`` over all units."""

    row, col = cell
    width = len(w_up)
    n = len(w_up[0]) // 2
    return [w_up[unit][row] + w_up[unit][n + col] for unit in range(width)]


def clip_defect(
    w_up: np.ndarray,
    rect: AlternatingRectangle,
) -> list[Fraction]:
    """Exact clip defect ``delta_j(R)`` of (R.2), unit by unit."""

    up = _fraction_matrix(w_up)
    zero = Fraction(0)
    defect = [zero] * len(up)
    for cell, sign in rect.signed_cells:
        for unit, value in enumerate(preactivation(up, cell)):
            activation = value if value > 0 else zero
            defect[unit] += sign * activation
    return defect


def clipped_mass(
    w_up: np.ndarray,
    rect: AlternatingRectangle,
) -> dict[tuple[int, int], list[Fraction]]:
    """Exact discarded mass ``nu = [-z]_+`` at each of the four cells."""

    up = _fraction_matrix(w_up)
    zero = Fraction(0)
    masses: dict[tuple[int, int], list[Fraction]] = {}
    for cell, _sign in rect.signed_cells:
        masses[cell] = [
            (-value if value < 0 else zero) for value in preactivation(up, cell)
        ]
    return masses


@dataclass(frozen=True)
class RectangleAudit:
    """Exact per-rectangle receipt for the Section 19 clip law."""

    rectangle: AlternatingRectangle
    defect: tuple[Fraction, ...]
    contrast: tuple[Fraction, ...]
    wall_sum: Fraction
    identity_residual: Fraction
    wall_margins: tuple[Fraction, ...]
    cell_clip_mass: tuple[Fraction, ...]

    @property
    def is_blocking(self) -> bool:
        """True when every unit is unclipped on ``R`` and no decoder can pay it."""

        return all(value == 0 for value in self.defect)

    @property
    def minimum_wall_margin(self) -> Fraction:
        return min(self.wall_margins)

    @property
    def clip_mass_floor(self) -> Fraction:
        """The largest single-cell decoder-weighted clipped mass on ``R``."""

        return max(self.cell_clip_mass)


def audit_rectangle(
    *,
    w_up: np.ndarray,
    w_down: np.ndarray,
    rect: AlternatingRectangle,
) -> RectangleAudit:
    """Compute the complete exact rectangle receipt.

    The identity residual is Section 19.1: the decoder-weighted clip defect
    equals the sum of the rectangle's own four terminal walls.  It is exactly
    zero for every legal literal network, so a nonzero value is a defect in the
    reader, never a property of the artifact.
    """

    up = _fraction_matrix(w_up)
    down = _fraction_matrix(w_down)
    width = len(up)
    if len(down) != width or len(down[0]) != width:
        raise ValueError("decoder must be square and match the unit count")

    defect = clip_defect(w_up, rect)
    contrast = [
        down[rect.target][unit] - down[rect.rival][unit] for unit in range(width)
    ]
    weighted = sum(
        (contrast[unit] * defect[unit] for unit in range(width)),
        Fraction(0),
    )

    zero = Fraction(0)
    margins: list[Fraction] = []
    for cell, target, rival in rect.walls:
        pre = preactivation(up, cell)
        activation = [value if value > 0 else zero for value in pre]
        margins.append(
            sum(
                (
                    (down[target][unit] - down[rival][unit]) * activation[unit]
                    for unit in range(width)
                ),
                zero,
            )
        )

    masses = clipped_mass(w_up, rect)
    cell_mass = tuple(
        sum(
            (abs(contrast[unit]) * masses[cell][unit] for unit in range(width)),
            zero,
        )
        for cell, _sign in rect.signed_cells
    )

    return RectangleAudit(
        rectangle=rect,
        defect=tuple(defect),
        contrast=tuple(contrast),
        wall_sum=weighted,
        identity_residual=weighted - sum(margins, zero),
        wall_margins=tuple(margins),
        cell_clip_mass=cell_mass,
    )


def iter_audits(
    *,
    w_up: np.ndarray,
    w_down: np.ndarray,
    rectangles: Sequence[AlternatingRectangle],
) -> Iterator[RectangleAudit]:
    """Stream exact audits so a full-width census never materializes at once."""

    for rect in rectangles:
        yield audit_rectangle(w_up=w_up, w_down=w_down, rect=rect)


def blocking_circuit(
    rect: AlternatingRectangle,
) -> tuple[tuple[tuple[int, int], int, int, Fraction], ...]:
    """The rational Gordan multiplier vector carried by one rectangle.

    Returns ``(cell, target, rival, coefficient)`` quadruples.  All four
    coefficients are ``1``: the rectangle's own walls are the circuit.
    """

    return tuple(
        (cell, target, rival, Fraction(1)) for cell, target, rival in rect.walls
    )


def verify_blocking_circuit(
    *,
    w_up: np.ndarray,
    width: int,
    circuit: Sequence[tuple[tuple[int, int], int, int, Fraction]],
) -> bool:
    """Exactly verify a nonnegative blocking circuit for a fixed hidden table.

    A wall ``(e, y, c)`` is the linear functional ``W -> (W_y - W_c) . h_e``.
    Nonnegative multipliers ``lambda`` refuse the whole strict packet exactly
    when they are not all zero and

        sum_wall lambda_wall * (E_y - E_c) tensor h_e = 0

    identically in ``W``.  That is Gordan's theorem: the certificate below is
    the refusal, and it is checked over exact rationals with no LP involved.
    """

    if not circuit:
        return False
    up = _fraction_matrix(w_up)
    if len(up) != width:
        raise ValueError("w_up unit count does not match width")

    zero = Fraction(0)
    accumulator = [[zero] * width for _ in range(width)]
    total = zero
    for cell, target, rival, coefficient in circuit:
        if coefficient < 0:
            return False
        total += coefficient
        pre = preactivation(up, cell)
        activation = [value if value > 0 else zero for value in pre]
        for unit in range(width):
            contribution = coefficient * activation[unit]
            accumulator[target][unit] += contribution
            accumulator[rival][unit] -= contribution

    if total <= 0:
        return False
    return all(value == 0 for row in accumulator for value in row)
