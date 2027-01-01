"""Outward mass of rational polyhedra under a two-coordinate Student ratio.

Let ``G in R^2`` be standard normal and let ``R^2`` be an independent
``chi-square(8)`` variable.  The projective pair ``Q=G/R`` has density

``4/pi * (1 + q_0**2 + q_1**2)**-5``.

The gnomonic map ``q -> (q_0,q_1,1)/sqrt(1+||q||^2)`` sends an affine
half-plane to a homogeneous hemisphere and changes this density into

``4/pi * z**7 dOmega``

on the upper unit hemisphere.  A polynomial solution of the spherical
Poisson equation is

``Delta_S F(z) = z**7`` with
``F(z)=-(z/8 + z**3/24 + z**5/40 + z**7/56)``.

Consequently the mass of a spherical polygon is a sum of closed geodesic-edge
moments.  Every transcendental operation below is performed by the audited
``mpmath.iv`` backend.  Cone formation and incidence are exact rational
arithmetic; there is no quadrature, sampling, or floating-point topology.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cmp_to_key
import math
from typing import Any, Iterable, Sequence

try:
    from mpmath import iv
except ImportError:
    iv = None  # type: ignore[assignment]

from verification_kernel.atlas.linear_packets import LinearSystem, matrix_rank, qmatrix
from .exact_polyhedral import canonical_oriented_row_nd, signless_projective_row_nd
from .simplicial_s3 import _bounds, _iv_fraction, _require_backend
from .t4_width2_polyhedral_s3 import exact_dot


ExactRow = tuple[Fraction, ...]


class StudentRatioPlaneRefusal(ValueError):
    """The requested planar probability packet is ill-typed."""


class StudentRatioPlaneResidual(AssertionError):
    """An exact cone/incidence/probability identity failed."""


@dataclass(frozen=True)
class StudentRatioPlaneGeometry:
    """Exact homogeneous cone of one rational planar polyhedron."""

    rows: tuple[ExactRow, ...]
    witness: ExactRow
    row_rank: int
    lineality_dimension: int
    rays: tuple[ExactRow, ...]
    true_facets: tuple[ExactRow, ...]
    edges: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class StudentRatioPlaneMass:
    """Outward probability of one rational planar polyhedron."""

    geometry: StudentRatioPlaneGeometry
    lower: Fraction
    upper: Fraction
    precision_dps: int
    method: str

    @property
    def rows(self) -> tuple[ExactRow, ...]:
        return self.geometry.rows

    @property
    def witness(self) -> ExactRow:
        return self.geometry.witness

    @property
    def row_rank(self) -> int:
        return self.geometry.row_rank

    @property
    def lineality_dimension(self) -> int:
        return self.geometry.lineality_dimension

    @property
    def rays(self) -> tuple[ExactRow, ...]:
        return self.geometry.rays

    @property
    def true_facets(self) -> tuple[ExactRow, ...]:
        return self.geometry.true_facets

    @property
    def edges(self) -> tuple[tuple[int, int, int], ...]:
        return self.geometry.edges


@dataclass(frozen=True)
class StudentRatioPlaneBoundarySegment:
    """One canonical signed geodesic segment after union cancellation."""

    left: ExactRow
    right: ExactRow
    projective_plane: ExactRow
    coefficient: int


@dataclass(frozen=True)
class StudentRatioPlaneBoundaryMass:
    """Outward mass of a cell union from its cancelled boundary chain."""

    segments: tuple[StudentRatioPlaneBoundarySegment, ...]
    raw_edge_occurrences: int
    refined_segments: int
    cancelled_segments: int
    lower: Fraction
    upper: Fraction
    precision_dps: int
    method: str


def _cross(left: ExactRow, right: ExactRow) -> ExactRow:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _primitive(values: Sequence[Fraction]) -> ExactRow:
    row = tuple(Fraction(value) for value in values)
    denominator = math.lcm(*(value.denominator for value in row))
    integers = tuple(
        value.numerator * (denominator // value.denominator) for value in row
    )
    divisor = math.gcd(*(abs(value) for value in integers))
    if divisor == 0:
        raise StudentRatioPlaneResidual("a proposed projective ray is zero")
    return tuple(Fraction(value // divisor) for value in integers)


def _oriented_ray(candidate: ExactRow, rows: tuple[ExactRow, ...]) -> ExactRow | None:
    values = tuple(exact_dot(row, candidate) for row in rows)
    if all(value >= 0 for value in values):
        return _primitive(candidate)
    if all(value <= 0 for value in values):
        return _primitive(tuple(-value for value in candidate))
    return None


def _pair_coordinates(
    row: ExactRow,
    left: ExactRow,
    right: ExactRow,
) -> tuple[Fraction, Fraction]:
    pivots = next(
        (
            (first, second)
            for first in range(3)
            for second in range(first + 1, 3)
            if left[first] * right[second] - left[second] * right[first]
        ),
        None,
    )
    if pivots is None:
        raise StudentRatioPlaneResidual("two proposed row-space generators are dependent")
    first, second = pivots
    determinant = left[first] * right[second] - left[second] * right[first]
    a = (row[first] * right[second] - row[second] * right[first]) / determinant
    b = (left[first] * row[second] - left[second] * row[first]) / determinant
    if tuple(a * x + b * y for x, y in zip(left, right, strict=True)) != row:
        raise StudentRatioPlaneResidual("one row left its exact rank-two span")
    return a, b


def _rank_two_true_facets(rows: tuple[ExactRow, ...]) -> tuple[ExactRow, ExactRow]:
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1 :]:
            if matrix_rank(qmatrix((left, right), n_cols=3)) != 2:
                continue
            if all(
                min(_pair_coordinates(row, left, right)) >= 0 for row in rows
            ):
                return left, right
            if all(
                min(_pair_coordinates(row, right, left)) >= 0 for row in rows
            ):
                return right, left
    raise StudentRatioPlaneResidual("a rank-two dual cone has no exact extreme pair")


def _pointed_facets_edges(
    rows: tuple[ExactRow, ...],
    ray_packet: tuple[ExactRow, ...],
) -> tuple[tuple[ExactRow, ...], tuple[tuple[int, int, int], ...]]:
    """Recover canonical facets/edges from a known exact extreme-ray packet."""

    if len(ray_packet) < 3 or matrix_rank(qmatrix(ray_packet, n_cols=3)) != 3:
        raise StudentRatioPlaneResidual("a pointed planar cone lost its extreme rays")

    facets = []
    edge_by_pair: dict[tuple[int, int], int] = {}
    for row in rows:
        active = tuple(
            index for index, ray in enumerate(ray_packet) if exact_dot(row, ray) == 0
        )
        if len(active) < 2:
            continue
        active_rows = tuple(ray_packet[index] for index in active)
        if matrix_rank(qmatrix(active_rows, n_cols=3)) != 2:
            continue
        if len(active) != 2:
            raise StudentRatioPlaneResidual("one R3 facet has more than two extreme rays")
        pair = tuple(sorted(active))
        if pair in edge_by_pair:
            raise StudentRatioPlaneResidual("two oriented facets own one polygon edge")
        edge_by_pair[pair] = len(facets)
        facets.append(row)
    facet_packet = tuple(facets)
    if len(facet_packet) != len(ray_packet):
        raise StudentRatioPlaneResidual("a pointed spherical polygon has broken V=E")

    adjacency: dict[int, list[int]] = {index: [] for index in range(len(ray_packet))}
    for left, right in edge_by_pair:
        adjacency[left].append(right)
        adjacency[right].append(left)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        raise StudentRatioPlaneResidual("a spherical polygon boundary is not two-regular")
    seen = {0}
    stack = [0]
    while stack:
        current = stack.pop()
        for neighbor in adjacency[current]:
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    if len(seen) != len(ray_packet):
        raise StudentRatioPlaneResidual("a spherical polygon boundary is disconnected")
    edges = tuple(
        sorted((left, right, facet) for (left, right), facet in edge_by_pair.items())
    )
    return facet_packet, edges


def _pointed_packet(
    rows: tuple[ExactRow, ...],
) -> tuple[tuple[ExactRow, ...], tuple[ExactRow, ...], tuple[tuple[int, int, int], ...]]:
    rays = set()
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1 :]:
            candidate = _cross(left, right)
            if not any(candidate):
                continue
            oriented = _oriented_ray(candidate, rows)
            if oriented is not None:
                rays.add(oriented)
    ray_packet = tuple(sorted(rays))
    facet_packet, edges = _pointed_facets_edges(rows, ray_packet)
    return ray_packet, facet_packet, edges


def _canonical_rows(rows: Iterable[Sequence[Any]], witness: ExactRow) -> tuple[ExactRow, ...]:
    result = tuple(
        sorted(
            {
                canonical_oriented_row_nd(row, dimension=3)
                for row in rows
            }
        )
    )
    if not result:
        raise StudentRatioPlaneRefusal("a planar polyhedron needs at least one halfspace")
    if any(exact_dot(row, witness) <= 0 for row in result):
        raise StudentRatioPlaneRefusal("the declared planar witness is not strict")
    return result


def _strict_witness_from_equalities(
    equalities: tuple[ExactRow, ...],
    rows: tuple[ExactRow, ...],
) -> ExactRow | None:
    system = LinearSystem(3)
    for row in equalities:
        system.add_row({index: value for index, value in enumerate(row)}, Fraction(1))
    solution = system.solve()
    if not solution.solvable or solution.particular is None:
        raise StudentRatioPlaneResidual("a low-rank planar dual has no affine section")
    point = solution.particular
    if point[2] <= 0:
        direction = next(
            (row for row in solution.kernel_basis if row[2]),
            None,
        )
        if direction is None:
            return None
        parameter = (Fraction(1) - point[2]) / direction[2]
        point = tuple(
            value + parameter * delta
            for value, delta in zip(point, direction, strict=True)
        )
    if point[2] <= 0 or any(exact_dot(row, point) <= 0 for row in rows):
        return None
    return tuple(value / point[2] for value in point)


def _edge_even_moment_sum(left: ExactRow, right: ExactRow) -> Any:
    left_norm = iv.sqrt(sum((_iv_fraction(value * value) for value in left), iv.mpf(0)))
    right_norm = iv.sqrt(sum((_iv_fraction(value * value) for value in right), iv.mpf(0)))
    cosine = _iv_fraction(exact_dot(left, right)) / (left_norm * right_norm)
    cross = _cross(left, right)
    sine = iv.sqrt(sum((_iv_fraction(value * value) for value in cross), iv.mpf(0))) / (
        left_norm * right_norm
    )
    theta = iv.atan2(sine, cosine)
    z0 = _iv_fraction(left[2]) / left_norm
    z1 = _iv_fraction(right[2]) / right_norm
    derivative0 = (z1 - cosine * z0) / sine
    derivative1 = -z0 * sine + derivative0 * cosine
    radial = z0 * z0 + derivative0 * derivative0
    moments = [theta]
    for degree in (2, 4, 6):
        boundary = z1 ** (degree - 1) * derivative1 - z0 ** (degree - 1) * derivative0
        moments.append(
            iv.mpf(degree - 1) / iv.mpf(degree) * radial * moments[-1]
            - boundary / iv.mpf(degree)
        )
    return sum(moments, iv.mpf(0))


def _circle_even_moment_sum(row: ExactRow, *, full: bool) -> Any:
    norm_square = sum((value * value for value in row), Fraction(0))
    radial = Fraction(1) - row[2] * row[2] / norm_square
    if not 0 <= radial <= 1:
        raise StudentRatioPlaneResidual("a great-circle vertical amplitude is invalid")
    multiplier = iv.mpf(2 if full else 1) * iv.pi
    result = iv.mpf(0)
    for degree in (0, 2, 4, 6):
        coefficient = Fraction(math.comb(degree, degree // 2), 1 << degree)
        result += multiplier * _iv_fraction(coefficient * radial ** (degree // 2))
    return result


def _probability_interval(
    rows: tuple[ExactRow, ...],
    row_rank: int,
    rays: tuple[ExactRow, ...],
    true_facets: tuple[ExactRow, ...],
    edges: tuple[tuple[int, int, int], ...],
) -> Any:
    boundary = iv.mpf(0)
    if row_rank == 1:
        row = true_facets[0]
        norm = iv.sqrt(_iv_fraction(sum((value * value for value in row), Fraction(0))))
        boundary += _iv_fraction(row[2]) / norm * _circle_even_moment_sum(row, full=True)
    elif row_rank == 2:
        for row in true_facets:
            norm = iv.sqrt(_iv_fraction(sum((value * value for value in row), Fraction(0))))
            boundary += _iv_fraction(row[2]) / norm * _circle_even_moment_sum(row, full=False)
    elif row_rank == 3:
        for left, right, facet in edges:
            row = true_facets[facet]
            norm = iv.sqrt(_iv_fraction(sum((value * value for value in row), Fraction(0))))
            boundary += (
                _iv_fraction(row[2])
                / norm
                * _edge_even_moment_sum(rays[left], rays[right])
            )
    else:  # pragma: no cover - exact rank invariant
        raise StudentRatioPlaneResidual("a planar cone has impossible row rank")
    return boundary / (iv.mpf(2) * iv.pi)


def form_student_ratio_plane(
    rows: Sequence[Sequence[Any]],
    *,
    witness: Sequence[Any],
 ) -> StudentRatioPlaneGeometry:
    """Form one exact planar cone before any transcendental valuation.

    ``rows`` are homogeneous coefficients ``(a,b,c)`` for affine inequalities
    ``a*q_0+b*q_1+c >= 0``.  The upper-hemisphere row ``(0,0,1)`` is inserted
    automatically.  ``witness`` is a strict affine point ``(q_0,q_1,1)`` and
    prevents any numerical feasibility or orientation decision.
    """

    point = tuple(Fraction(value) for value in witness)
    if len(point) != 3 or point[2] <= 0:
        raise StudentRatioPlaneRefusal("a planar Student packet has an invalid witness")
    body = _canonical_rows(tuple(rows) + ((Fraction(0), Fraction(0), Fraction(1)),), point)
    row_rank = matrix_rank(qmatrix(body, n_cols=3))
    if row_rank == 1:
        true_facets = (body[0],)
        rays: tuple[ExactRow, ...] = ()
        edges: tuple[tuple[int, int, int], ...] = ()
    elif row_rank == 2:
        true_facets = _rank_two_true_facets(body)
        line = _primitive(_cross(true_facets[0], true_facets[1]))
        rays = tuple(sorted((line, tuple(-value for value in line))))
        edges = ((0, 1, 0), (0, 1, 1))
    elif row_rank == 3:
        rays, true_facets, edges = _pointed_packet(body)
    else:
        raise StudentRatioPlaneResidual("a planar Student cone has zero row rank")

    return StudentRatioPlaneGeometry(
        rows=body,
        witness=point,
        row_rank=row_rank,
        lineality_dimension=3 - row_rank,
        rays=rays,
        true_facets=true_facets,
        edges=edges,
    )


def try_form_student_ratio_plane(
    rows: Sequence[Sequence[Any]],
) -> StudentRatioPlaneGeometry | None:
    """Form a full-dimensional affine cell, or return ``None`` if it is empty.

    The caller supplies already-oriented inequalities.  Exact ray formation
    constructs a strict witness, so feasibility is not delegated to a
    numerical optimizer.
    """

    body = tuple(
        sorted(
            {
                canonical_oriented_row_nd(row, dimension=3)
                for row in tuple(rows) + ((Fraction(0), Fraction(0), Fraction(1)),)
            }
        )
    )
    row_rank = matrix_rank(qmatrix(body, n_cols=3))
    if row_rank == 1:
        true_facets = (body[0],)
        witness = _strict_witness_from_equalities(true_facets, body)
        if witness is None:
            return None
        rays: tuple[ExactRow, ...] = ()
        edges: tuple[tuple[int, int, int], ...] = ()
    elif row_rank == 2:
        try:
            true_facets = _rank_two_true_facets(body)
        except StudentRatioPlaneResidual:
            return None
        witness = _strict_witness_from_equalities(true_facets, body)
        if witness is None:
            return None
        line = _primitive(_cross(true_facets[0], true_facets[1]))
        rays = tuple(sorted((line, tuple(-value for value in line))))
        edges = ((0, 1, 0), (0, 1, 1))
    elif row_rank == 3:
        try:
            rays, true_facets, edges = _pointed_packet(body)
        except StudentRatioPlaneResidual as error:
            if "lost its extreme rays" in str(error):
                return None
            raise
        total = tuple(
            sum((ray[index] for ray in rays), Fraction(0)) for index in range(3)
        )
        if total[2] <= 0 or any(exact_dot(row, total) <= 0 for row in body):
            return None
        witness = tuple(value / total[2] for value in total)
    else:
        return None
    return StudentRatioPlaneGeometry(
        rows=body,
        witness=witness,
        row_rank=row_rank,
        lineality_dimension=3 - row_rank,
        rays=rays,
        true_facets=true_facets,
        edges=edges,
    )


def clip_student_ratio_plane_geometry(
    geometry: StudentRatioPlaneGeometry,
    row: Sequence[Any],
) -> StudentRatioPlaneGeometry | None:
    """Intersect one full-dimensional planar cone by one exact halfspace.

    The generic constructor discovers extreme rays by testing every pair of
    accumulated rows.  A pointed cone already exposes the only edges which a
    new halfspace can cross, so this update keeps admitted rays and forms at
    most two new edge intersections.  Canonical rows, rays, facets, edges,
    and the strict witness are rebuilt exactly as in
    :func:`try_form_student_ratio_plane`.

    Low-rank inputs retain the generic fallback; the M16 truth/activation
    atoms are pointed before target margins are added.
    """

    offered = canonical_oriented_row_nd(row, dimension=3)
    if offered in geometry.rows:
        return geometry
    if geometry.row_rank != 3:
        return try_form_student_ratio_plane(geometry.rows + (offered,))
    body = tuple(sorted(set(geometry.rows + (offered,))))
    values = tuple(exact_dot(offered, ray) for ray in geometry.rays)
    if all(value >= 0 for value in values):
        ray_packet = geometry.rays
    elif not any(value > 0 for value in values):
        # Only a lower-dimensional face can remain; the direct-correct owner
        # admits full-dimensional probability cells only.
        return None
    else:
        rays = {
            ray for ray, value in zip(geometry.rays, values, strict=True) if value >= 0
        }
        for left_index, right_index, facet_index in geometry.edges:
            left_value = values[left_index]
            right_value = values[right_index]
            if left_value * right_value >= 0:
                continue
            candidate = _cross(geometry.true_facets[facet_index], offered)
            oriented = _oriented_ray(candidate, body)
            if oriented is None:
                raise StudentRatioPlaneResidual(
                    "one incrementally clipped edge lost its exact intersection ray"
                )
            rays.add(oriented)
        ray_packet = tuple(sorted(rays))
        if len(ray_packet) < 3 or matrix_rank(qmatrix(ray_packet, n_cols=3)) != 3:
            return None

    try:
        true_facets, edges = _pointed_facets_edges(body, ray_packet)
    except StudentRatioPlaneResidual as error:
        if "lost its extreme rays" in str(error):
            return None
        raise
    total = tuple(
        sum((ray[index] for ray in ray_packet), Fraction(0)) for index in range(3)
    )
    if total[2] <= 0 or any(exact_dot(candidate, total) <= 0 for candidate in body):
        return None
    witness = tuple(value / total[2] for value in total)
    return StudentRatioPlaneGeometry(
        rows=body,
        witness=witness,
        row_rank=3,
        lineality_dimension=0,
        rays=ray_packet,
        true_facets=true_facets,
        edges=edges,
    )


def student_ratio_plane_geometry_mass(
    geometry: StudentRatioPlaneGeometry,
    *,
    precision_dps: int = 70,
) -> StudentRatioPlaneMass:
    """Value one already-formed exact planar cone."""

    if precision_dps < 30:
        raise StudentRatioPlaneRefusal("a planar Student precision is too small")

    _require_backend()
    old_precision = iv.dps
    try:
        iv.dps = int(precision_dps)
        probability = _probability_interval(
            geometry.rows,
            geometry.row_rank,
            geometry.rays,
            geometry.true_facets,
            geometry.edges,
        )
        lower, upper = _bounds(probability)
    finally:
        iv.dps = old_precision
    # Intersect the outward transcendental enclosure with the independently
    # exact probability codomain.  In particular, the whole-plane control
    # naturally straddles one by one final directed-rounding ulp.
    lower = max(Fraction(0), lower)
    upper = min(Fraction(1), upper)
    if lower > upper:
        raise StudentRatioPlaneResidual("the planar Student mass missed [0,1]")
    return StudentRatioPlaneMass(
        geometry=geometry,
        lower=lower,
        upper=upper,
        precision_dps=int(precision_dps),
        method="exact rational spherical polygon + outward z7 geodesic boundary moments",
    )


def student_ratio_plane_mass(
    rows: Sequence[Sequence[Any]],
    *,
    witness: Sequence[Any],
    precision_dps: int = 70,
) -> StudentRatioPlaneMass:
    """Form and value one rational planar polyhedron."""

    return student_ratio_plane_geometry_mass(
        form_student_ratio_plane(rows, witness=witness),
        precision_dps=precision_dps,
    )


def _student_ratio_plane_boundary_action(
    weighted_cells: Sequence[tuple[StudentRatioPlaneGeometry, int]],
    *,
    precision_dps: int = 70,
    require_unit_boundary: bool,
    clip_probability: bool,
) -> StudentRatioPlaneBoundaryMass:
    """Value an exact signed pointed-cell chain after edge cancellation.

    Different cells may subdivide the same geodesic edge differently.  The
    routine therefore refines every occurrence by all exact ray endpoints on
    its projective plane before adding oriented coefficients.  Opposite
    inward rows then cancel literally.
    """

    packet = tuple((cell, int(coefficient)) for cell, coefficient in weighted_cells)
    if (
        not packet
        or precision_dps < 30
        or any(not coefficient or cell.row_rank != 3 for cell, coefficient in packet)
    ):
        raise StudentRatioPlaneRefusal(
            "a boundary-chain valuation needs nonempty pointed planar cells"
        )
    occurrences: dict[ExactRow, list[tuple[ExactRow, ExactRow, int]]] = defaultdict(list)
    points: dict[ExactRow, set[ExactRow]] = defaultdict(set)
    raw_edges = 0
    for cell, cell_coefficient in packet:
        for left_index, right_index, facet_index in cell.edges:
            left = cell.rays[left_index]
            right = cell.rays[right_index]
            row = cell.true_facets[facet_index]
            plane = signless_projective_row_nd(row, dimension=3)
            sign = 1 if row == plane else -1
            occurrences[plane].append((left, right, sign * cell_coefficient))
            points[plane].update((left, right))
            raw_edges += 1

    coefficients: Counter[tuple[ExactRow, ExactRow, ExactRow]] = Counter()
    refined = 0
    for plane, edges in occurrences.items():
        candidates = points[plane]
        equator = plane[0] == 0 and plane[1] == 0
        ordered: tuple[ExactRow, ...] = ()
        positions: dict[ExactRow, int] = {}
        if not equator:
            equator_axis = _primitive((plane[1], -plane[0], Fraction(0)))
            upper_axis = _primitive(_cross(equator_axis, plane))

            def upper_key(point: ExactRow) -> tuple[int, Fraction, ExactRow]:
                a, b = _pair_coordinates(point, equator_axis, upper_axis)
                if b < 0:
                    raise StudentRatioPlaneResidual(
                        "one plane ray left the upper great semicircle"
                    )
                if b == 0:
                    return (0 if a < 0 else 2, Fraction(0), point)
                return (1, a / b, point)

            ordered = tuple(sorted(candidates, key=upper_key))
            positions = {point: index for index, point in enumerate(ordered)}
        else:
            def equator_compare(left: ExactRow, right: ExactRow) -> int:
                def half(point: ExactRow) -> int:
                    return int(point[1] < 0 or (point[1] == 0 and point[0] < 0))

                left_half = half(left)
                right_half = half(right)
                if left_half != right_half:
                    return -1 if left_half < right_half else 1
                cross = left[0] * right[1] - left[1] * right[0]
                if cross:
                    return -1 if cross > 0 else 1
                return (left > right) - (left < right)

            ordered = tuple(sorted(candidates, key=cmp_to_key(equator_compare)))
            positions = {point: index for index, point in enumerate(ordered)}
        for left, right, sign in edges:
            if not equator:
                first_index, second_index = sorted((positions[left], positions[right]))
                interior_points = ordered[first_index : second_index + 1]
            else:
                # The equator is a circle rather than an ordered semicircle;
                # retain the exact positive-span test only on this one plane.
                interior = []
                for point in candidates:
                    a, b = _pair_coordinates(point, left, right)
                    if a >= 0 and b >= 0:
                        interior.append((None if a == 0 else b / a, point))
                interior.sort(
                    key=lambda item: (
                        item[0] is None,
                        Fraction(0) if item[0] is None else item[0],
                        item[1],
                    )
                )
                interior_points = tuple(point for _ratio, point in interior)
            if len(interior_points) < 2 or {
                interior_points[0],
                interior_points[-1],
            } != {left, right}:
                raise StudentRatioPlaneResidual("one geodesic edge failed exact refinement")
            for first, second in zip(interior_points, interior_points[1:]):
                key = (min(first, second), max(first, second), plane)
                coefficients[key] += sign
                refined += 1

    segments = tuple(
        StudentRatioPlaneBoundarySegment(left, right, plane, coefficient)
        for (left, right, plane), coefficient in sorted(coefficients.items())
        if coefficient
    )
    if require_unit_boundary and any(abs(segment.coefficient) != 1 for segment in segments):
        raise StudentRatioPlaneResidual("a planar union boundary has nonunit multiplicity")

    _require_backend()
    old_precision = iv.dps
    try:
        iv.dps = int(precision_dps)
        boundary = iv.mpf(0)
        for segment in segments:
            norm = iv.sqrt(
                _iv_fraction(
                    sum(
                        (value * value for value in segment.projective_plane),
                        Fraction(0),
                    )
                )
            )
            boundary += (
                iv.mpf(segment.coefficient)
                * _iv_fraction(segment.projective_plane[2])
                / norm
                * _edge_even_moment_sum(segment.left, segment.right)
            )
        probability = boundary / (iv.mpf(2) * iv.pi)
        lower, upper = _bounds(probability)
    finally:
        iv.dps = old_precision
    if clip_probability:
        lower = max(Fraction(0), lower)
        upper = min(Fraction(1), upper)
    if lower > upper:
        raise StudentRatioPlaneResidual("the planar boundary chain missed [0,1]")
    return StudentRatioPlaneBoundaryMass(
        segments=segments,
        raw_edge_occurrences=raw_edges,
        refined_segments=refined,
        cancelled_segments=sum(coefficient == 0 for coefficient in coefficients.values()),
        lower=lower,
        upper=upper,
        precision_dps=int(precision_dps),
        method="exact refined signed boundary chain + outward z7 geodesic moments",
    )


def student_ratio_plane_boundary_mass(
    cells: Sequence[StudentRatioPlaneGeometry],
    *,
    precision_dps: int = 70,
) -> StudentRatioPlaneBoundaryMass:
    """Value a disjoint pointed-cell union after exact internal-edge cancellation."""

    return _student_ratio_plane_boundary_action(
        tuple((cell, 1) for cell in cells),
        precision_dps=precision_dps,
        require_unit_boundary=True,
        clip_probability=True,
    )


def student_ratio_plane_signed_boundary_mass(
    weighted_cells: Sequence[tuple[StudentRatioPlaneGeometry, int]],
    *,
    precision_dps: int = 70,
) -> StudentRatioPlaneBoundaryMass:
    """Value an integer-weighted planar cell chain with exact edge refinement."""

    return _student_ratio_plane_boundary_action(
        weighted_cells,
        precision_dps=precision_dps,
        require_unit_boundary=False,
        clip_probability=False,
    )


__all__ = [
    "StudentRatioPlaneBoundaryMass",
    "StudentRatioPlaneBoundarySegment",
    "StudentRatioPlaneGeometry",
    "StudentRatioPlaneMass",
    "StudentRatioPlaneRefusal",
    "StudentRatioPlaneResidual",
    "clip_student_ratio_plane_geometry",
    "form_student_ratio_plane",
    "student_ratio_plane_boundary_mass",
    "student_ratio_plane_geometry_mass",
    "student_ratio_plane_mass",
    "student_ratio_plane_signed_boundary_mass",
    "try_form_student_ratio_plane",
]
