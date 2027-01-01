"""Dimension-generic exact central polyhedral cones with lineality.

The R4 and R5 construction checkers historically owned separate pointed-cone
engines.  Recurrent activation lifting is not dimension-specific, so this
module owns the common exact geometry used from R4 onward:

* primitive rational H rows and signless projective planes;
* exact essentialization by the common lineality space;
* rank-``r-1`` kernel lines from signed maximal minors in the essential
  quotient;
* bit-packed sign incidences shared by every chamber of one fixed
  arrangement; and
* exact full-dimensional chamber, witness, and true-facet formation.

No floating-point feasibility test, sampled direction, or dimension-specific
polyhedral package enters the construction.  A nonessential arrangement is
not treated as empty: its pointed quotient and exact lineality basis are both
retained.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from verification_kernel.atlas.linear_packets import LinearSystem, matrix_rank, qmatrix
from .simplicial_s3 import ExactRow, ExactRows, _primitive_vector
from .t4_width2_polyhedral_s3 import exact_dot


class ExactPolyhedralRefusal(ValueError):
    """The offered rows do not define the declared exact construction."""


class ExactPolyhedralResidual(AssertionError):
    """A dimension-generic exact polyhedral identity failed."""


@dataclass(frozen=True)
class ExactTrueFacet:
    """One irredundant H row and its incident quotient-ray indices."""

    row_index: int
    row: ExactRow
    ray_indices: tuple[int, ...]


@dataclass(frozen=True)
class ExactPolyhedralCone:
    """One full-dimensional rational cone, possibly with lineality.

    ``quotient_rays`` are canonical representatives in the coordinate
    complement selected by ``pivot_columns``.  Together with
    ``lineality_basis`` they generate the complete cone.  Facet ray indices
    refer to this quotient-ray roster.
    """

    dimension: int
    essential_dimension: int
    pivot_columns: tuple[int, ...]
    rows: ExactRows
    quotient_rays: ExactRows
    lineality_basis: ExactRows
    witness: ExactRow
    true_facets: tuple[ExactTrueFacet, ...]

    @property
    def rays(self) -> ExactRows:
        """Compatibility alias for pointed callers."""

        return self.quotient_rays

    @property
    def pointed(self) -> bool:
        return not self.lineality_basis


@dataclass(frozen=True)
class ExactKernelCandidate:
    """One signless quotient-ray line and its exact H-sign masks."""

    ray: ExactRow
    positive_mask: int
    negative_mask: int


@dataclass(frozen=True)
class ExactKernelTable:
    """Exact fixed-arrangement arithmetic shared across oriented chambers."""

    dimension: int
    essential_dimension: int
    projective_rows: ExactRows
    pivot_columns: tuple[int, ...]
    lineality_basis: ExactRows
    candidates: tuple[ExactKernelCandidate, ...]
    rank_keys: int
    rank_deficient_keys: int


@dataclass(frozen=True)
class ExactAdjacencyConeFormation:
    """One pointed cone recovered by exact extreme-ray adjacency traversal."""

    cone: ExactPolyhedralCone
    seed_rays: ExactRows
    adjacency: tuple[tuple[int, int], ...]
    processed_rank_two_flats: int


def _as_fraction(value: Any) -> Fraction:
    if isinstance(value, bool):
        raise ExactPolyhedralRefusal("boolean H coefficients are forbidden")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    raise ExactPolyhedralRefusal("H coefficients must be integers or Fractions")


def _dimension(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ExactPolyhedralRefusal("ambient dimension must be a positive integer")
    return value


def canonical_oriented_row_nd(
    row: Sequence[Any],
    *,
    dimension: int | None = None,
) -> ExactRow:
    """Primitive-normalize one nonzero row while retaining orientation."""

    body = tuple(_as_fraction(value) for value in row)
    expected = _dimension(dimension) if dimension is not None else len(body)
    if len(body) != expected:
        raise ExactPolyhedralRefusal("an H row has the wrong ambient dimension")
    if not any(body):
        raise ExactPolyhedralRefusal("zero rows do not own walls")
    return _primitive_vector(body)


def signless_projective_row_nd(
    row: Sequence[Any],
    *,
    dimension: int | None = None,
) -> ExactRow:
    """Return the canonical unoriented projective representative of a row."""

    primitive = canonical_oriented_row_nd(row, dimension=dimension)
    first = next(value for value in primitive if value)
    return primitive if first > 0 else tuple(-value for value in primitive)


def canonical_h_rows_nd(
    rows: Sequence[Sequence[Any]],
    *,
    dimension: int,
    allow_empty: bool = False,
) -> ExactRows:
    """Primitive-normalize rows and remove positive-proportional duplicates."""

    ambient = _dimension(dimension)
    result: list[ExactRow] = []
    for row in rows:
        body = tuple(_as_fraction(value) for value in row)
        if len(body) != ambient:
            raise ExactPolyhedralRefusal("an H row has the wrong ambient dimension")
        if not any(body):
            continue
        primitive = _primitive_vector(body)
        if primitive not in result:
            result.append(primitive)
    if not result and not allow_empty:
        raise ExactPolyhedralRefusal("an H roster cannot be empty")
    return tuple(result)


def _pivot_columns(rows: ExactRows, dimension: int) -> tuple[int, ...]:
    """Choose a deterministic coordinate complement to the common kernel."""

    rank = matrix_rank(qmatrix(rows, n_cols=dimension)) if rows else 0
    selected: list[int] = []
    current = 0
    for column in range(dimension):
        trial = selected + [column]
        restricted = tuple(tuple(row[index] for index in trial) for row in rows)
        trial_rank = matrix_rank(qmatrix(restricted, n_cols=len(trial)))
        if trial_rank > current:
            selected.append(column)
            current = trial_rank
        if current == rank:
            break
    if current != rank:
        raise ExactPolyhedralResidual("coordinate essentialization lost row rank")
    return tuple(selected)


def _lineality_basis(rows: ExactRows, dimension: int) -> ExactRows:
    system = LinearSystem(dimension)
    for row in rows:
        system.add_row(
            {index: value for index, value in enumerate(row) if value},
            Fraction(0),
        )
    solution = system.solve()
    if not solution.solvable:
        raise ExactPolyhedralResidual("a homogeneous H system is not solvable")
    result = tuple(
        sorted(
            signless_projective_row_nd(vector, dimension=dimension)
            for vector in solution.kernel_basis
        )
    )
    if not all(exact_dot(row, vector) == 0 for row in rows for vector in result):
        raise ExactPolyhedralResidual("a lineality vector left the common H kernel")
    return result


def _det_integer(rows: Sequence[Sequence[int]]) -> int:
    """Fraction-free exact determinant with deterministic row pivoting."""

    size = len(rows)
    if any(len(row) != size for row in rows):
        raise ExactPolyhedralRefusal("an exact determinant requires a square matrix")
    if size == 0:
        return 1
    matrix = [list(row) for row in rows]
    sign = 1
    previous = 1
    for pivot_index in range(size - 1):
        pivot_row = next(
            (index for index in range(pivot_index, size) if matrix[index][pivot_index]),
            None,
        )
        if pivot_row is None:
            return 0
        if pivot_row != pivot_index:
            matrix[pivot_index], matrix[pivot_row] = (
                matrix[pivot_row],
                matrix[pivot_index],
            )
            sign = -sign
        pivot = matrix[pivot_index][pivot_index]
        for row in range(pivot_index + 1, size):
            for column in range(pivot_index + 1, size):
                numerator = (
                    matrix[row][column] * pivot
                    - matrix[row][pivot_index] * matrix[pivot_index][column]
                )
                if numerator % previous:
                    raise ExactPolyhedralResidual(
                        "fraction-free determinant division was not exact"
                    )
                matrix[row][column] = numerator // previous
        previous = pivot
        for row in range(pivot_index + 1, size):
            matrix[row][pivot_index] = 0
    return sign * matrix[-1][-1]


def _maximal_minor_kernel(rows: ExactRows, dimension: int) -> ExactRow | None:
    """Kernel of ``dimension-1`` integer rows by signed maximal minors."""

    if len(rows) != dimension - 1 or any(len(row) != dimension for row in rows):
        raise ExactPolyhedralRefusal("a maximal-minor kernel has the wrong shape")
    integers: list[tuple[int, ...]] = []
    for row in rows:
        if any(value.denominator != 1 for value in row):
            raise ExactPolyhedralRefusal("canonical projective rows must be integral")
        integers.append(tuple(value.numerator for value in row))
    minors = tuple(
        _det_integer(
            tuple(
                tuple(value for index, value in enumerate(row) if index != column)
                for row in integers
            )
        )
        for column in range(dimension)
    )
    candidate = tuple(
        Fraction(value if column % 2 == 0 else -value)
        for column, value in enumerate(minors)
    )
    if not any(candidate):
        return None
    result = signless_projective_row_nd(candidate, dimension=dimension)
    if not all(exact_dot(row, result) == 0 for row in rows):
        raise ExactPolyhedralResidual("a maximal-minor kernel left its owner rows")
    return result


def _lift_essential_ray(
    ray: ExactRow,
    pivot_columns: tuple[int, ...],
    dimension: int,
) -> ExactRow:
    result = [Fraction(0)] * dimension
    for coordinate, value in zip(pivot_columns, ray, strict=True):
        result[coordinate] = value
    return tuple(result)


def exact_kernel_table_nd(
    rows: Sequence[Sequence[Any]],
    *,
    dimension: int,
) -> ExactKernelTable:
    """Build the exact essential kernel/sign table for one H universe."""

    ambient = _dimension(dimension)
    body = canonical_h_rows_nd(rows, dimension=ambient, allow_empty=True)
    projective_rows = tuple(
        sorted({signless_projective_row_nd(row, dimension=ambient) for row in body})
    )
    pivots = _pivot_columns(projective_rows, ambient)
    essential = len(pivots)
    lineality = _lineality_basis(projective_rows, ambient)
    if len(lineality) != ambient - essential:
        raise ExactPolyhedralResidual("row rank and lineality dimension disagree")
    if essential == 0:
        return ExactKernelTable(
            dimension=ambient,
            essential_dimension=0,
            projective_rows=projective_rows,
            pivot_columns=pivots,
            lineality_basis=lineality,
            candidates=(),
            rank_keys=0,
            rank_deficient_keys=0,
        )

    essential_rows = tuple(
        tuple(row[column] for column in pivots) for row in projective_rows
    )
    lines: dict[ExactRow, tuple[int, int]] = {}
    rank_keys = 0
    deficient = 0
    for owner_indices in combinations(range(len(projective_rows)), essential - 1):
        owner_rows = tuple(essential_rows[index] for index in owner_indices)
        candidate = _maximal_minor_kernel(owner_rows, essential)
        if candidate is None:
            deficient += 1
            continue
        rank_keys += 1
        lifted = _lift_essential_ray(candidate, pivots, ambient)
        positive = 0
        negative = 0
        for index, row in enumerate(projective_rows):
            value = exact_dot(row, lifted)
            if value > 0:
                positive |= 1 << index
            elif value < 0:
                negative |= 1 << index
        if not (positive or negative) or positive & negative:
            raise ExactPolyhedralResidual("a kernel line has an invalid sign packet")
        previous = lines.get(lifted)
        if previous is not None and previous != (positive, negative):
            raise ExactPolyhedralResidual("one kernel line has two sign packets")
        lines[lifted] = (positive, negative)

    candidates = tuple(
        ExactKernelCandidate(ray, signs[0], signs[1])
        for ray, signs in sorted(lines.items())
    )
    return ExactKernelTable(
        dimension=ambient,
        essential_dimension=essential,
        projective_rows=projective_rows,
        pivot_columns=pivots,
        lineality_basis=lineality,
        candidates=candidates,
        rank_keys=rank_keys,
        rank_deficient_keys=deficient,
    )


def _oriented_rows(
    rows: ExactRows,
    table: ExactKernelTable,
) -> tuple[int, ...]:
    row_keys = {signless_projective_row_nd(row, dimension=table.dimension) for row in rows}
    if len(row_keys) != len(rows):
        raise ExactPolyhedralRefusal(
            "a strict chamber contains both orientations of one H plane"
        )
    if row_keys != set(table.projective_rows):
        raise ExactPolyhedralRefusal("a chamber H universe differs from its kernel table")
    orientations: dict[ExactRow, int] = {}
    for row in rows:
        projective = signless_projective_row_nd(row, dimension=table.dimension)
        if row == projective:
            orientations[projective] = 1
        elif row == tuple(-value for value in projective):
            orientations[projective] = -1
        else:
            raise ExactPolyhedralResidual("a chamber row is not a projective orientation")
    return tuple(orientations[row] for row in table.projective_rows)


def _feasible_quotient_rays(
    rows: ExactRows,
    table: ExactKernelTable,
) -> ExactRows:
    orientations = _oriented_rows(rows, table)
    negative_orientation = sum(
        1 << index for index, orientation in enumerate(orientations) if orientation < 0
    )
    all_rows = (1 << len(orientations)) - 1
    positive_orientation = all_rows ^ negative_orientation
    rays: set[ExactRow] = set()
    for candidate in table.candidates:
        if not (candidate.positive_mask & negative_orientation) and not (
            candidate.negative_mask & positive_orientation
        ):
            rays.add(candidate.ray)
            continue
        if not (candidate.positive_mask & positive_orientation) and not (
            candidate.negative_mask & negative_orientation
        ):
            rays.add(tuple(-value for value in candidate.ray))
    return tuple(sorted(rays))


def form_full_dimensional_cone_nd(
    rows: Sequence[Sequence[Any]],
    *,
    kernel_table: ExactKernelTable,
) -> ExactPolyhedralCone | None:
    """Form one exact full-dimensional chamber of a fixed H arrangement.

    The return value is full-dimensional in the declared ambient space.  If
    the arrangement is nonessential, its common lineality is restored in the
    result.  ``None`` means the offered orientation has no strict chamber;
    callers must retain its lower-only disposition when that matters.
    """

    ambient = kernel_table.dimension
    body = canonical_h_rows_nd(rows, dimension=ambient, allow_empty=True)
    if kernel_table.essential_dimension == 0:
        if body:
            raise ExactPolyhedralResidual("a rank-zero table carries nonzero H rows")
        zero = tuple(Fraction(0) for _ in range(ambient))
        return ExactPolyhedralCone(
            dimension=ambient,
            essential_dimension=0,
            pivot_columns=(),
            rows=(),
            quotient_rays=(),
            lineality_basis=kernel_table.lineality_basis,
            witness=zero,
            true_facets=(),
        )

    rays = _feasible_quotient_rays(body, kernel_table)
    essential_rays = tuple(
        tuple(ray[column] for column in kernel_table.pivot_columns) for ray in rays
    )
    rank = (
        matrix_rank(
            qmatrix(essential_rays, n_cols=kernel_table.essential_dimension)
        )
        if essential_rays
        else 0
    )
    if rank < kernel_table.essential_dimension:
        return None
    witness = tuple(
        sum((ray[coordinate] for ray in rays), Fraction(0))
        for coordinate in range(ambient)
    )
    if not all(exact_dot(row, witness) > 0 for row in body):
        raise ExactPolyhedralResidual("a full quotient cone lacks a strict witness")
    witness = _primitive_vector(witness)

    facets: list[ExactTrueFacet] = []
    essential = kernel_table.essential_dimension
    for row_index, row in enumerate(body):
        incident = tuple(
            index for index, ray in enumerate(rays) if exact_dot(row, ray) == 0
        )
        incident_rows = tuple(essential_rays[index] for index in incident)
        incident_rank = (
            matrix_rank(qmatrix(incident_rows, n_cols=essential))
            if incident_rows
            else 0
        )
        if incident_rank == essential - 1:
            facets.append(
                ExactTrueFacet(row_index=row_index, row=row, ray_indices=incident)
            )
    if len(facets) < essential:
        raise ExactPolyhedralResidual("a full quotient cone has too few true facets")

    true_indices = {facet.row_index for facet in facets}
    for ray in rays:
        active = tuple(
            tuple(body[index][column] for column in kernel_table.pivot_columns)
            for index in true_indices
            if exact_dot(body[index], ray) == 0
        )
        active_rank = matrix_rank(qmatrix(active, n_cols=essential)) if active else 0
        if active_rank < essential - 1:
            raise ExactPolyhedralResidual(
                "an enumerated quotient ray lacks enough independent true facets"
            )
    return ExactPolyhedralCone(
        dimension=ambient,
        essential_dimension=essential,
        pivot_columns=kernel_table.pivot_columns,
        rows=body,
        quotient_rays=rays,
        lineality_basis=kernel_table.lineality_basis,
        witness=witness,
        true_facets=tuple(facets),
    )


def _homogeneous_rank(rows: ExactRows, dimension: int) -> int:
    if not rows:
        return 0
    return matrix_rank(qmatrix(rows, n_cols=dimension))


def _kernel_basis(rows: ExactRows, dimension: int) -> ExactRows:
    system = LinearSystem(dimension)
    for row in rows:
        system.add_row(
            {index: value for index, value in enumerate(row) if value},
            Fraction(0),
        )
    solution = system.solve()
    if not solution.solvable:
        raise ExactPolyhedralResidual("a homogeneous adjacency flat is inconsistent")
    return solution.kernel_basis


def _adjacent_ray_in_rank_two_flat(
    rows: ExactRows,
    ray: ExactRow,
    flat_rows: ExactRows,
) -> ExactRow | None:
    """Return the other boundary ray of one feasible two-dimensional section."""

    dimension = len(ray)
    basis = _kernel_basis(flat_rows, dimension)
    if len(basis) != 2:
        raise ExactPolyhedralResidual("an adjacency flat does not have dimension two")
    restricted = tuple(
        (exact_dot(row, basis[0]), exact_dot(row, basis[1])) for row in rows
    )
    feasible: set[ExactRow] = set()
    for left, right in restricted:
        if left == 0 and right == 0:
            continue
        for coefficients in ((right, -left), (-right, left)):
            candidate = tuple(
                coefficients[0] * basis[0][coordinate]
                + coefficients[1] * basis[1][coordinate]
                for coordinate in range(dimension)
            )
            if any(candidate) and all(exact_dot(row, candidate) >= 0 for row in rows):
                feasible.add(canonical_oriented_row_nd(candidate, dimension=dimension))
    if ray not in feasible:
        raise ExactPolyhedralResidual("a rank-two section lost its source ray")
    if len(feasible) == 1:
        # Extra inequalities cut this row span down to the source ray; it is
        # not a two-face of the cone.
        return None
    if len(feasible) != 2:
        raise ExactPolyhedralResidual("a pointed rank-two section has the wrong ray count")
    result = next(candidate for candidate in feasible if candidate != ray)
    if _homogeneous_rank(
        tuple(row for row in rows if exact_dot(row, result) == 0), dimension
    ) != dimension - 1:
        raise ExactPolyhedralResidual("an adjacency section did not return an extreme ray")
    return result


def form_pointed_cone_by_ray_adjacency_nd(
    rows: Sequence[Sequence[Any]],
    *,
    seed_rays: Sequence[Sequence[Any]],
    witness: Sequence[Any],
    maximum_rays: int = 10_000,
) -> ExactAdjacencyConeFormation:
    """Recover one complete pointed H-cone from seed rays by graph traversal.

    Every edge of a slice polytope corresponds to a rank-``d-2`` active-row
    flat.  The exact walk above returns the other extreme ray of each feasible
    two-face.  The vertex graph of a polytope is connected, so exhausting this
    adjacency graph is a completeness certificate without enumerating all
    ``(m choose d-1)`` H-row kernels.

    ``maximum_rays`` is an operational refusal only; it is never used to
    truncate a returned cone.
    """

    body_input = tuple(tuple(_as_fraction(value) for value in row) for row in rows)
    if not body_input:
        raise ExactPolyhedralRefusal("an adjacency H-roster cannot be empty")
    dimension = len(body_input[0])
    body = canonical_h_rows_nd(body_input, dimension=dimension)
    if _homogeneous_rank(body, dimension) != dimension:
        raise ExactPolyhedralRefusal("an adjacency cone is not pointed in its ambient space")
    if isinstance(maximum_rays, bool) or not isinstance(maximum_rays, int) or maximum_rays < 1:
        raise ExactPolyhedralRefusal("maximum_rays must be a positive integer")
    strict = canonical_oriented_row_nd(witness, dimension=dimension)
    if not all(exact_dot(row, strict) > 0 for row in body):
        raise ExactPolyhedralRefusal("the adjacency cone witness is not strict")

    initial = tuple(
        sorted(
            {
                canonical_oriented_row_nd(ray, dimension=dimension)
                for ray in seed_rays
            }
        )
    )
    if not initial:
        raise ExactPolyhedralRefusal("an adjacency traversal requires a seed ray")
    for ray in initial:
        if not all(exact_dot(row, ray) >= 0 for row in body):
            raise ExactPolyhedralRefusal("one adjacency seed ray leaves the H-cone")
        if _homogeneous_rank(
            tuple(row for row in body if exact_dot(row, ray) == 0), dimension
        ) != dimension - 1:
            raise ExactPolyhedralRefusal("one adjacency seed is not an extreme ray")

    discovered = set(initial)
    pending = list(initial)
    adjacency_rows: set[tuple[ExactRow, ExactRow]] = set()
    processed_flats = 0
    while pending:
        ray = pending.pop(0)
        active = tuple(row for row in body if exact_dot(row, ray) == 0)
        flat_keys: dict[ExactRows, ExactRows] = {}
        for packet in combinations(active, dimension - 2):
            if _homogeneous_rank(packet, dimension) != dimension - 2:
                continue
            kernel = _kernel_basis(packet, dimension)
            if len(kernel) != 2:
                raise ExactPolyhedralResidual("a rank-two adjacency kernel has wrong size")
            flat_keys.setdefault(kernel, packet)
        for kernel, packet in sorted(flat_keys.items()):
            del kernel
            processed_flats += 1
            neighbor = _adjacent_ray_in_rank_two_flat(body, ray, packet)
            if neighbor is None:
                continue
            edge = tuple(sorted((ray, neighbor)))
            adjacency_rows.add(edge)
            if neighbor not in discovered:
                if len(discovered) >= maximum_rays:
                    raise ExactPolyhedralRefusal(
                        f"adjacency traversal exceeded {maximum_rays} rays"
                    )
                discovered.add(neighbor)
                pending.append(neighbor)

    rays = tuple(sorted(discovered))
    ray_index = {ray: index for index, ray in enumerate(rays)}
    adjacency = tuple(
        sorted((ray_index[left], ray_index[right]) for left, right in adjacency_rows)
    )
    neighbors = {index: set() for index in range(len(rays))}
    for left, right in adjacency:
        neighbors[left].add(right)
        neighbors[right].add(left)
    if len(rays) > 1 and any(not packet for packet in neighbors.values()):
        raise ExactPolyhedralResidual("the completed ray graph has an isolated vertex")

    facets: list[ExactTrueFacet] = []
    for row_index, row in enumerate(body):
        incident = tuple(
            index for index, ray in enumerate(rays) if exact_dot(row, ray) == 0
        )
        if _homogeneous_rank(tuple(rays[index] for index in incident), dimension) == dimension - 1:
            facets.append(ExactTrueFacet(row_index, row, incident))
    if len(facets) < dimension:
        raise ExactPolyhedralResidual("an adjacency cone has too few true facets")
    true_rows = tuple(facet.row for facet in facets)
    for ray in rays:
        if _homogeneous_rank(
            tuple(row for row in true_rows if exact_dot(row, ray) == 0), dimension
        ) != dimension - 1:
            raise ExactPolyhedralResidual("a completed ray lacks true-facet ownership")

    cone = ExactPolyhedralCone(
        dimension=dimension,
        essential_dimension=dimension,
        pivot_columns=tuple(range(dimension)),
        rows=body,
        quotient_rays=rays,
        lineality_basis=(),
        witness=strict,
        true_facets=tuple(facets),
    )
    return ExactAdjacencyConeFormation(
        cone=cone,
        seed_rays=initial,
        adjacency=adjacency,
        processed_rank_two_flats=processed_flats,
    )


def cross_true_facet_nd(
    cone: ExactPolyhedralCone,
    facet: ExactTrueFacet,
) -> tuple[ExactRow, ExactRow]:
    """Return an exact relative-interior facet point and immediate neighbor."""

    base = tuple(
        sum(
            (cone.quotient_rays[index][coordinate] for index in facet.ray_indices),
            Fraction(0),
        )
        for coordinate in range(cone.dimension)
    )
    if any(base):
        base = canonical_oriented_row_nd(base, dimension=cone.dimension)
    if exact_dot(facet.row, base) != 0:
        raise ExactPolyhedralResidual("a facet base left its wall")
    bounds: list[Fraction] = []
    for row in cone.rows:
        if row == facet.row:
            continue
        slack = exact_dot(row, base)
        if slack <= 0:
            raise ExactPolyhedralResidual("a facet base is not relative-interior")
        effect = exact_dot(row, facet.row)
        if effect > 0:
            bounds.append(slack / effect)
    step = min([Fraction(1)] + [bound / 2 for bound in bounds])
    neighbor = tuple(
        base[index] - step * facet.row[index] for index in range(cone.dimension)
    )
    if not (
        exact_dot(facet.row, neighbor) < 0
        and all(
            exact_dot(row, neighbor) > 0
            for row in cone.rows
            if row != facet.row
        )
    ):
        raise ExactPolyhedralResidual("a facet crossing missed the immediate chamber")
    return base, neighbor


def face_roster_nd(
    cone: ExactPolyhedralCone,
) -> Mapping[int, tuple[ExactRows, ...]]:
    """Recover the complete exact face roster by true-facet intersections.

    Ranks are ambient face dimensions.  For a pointed cone the unique rank-zero
    face is represented by the empty quotient-ray tuple.  With lineality, that
    same empty tuple represents the minimal lineality face at its actual
    dimension.  No lower-only intersection is discarded.
    """

    index_sets: set[frozenset[int]] = {
        frozenset(range(len(cone.quotient_rays)))
    }
    for facet in cone.true_facets:
        facet_set = frozenset(facet.ray_indices)
        for existing in tuple(index_sets):
            index_sets.add(existing & facet_set)

    lineality_dimension = len(cone.lineality_basis)
    faces: dict[int, set[ExactRows]] = {
        rank: set() for rank in range(lineality_dimension, cone.dimension + 1)
    }
    for indices in index_sets:
        rays = tuple(sorted(cone.quotient_rays[index] for index in indices))
        essential_rows = tuple(
            tuple(ray[column] for column in cone.pivot_columns) for ray in rays
        )
        quotient_rank = (
            matrix_rank(qmatrix(essential_rows, n_cols=cone.essential_dimension))
            if essential_rows
            else 0
        )
        rank = lineality_dimension + quotient_rank
        if rank not in faces:
            raise ExactPolyhedralResidual("a face has an impossible ambient rank")
        faces[rank].add(rays)

    top = faces.get(cone.dimension, set())
    facets = faces.get(cone.dimension - 1, set())
    minimal = faces.get(lineality_dimension, set())
    if len(top) != 1 or len(facets) != len(cone.true_facets) or minimal != {()}:
        raise ExactPolyhedralResidual(
            "the exact face closure lost its top, a facet, or its minimal face"
        )
    return MappingProxyType(
        {rank: tuple(sorted(values)) for rank, values in sorted(faces.items())}
    )


def _pointed_cone_from_candidate_rays(
    rows: Sequence[Sequence[Any]],
    candidate_rays: Sequence[Sequence[Any]],
    *,
    dimension: int,
) -> ExactPolyhedralCone | None:
    """Form a pointed cone from a proved-complete candidate-ray superset.

    This is the incremental counterpart of ``exact_kernel_table_nd``.  The
    caller owns candidate completeness (old rays plus new wall/edge cuts); this
    routine removes nonextreme candidates by exact active-row rank and rebuilds
    the irredundant true-facet packet.
    """

    ambient = _dimension(dimension)
    body = canonical_h_rows_nd(rows, dimension=ambient)
    rays: set[ExactRow] = set()
    for offered in candidate_rays:
        ray = canonical_oriented_row_nd(offered, dimension=ambient)
        products = tuple(exact_dot(row, ray) for row in body)
        if any(value < 0 for value in products):
            continue
        active = tuple(row for row, value in zip(body, products, strict=True) if value == 0)
        active_rank = matrix_rank(qmatrix(active, n_cols=ambient)) if active else 0
        if active_rank == ambient - 1:
            rays.add(ray)
    ordered = tuple(sorted(rays))
    if not ordered or matrix_rank(qmatrix(ordered, n_cols=ambient)) < ambient:
        return None
    witness = _primitive_vector(
        tuple(
            sum((ray[coordinate] for ray in ordered), Fraction(0))
            for coordinate in range(ambient)
        )
    )
    if not all(exact_dot(row, witness) > 0 for row in body):
        raise ExactPolyhedralResidual("incremental ray formation lacks a strict witness")
    facets: list[ExactTrueFacet] = []
    for row_index, row in enumerate(body):
        incident = tuple(
            index for index, ray in enumerate(ordered) if exact_dot(row, ray) == 0
        )
        incident_rank = (
            matrix_rank(qmatrix(tuple(ordered[index] for index in incident), n_cols=ambient))
            if incident
            else 0
        )
        if incident_rank == ambient - 1:
            facets.append(ExactTrueFacet(row_index, row, incident))
    if len(facets) < ambient:
        raise ExactPolyhedralResidual("incremental pointed cone has too few true facets")
    return ExactPolyhedralCone(
        dimension=ambient,
        essential_dimension=ambient,
        pivot_columns=tuple(range(ambient)),
        rows=body,
        quotient_rays=ordered,
        lineality_basis=(),
        witness=witness,
        true_facets=tuple(facets),
    )


def graph_halfspace_children_nd(
    source: ExactPolyhedralCone,
    row: Sequence[Any],
) -> tuple[ExactPolyhedralCone, ExactPolyhedralCone]:
    """Split ``source x R`` by one nonvertical graph hyperplane exactly.

    If ``h=(a,w)`` with ``w != 0``, the wall lift of each source ray ``r`` is
    ``(r,-a.r/w)``.  Adding the correctly oriented vertical ray gives the two
    complete pointed half-cones.  This removes the sole cylinder lineality
    without a global kernel enumeration.
    """

    if not source.pointed or source.essential_dimension != source.dimension:
        raise ExactPolyhedralRefusal("graph initialization requires a pointed source cone")
    dimension = source.dimension + 1
    graph = tuple(_as_fraction(value) for value in row)
    if len(graph) != dimension or not any(graph):
        raise ExactPolyhedralRefusal("a graph split row has the wrong shape or is zero")
    if graph[-1] == 0:
        raise ExactPolyhedralRefusal("the initial graph split must be nonvertical")
    wall_rays = tuple(
        canonical_oriented_row_nd(
            ray
            + (
                -sum(
                    (graph[index] * ray[index] for index in range(source.dimension)),
                    Fraction(0),
                )
                / graph[-1],
            ),
            dimension=dimension,
        )
        for ray in source.rays
    )
    vertical = tuple(
        Fraction(
            (1 if graph[-1] > 0 else -1) if index == dimension - 1 else 0
        )
        for index in range(dimension)
    )
    source_rows = tuple(facet.row + (Fraction(0),) for facet in source.true_facets)
    positive = _pointed_cone_from_candidate_rays(
        source_rows + (graph,),
        wall_rays + (vertical,),
        dimension=dimension,
    )
    negative = _pointed_cone_from_candidate_rays(
        source_rows + (tuple(-value for value in graph),),
        wall_rays + (tuple(-value for value in vertical),),
        dimension=dimension,
    )
    if positive is None or negative is None:
        raise ExactPolyhedralResidual("a nonvertical graph split lost one full half-cone")
    return positive, negative


def clip_pointed_cone_nd(
    cone: ExactPolyhedralCone,
    row: Sequence[Any],
) -> tuple[ExactPolyhedralCone | None, ExactPolyhedralCone | None]:
    """Return the exact positive/negative full-dimensional half-cones.

    New wall rays can only occur where the cutting hyperplane meets a
    two-dimensional face of the old cone.  Every such face has two extreme
    rays, so all opposite-sign ray pairs are a complete candidate superset;
    exact active-row rank removes pairs that were not actual edges.
    """

    if not cone.pointed or cone.essential_dimension != cone.dimension:
        raise ExactPolyhedralRefusal("incremental clipping requires a pointed cone")
    ambient = cone.dimension
    cut = canonical_oriented_row_nd(row, dimension=ambient)
    values = tuple(exact_dot(cut, ray) for ray in cone.rays)
    positive_indices = tuple(index for index, value in enumerate(values) if value > 0)
    negative_indices = tuple(index for index, value in enumerate(values) if value < 0)
    zero_rays = tuple(ray for ray, value in zip(cone.rays, values, strict=True) if value == 0)
    if not negative_indices:
        return cone, None
    if not positive_indices:
        return None, cone

    wall: set[ExactRow] = set(zero_rays)
    for positive_index in positive_indices:
        positive_ray = cone.rays[positive_index]
        positive_value = values[positive_index]
        for negative_index in negative_indices:
            negative_ray = cone.rays[negative_index]
            negative_value = values[negative_index]
            candidate = tuple(
                positive_value * negative_ray[coordinate]
                - negative_value * positive_ray[coordinate]
                for coordinate in range(ambient)
            )
            wall.add(canonical_oriented_row_nd(candidate, dimension=ambient))

    parent_rows = tuple(facet.row for facet in cone.true_facets)
    positive = _pointed_cone_from_candidate_rays(
        parent_rows + (cut,),
        tuple(cone.rays[index] for index in positive_indices) + zero_rays + tuple(wall),
        dimension=ambient,
    )
    negative_cut = tuple(-value for value in cut)
    negative = _pointed_cone_from_candidate_rays(
        parent_rows + (negative_cut,),
        tuple(cone.rays[index] for index in negative_indices) + zero_rays + tuple(wall),
        dimension=ambient,
    )
    if positive is None or negative is None:
        raise ExactPolyhedralResidual("an actual two-sided cut lost one full child")
    return positive, negative
