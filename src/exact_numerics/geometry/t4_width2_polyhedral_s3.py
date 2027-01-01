"""Construction-only exact R4 source-face lift for the planted T4-W2 rung.

This is not a general polyhedral package.  It implements only the exact
four-dimensional operations frozen in
``.codex/mechanics_review/M16_OUTER_PRELIMINARY_FEASIBILITY.md`` section 11:
rank-three facet-kernel ray completion, true-facet polygon cycles, a central
star subdivision, exact oriented face cancellation, and conversion of each
four-ray child back to the accepted simplicial H-Gram reader.

All linear algebra is over ``Fraction`` and routes through the existing
``qmatrix`` / ``matrix_rank`` / ``LinearSystem`` owners.  No direction is
sampled and no numerical feasibility tolerance enters this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, permutations
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from verification_kernel.atlas.linear_packets import LinearSystem, matrix_rank, qmatrix
from .simplicial_s3 import (
    ExactHGram,
    ExactRow,
    ExactRows,
    _primitive_vector,
    exact_h_gram,
)


class T4Width2PolyhedralRefusal(ValueError):
    """The offered object is outside the frozen pointed-R4 construction."""


class T4Width2SubdivisionResidual(AssertionError):
    """An exact source-face or oriented-subdivision identity failed."""


FaceKey = tuple[ExactRow, ExactRow, ExactRow]
KernelKeyR4 = tuple[ExactRow, ExactRow, ExactRow]


@dataclass(frozen=True)
class TrueFacet:
    """One irredundant parent H-row and its incident extreme rays."""

    row_index: int
    row: ExactRow
    ray_indices: tuple[int, ...]


@dataclass(frozen=True)
class PolyhedralConeR4:
    """One exact full-dimensional pointed rational cone in R4."""

    rows: ExactRows
    rays: ExactRows
    witness: ExactRow
    true_facets: tuple[TrueFacet, ...]

    @property
    def simplicial(self) -> bool:
        return len(self.rays) == 4


@dataclass(frozen=True)
class R4KernelTable:
    """Parent-local rank-three lines and their exact H-incidence signs.

    The sign packet is aligned with ``projective_rows`` and is computed once
    against the signless kernel representative.  A child still supplies the
    orientation of every H-row; feasibility is therefore child-specific even
    though it no longer needs to repeat Fraction dot products.
    """

    projective_rows: ExactRows
    kernels: Mapping[KernelKeyR4, ExactRow | None]
    incidence_signs: Mapping[KernelKeyR4, tuple[int, ...] | None]
    rank_three_keys: int
    rank_deficient_keys: int


@dataclass(frozen=True)
class R4KernelSignMasks:
    """Bit-packed exact sign incidences for one immutable kernel table."""

    projective_rows: ExactRows
    candidates: tuple[tuple[ExactRow, int, int], ...]


@dataclass(frozen=True)
class OrientedFaceOccurrence:
    """One induced oriented triangular face of a positive child simplex."""

    key: FaceKey
    sign: int


@dataclass(frozen=True)
class StarSubdivisionR4:
    """Exact central-star subdivision and its local incidence receipt."""

    children: tuple[ExactRows, ...]
    boundary_triangles: tuple[FaceKey, ...]
    interior_ray: ExactRow | None
    face_occurrences: tuple[OrientedFaceOccurrence, ...]
    internal_face_count: int


def _as_fraction(value: Any) -> Fraction:
    if isinstance(value, bool):
        raise T4Width2PolyhedralRefusal("boolean H-coefficients are forbidden")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    raise T4Width2PolyhedralRefusal("H-coefficients must be integers or Fractions")


def _exact_row(row: Sequence[Any]) -> ExactRow:
    body = tuple(_as_fraction(value) for value in row)
    if len(body) != 4:
        raise T4Width2PolyhedralRefusal("the frozen polyhedral lift accepts R4 rows only")
    if not any(body):
        raise T4Width2PolyhedralRefusal("zero H-rows do not own a source face")
    return body


def canonical_oriented_row(row: Sequence[Any]) -> ExactRow:
    """Primitive-normalize one nonzero row without changing its orientation."""

    return _primitive_vector(_exact_row(row))


def canonical_h_rows(rows: Sequence[Sequence[Any]]) -> ExactRows:
    """Primitive-normalize and remove positive proportional duplicates."""

    result: list[ExactRow] = []
    for row in rows:
        body = tuple(_as_fraction(value) for value in row)
        if len(body) != 4:
            raise T4Width2PolyhedralRefusal("the frozen polyhedral lift accepts R4 rows only")
        if not any(body):
            continue
        primitive = _primitive_vector(body)
        if primitive not in result:
            result.append(primitive)
    if not result:
        raise T4Width2PolyhedralRefusal("an H-roster cannot be empty")
    return tuple(result)


def _signless_projective_row(row: Sequence[Any]) -> ExactRow:
    primitive = _primitive_vector(_exact_row(row))
    first = next(value for value in primitive if value)
    return primitive if first > 0 else tuple(-value for value in primitive)


def exact_dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    if len(left) != len(right):
        raise T4Width2PolyhedralRefusal("dot-product dimensions disagree")
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _kernel_vector(rows: Sequence[ExactRow]) -> ExactRow:
    system = LinearSystem(4)
    for row in rows:
        system.add_row(
            {index: value for index, value in enumerate(row) if value},
            Fraction(0),
        )
    solution = system.solve()
    if not solution.solvable or solution.dimension != 1:
        raise T4Width2PolyhedralRefusal(
            "a declared codimension-three owner lacks a one-dimensional exact kernel"
        )
    return _primitive_vector(solution.kernel_basis[0])


def r4_kernel_table(rows: Sequence[Sequence[Any]]) -> R4KernelTable:
    """Precompute each unoriented kernel line and exact parent-H sign packet.

    Child feasibility is recovered from its oriented H signs.  Ray
    orientation, facets, owners, and whole cones remain child-specific and are
    never cached.
    """

    projective_rows = tuple(
        sorted({_signless_projective_row(row) for row in canonical_h_rows(rows)})
    )
    kernels: dict[KernelKeyR4, ExactRow | None] = {}
    incidence_signs: dict[KernelKeyR4, tuple[int, ...] | None] = {}
    rank_three = 0
    rank_deficient = 0
    for triple in combinations(projective_rows, 3):
        key: KernelKeyR4 = tuple(sorted(triple))  # type: ignore[assignment]
        if matrix_rank(qmatrix(triple)) != 3:
            kernels[key] = None
            incidence_signs[key] = None
            rank_deficient += 1
            continue
        candidate = _signless_projective_row(_kernel_vector(triple))
        if not all(exact_dot(row, candidate) == 0 for row in triple):
            raise T4Width2SubdivisionResidual("a cached rank-three kernel left its exact owner rows")
        kernels[key] = candidate
        incidence_signs[key] = tuple(
            1 if product > 0 else -1 if product < 0 else 0
            for product in (exact_dot(row, candidate) for row in projective_rows)
        )
        rank_three += 1
    return R4KernelTable(
        projective_rows=projective_rows,
        kernels=MappingProxyType(kernels),
        incidence_signs=MappingProxyType(incidence_signs),
        rank_three_keys=rank_three,
        rank_deficient_keys=rank_deficient,
    )


def r4_kernel_sign_masks(table: R4KernelTable) -> R4KernelSignMasks:
    """Pack a table's exact positive/negative incidences once per parent."""

    candidates: list[tuple[ExactRow, int, int]] = []
    for key, candidate in table.kernels.items():
        signs = table.incidence_signs.get(key)
        if candidate is None:
            if signs is not None:
                raise T4Width2PolyhedralRefusal(
                    "a rank-deficient cached triple carries an incidence packet"
                )
            continue
        if signs is None or len(signs) != len(table.projective_rows):
            raise T4Width2PolyhedralRefusal(
                "a cached rank-three line lacks its complete incidence packet"
            )
        positive = sum(1 << index for index, sign in enumerate(signs) if sign > 0)
        negative = sum(1 << index for index, sign in enumerate(signs) if sign < 0)
        if not (positive or negative) or positive & negative:
            raise T4Width2PolyhedralRefusal(
                "a cached rank-three line has an invalid packed sign incidence"
            )
        candidates.append((candidate, positive, negative))
    return R4KernelSignMasks(
        projective_rows=table.projective_rows,
        candidates=tuple(candidates),
    )


def _enumerate_extreme_rays(
    rows: ExactRows,
    kernel_table: R4KernelTable | None = None,
    kernel_sign_masks: R4KernelSignMasks | None = None,
) -> ExactRows:
    rays: set[ExactRow] = set()
    oriented_projective_signs: dict[ExactRow, int] = {}
    if kernel_table is not None:
        row_keys = {_signless_projective_row(row) for row in rows}
        if len(row_keys) != len(rows):
            raise T4Width2PolyhedralRefusal(
                "a strict oriented child contains both signs of one projective H-plane"
            )
        if row_keys != set(kernel_table.projective_rows):
            raise T4Width2PolyhedralRefusal(
                "an oriented child H-universe differs from its parent kernel table"
            )
        for row in rows:
            projective = _signless_projective_row(row)
            if row == projective:
                orientation = 1
            elif row == tuple(-value for value in projective):
                orientation = -1
            else:
                raise T4Width2PolyhedralRefusal(
                    "an oriented child row is not a signed primitive projective H-row"
                )
            oriented_projective_signs[projective] = orientation
        child_orientations = tuple(
            oriented_projective_signs[row] for row in kernel_table.projective_rows
        )
        if kernel_sign_masks is not None:
            if kernel_sign_masks.projective_rows != kernel_table.projective_rows:
                raise T4Width2PolyhedralRefusal(
                    "packed kernel signs and the exact parent table have different rows"
                )
            negative_orientation = sum(
                1 << index
                for index, orientation in enumerate(child_orientations)
                if orientation < 0
            )
            all_rows = (1 << len(child_orientations)) - 1
            positive_orientation = all_rows ^ negative_orientation
            for candidate, positive, negative in kernel_sign_masks.candidates:
                if not (positive & negative_orientation) and not (
                    negative & positive_orientation
                ):
                    rays.add(candidate)
                    continue
                if not (positive & positive_orientation) and not (
                    negative & negative_orientation
                ):
                    rays.add(tuple(-value for value in candidate))
            return tuple(sorted(rays))
        for key, candidate in kernel_table.kernels.items():
            signs = kernel_table.incidence_signs.get(key)
            if candidate is None:
                if signs is not None:
                    raise T4Width2PolyhedralRefusal(
                        "a rank-deficient cached triple carries an incidence packet"
                    )
                continue
            if signs is None or len(signs) != len(kernel_table.projective_rows):
                raise T4Width2PolyhedralRefusal(
                    "a cached rank-three line lacks its complete incidence packet"
                )
            products = tuple(
                orientation * sign
                for orientation, sign in zip(child_orientations, signs, strict=True)
            )
            if all(value >= 0 for value in products) and any(value > 0 for value in products):
                rays.add(candidate)
                continue
            if all(value <= 0 for value in products) and any(value < 0 for value in products):
                rays.add(tuple(-value for value in candidate))
        return tuple(sorted(rays))
    for indices in combinations(range(len(rows)), 3):
        triple = tuple(rows[index] for index in indices)
        if matrix_rank(qmatrix(triple)) != 3:
            continue
        candidate = _kernel_vector(triple)
        products = tuple(exact_dot(row, candidate) for row in rows)
        if all(value >= 0 for value in products) and any(value > 0 for value in products):
            rays.add(candidate)
            continue
        opposite = tuple(-value for value in candidate)
        products = tuple(-value for value in products)
        if all(value >= 0 for value in products) and any(value > 0 for value in products):
            rays.add(opposite)
    return tuple(sorted(rays))


def form_full_dimensional_cone_r4(
    rows: Sequence[Sequence[Any]],
    *,
    kernel_table: R4KernelTable | None = None,
    kernel_sign_masks: R4KernelSignMasks | None = None,
) -> PolyhedralConeR4 | None:
    """Return the exact pointed positive cone, or ``None`` for zero S3 measure.

    The caller supplies the order-plus-time-zero-sign packet that proves
    pointedness.  Exact ray rank below four means the candidate has no
    full-dimensional interior.  Once ray rank is four, the sum of all extreme
    rays must be strict; failure is a construction residual, not emptiness.
    """

    body = canonical_h_rows(rows)
    if matrix_rank(qmatrix(body)) < 4:
        return None
    if kernel_sign_masks is not None and kernel_table is None:
        raise T4Width2PolyhedralRefusal(
            "packed kernel signs require their exact parent kernel table"
        )
    rays = _enumerate_extreme_rays(body, kernel_table, kernel_sign_masks)
    if len(rays) < 4 or matrix_rank(qmatrix(rays)) < 4:
        return None
    witness = tuple(
        sum((ray[coordinate] for ray in rays), Fraction(0))
        for coordinate in range(4)
    )
    if not all(exact_dot(row, witness) > 0 for row in body):
        raise T4Width2SubdivisionResidual(
            "a rank-four ray cone lacks the strict sum-of-extreme-rays witness"
        )
    witness = _primitive_vector(witness)

    facets: list[TrueFacet] = []
    for row_index, row in enumerate(body):
        incident = tuple(
            index for index, ray in enumerate(rays) if exact_dot(row, ray) == 0
        )
        if len(incident) < 3:
            continue
        incident_rows = tuple(rays[index] for index in incident)
        if matrix_rank(qmatrix(incident_rows)) == 3:
            facets.append(TrueFacet(row_index=row_index, row=row, ray_indices=incident))
    if len(facets) < 4:
        raise T4Width2SubdivisionResidual("a full-dimensional pointed R4 cone has fewer than four true facets")

    true_indices = {facet.row_index for facet in facets}
    for ray in rays:
        active_true_rows = tuple(
            body[index]
            for index in true_indices
            if exact_dot(body[index], ray) == 0
        )
        if matrix_rank(qmatrix(active_true_rows, n_cols=4)) < 3:
            raise T4Width2SubdivisionResidual("an enumerated extreme ray lacks three independent true facets")
    return PolyhedralConeR4(
        rows=body,
        rays=rays,
        witness=witness,
        true_facets=tuple(facets),
    )


def _permutation_sign(order: Sequence[int]) -> int:
    inversions = sum(
        order[i] > order[j]
        for i in range(len(order))
        for j in range(i + 1, len(order))
    )
    return -1 if inversions % 2 else 1


def exact_det4(columns: Sequence[ExactRow]) -> Fraction:
    """Tiny construction-local 4x4 determinant; no TOOLS owner exists."""

    if len(columns) != 4 or any(len(column) != 4 for column in columns):
        raise T4Width2PolyhedralRefusal("exact_det4 requires four R4 columns")
    total = Fraction(0)
    for order in permutations(range(4)):
        total += Fraction(_permutation_sign(order)) * (
            columns[order[0]][0]
            * columns[order[1]][1]
            * columns[order[2]][2]
            * columns[order[3]][3]
        )
    return total


def orient_simplex_positive(rays: Sequence[ExactRow]) -> ExactRows:
    """Return one deterministic positive ambient orientation of four rays."""

    if len(rays) != 4:
        raise T4Width2PolyhedralRefusal("an R4 simplex must have four rays")
    ordered = list(sorted(rays))
    determinant = exact_det4(ordered)
    if determinant == 0:
        raise T4Width2SubdivisionResidual("a proposed child simplex has zero exact determinant")
    if determinant < 0:
        ordered[-1], ordered[-2] = ordered[-2], ordered[-1]
    if exact_det4(ordered) <= 0:
        raise T4Width2SubdivisionResidual("child orientation normalization failed")
    return tuple(ordered)


def _face_key(rays: Iterable[ExactRow]) -> FaceKey:
    ordered = tuple(sorted(rays))
    if len(ordered) != 3:
        raise T4Width2PolyhedralRefusal("a triangular face requires three rays")
    return ordered  # type: ignore[return-value]


def oriented_simplex_faces(simplex: ExactRows) -> tuple[OrientedFaceOccurrence, ...]:
    """Return the four induced face signs of a positive oriented simplex."""

    if len(simplex) != 4 or exact_det4(simplex) <= 0:
        raise T4Width2PolyhedralRefusal("face orientation requires a positive R4 simplex")
    occurrences: list[OrientedFaceOccurrence] = []
    for omitted in range(4):
        face = tuple(simplex[index] for index in range(4) if index != omitted)
        key = _face_key(face)
        canonical_positions = {ray: index for index, ray in enumerate(key)}
        face_order = tuple(canonical_positions[ray] for ray in face)
        sign = (-1 if omitted % 2 else 1) * _permutation_sign(face_order)
        occurrences.append(OrientedFaceOccurrence(key=key, sign=sign))
    return tuple(occurrences)


def _facet_cycle(cone: PolyhedralConeR4, facet: TrueFacet) -> tuple[int, ...]:
    vertices = tuple(facet.ray_indices)
    adjacency: dict[int, list[int]] = {index: [] for index in vertices}
    for left, right in combinations(vertices, 2):
        common_rows = tuple(
            row
            for row in cone.rows
            if exact_dot(row, cone.rays[left]) == 0
            and exact_dot(row, cone.rays[right]) == 0
        )
        if matrix_rank(qmatrix(common_rows, n_cols=4)) == 2:
            adjacency[left].append(right)
            adjacency[right].append(left)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        raise T4Width2SubdivisionResidual("a true facet's exact edge graph is not one polygon cycle")

    start = min(vertices, key=lambda index: cone.rays[index])
    first = min(adjacency[start], key=lambda index: cone.rays[index])
    cycle = [start, first]
    previous, current = start, first
    while True:
        options = [index for index in adjacency[current] if index != previous]
        if len(options) != 1:
            raise T4Width2SubdivisionResidual("facet-cycle continuation is not unique")
        following = options[0]
        if following == start:
            break
        if following in cycle:
            raise T4Width2SubdivisionResidual("facet cycle closes before visiting every incident ray")
        cycle.append(following)
        previous, current = current, following
    if len(cycle) != len(vertices):
        raise T4Width2SubdivisionResidual("facet cycle omits incident rays")
    return tuple(cycle)


def _validate_local_incidence(
    children: Sequence[ExactRows],
    boundary_triangles: Sequence[FaceKey],
) -> tuple[tuple[OrientedFaceOccurrence, ...], int]:
    occurrences = tuple(
        occurrence
        for child in children
        for occurrence in oriented_simplex_faces(child)
    )
    by_face: dict[FaceKey, list[int]] = {}
    for occurrence in occurrences:
        by_face.setdefault(occurrence.key, []).append(occurrence.sign)
    boundary = set(boundary_triangles)
    if len(boundary) != len(boundary_triangles):
        raise T4Width2SubdivisionResidual("a parent boundary triangulation contains duplicate triangles")
    internal_count = 0
    for key, signs in by_face.items():
        if key in boundary:
            if len(signs) != 1:
                raise T4Width2SubdivisionResidual("a declared parent boundary triangle is not singly owned")
        else:
            if len(signs) != 2 or sum(signs) != 0:
                raise T4Width2SubdivisionResidual("a local internal child face does not cancel oppositely")
            internal_count += 1
    if set(key for key, signs in by_face.items() if len(signs) == 1) != boundary:
        raise T4Width2SubdivisionResidual("child boundary does not recover the triangulated parent boundary")
    return occurrences, internal_count


def star_subdivision_r4(cone: PolyhedralConeR4) -> StarSubdivisionR4:
    """Apply the frozen direct-or-central-star subdivision to one parent."""

    if cone.simplicial:
        child = orient_simplex_positive(cone.rays)
        boundary = tuple(occurrence.key for occurrence in oriented_simplex_faces(child))
        occurrences, internal_count = _validate_local_incidence((child,), boundary)
        return StarSubdivisionR4(
            children=(child,),
            boundary_triangles=boundary,
            interior_ray=None,
            face_occurrences=occurrences,
            internal_face_count=internal_count,
        )

    interior = _primitive_vector(
        tuple(
            sum((ray[coordinate] for ray in cone.rays), Fraction(0))
            for coordinate in range(4)
        )
    )
    if not all(exact_dot(row, interior) > 0 for row in cone.rows):
        raise T4Width2SubdivisionResidual("central-star ray is not strictly inside its parent")

    boundary: list[FaceKey] = []
    for facet in sorted(cone.true_facets, key=lambda item: item.row):
        cycle = _facet_cycle(cone, facet)
        anchor = cycle[0]
        for index in range(1, len(cycle) - 1):
            triangle = _face_key(
                (
                    cone.rays[anchor],
                    cone.rays[cycle[index]],
                    cone.rays[cycle[index + 1]],
                )
            )
            if not all(exact_dot(facet.row, ray) == 0 for ray in triangle):
                raise T4Width2SubdivisionResidual("facet triangulation left its owning H-plane")
            boundary.append(triangle)

    children = tuple(
        orient_simplex_positive((interior, *triangle))
        for triangle in boundary
    )
    if len(set(frozenset(child) for child in children)) != len(children):
        raise T4Width2SubdivisionResidual("central-star subdivision produced duplicate children")
    occurrences, internal_count = _validate_local_incidence(children, boundary)
    return StarSubdivisionR4(
        children=children,
        boundary_triangles=tuple(boundary),
        interior_ray=interior,
        face_occurrences=occurrences,
        internal_face_count=internal_count,
    )


def simplex_h_rows(rays: Sequence[ExactRow]) -> ExactRows:
    """Convert four exact primal rays into their four oriented dual H-facets."""

    simplex = tuple(rays)
    if len(simplex) != 4 or matrix_rank(qmatrix(simplex)) != 4:
        raise T4Width2PolyhedralRefusal("simplex_h_rows requires four independent R4 rays")
    rows: list[ExactRow] = []
    for omitted in range(4):
        normal = _kernel_vector(
            tuple(simplex[index] for index in range(4) if index != omitted)
        )
        value = exact_dot(normal, simplex[omitted])
        if value == 0:
            raise T4Width2SubdivisionResidual("a dual simplex facet also annihilates its omitted ray")
        if value < 0:
            normal = tuple(-entry for entry in normal)
        if any(
            exact_dot(normal, simplex[index]) != 0
            for index in range(4)
            if index != omitted
        ) or exact_dot(normal, simplex[omitted]) <= 0:
            raise T4Width2SubdivisionResidual("dual H-facet incidence/orientation failed")
        rows.append(normal)
    formation = exact_h_gram(rows)
    if formation.rank != 4:
        raise T4Width2SubdivisionResidual("dual child H-Gram is not exact rank four")
    return formation.rows


def _pair_signature(formation: ExactHGram, left: int, right: int) -> tuple[int, Fraction]:
    value = formation.gram[left][right]
    sign = -1 if value < 0 else (1 if value > 0 else 0)
    square = (value * value) / (
        formation.gram[left][left] * formation.gram[right][right]
    )
    return sign, square


def normalized_correlation_signature(rows: Sequence[Sequence[Any]]) -> tuple[tuple[int, Fraction], ...]:
    """Exact row-scale/isometry signature, quotiented by all facet orders."""

    formation = exact_h_gram(rows)
    if formation.dimension != 4:
        raise T4Width2PolyhedralRefusal("the T4-W2 correlation cache accepts dimension four only")
    signatures = []
    for order in permutations(range(4)):
        signatures.append(
            tuple(
                _pair_signature(formation, order[i], order[j])
                for i, j in combinations(range(4), 2)
            )
        )
    return min(signatures)


def face_sign_map(
    occurrences: Iterable[OrientedFaceOccurrence],
) -> Mapping[FaceKey, tuple[int, ...]]:
    """Group immutable oriented face signs for checker-level global closure."""

    grouped: dict[FaceKey, list[int]] = {}
    for occurrence in occurrences:
        grouped.setdefault(occurrence.key, []).append(occurrence.sign)
    return {key: tuple(signs) for key, signs in grouped.items()}
