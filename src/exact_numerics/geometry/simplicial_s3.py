"""Construction-only Gaussian mass for simplicial cones through dimension five.

This module is the bounded T4-E0 establishment authorized by
``.codex/mechanics_review/M16_OUTER_PRELIMINARY_FEASIBILITY.md`` section 9.
It is intentionally not re-exported.  The domain is a square, exact-rational,
full-rank H-matrix ``D`` defining ``{x: D x >= 0}`` under an isotropic
Gaussian.  Dimensions two and three use their closed orthant formulas;
dimensions four and five use a Plackett correlation homotopy enclosed by
deterministic outward interval Riemann sums.  The five-dimensional derivative
still closes without nested quadrature: conditioning on a Plackett pair leaves
a trivariate orthant, which has the exact arcsine formula used below.

Only a source-audited subset of mpmath 1.3.0 interval arithmetic is used:
directed rational formation, ``+ - * /``, ``sqrt``, ``atan2``, and ``pi``.
There is no call to high-level quadrature, no binary-float interval parent,
and no randomized, QMC, grid, or sampled control.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import math
from typing import Any, Sequence

try:
    import mpmath
    from mpmath import iv, libmp
except ImportError:  # pragma: no cover - optional [symbolic] mpmath backend absent
    mpmath = None  # type: ignore[assignment]
    iv = None  # type: ignore[assignment]
    libmp = None  # type: ignore[assignment]

from verification_kernel.atlas.linear_packets import LinearSystem, matrix_rank, qmatrix


ExactRow = tuple[Fraction, ...]
ExactRows = tuple[ExactRow, ...]


class SimplicialConeRefusal(ValueError):
    """The offered H-matrix is outside the exact simplicial domain."""


class IntervalCertificateRefusal(RuntimeError):
    """The requested outward enclosure could not be certified as declared."""


class _IntervalDomainRefusal(ArithmeticError):
    """A local natural interval extension did not prove its domain."""


@dataclass(frozen=True)
class ExactHGram:
    """Exact formation receipt for one full-rank square rational H-matrix."""

    rows: ExactRows
    gram: ExactRows
    dimension: int
    rank: int
    minimum_pair_minor: Fraction


@dataclass(frozen=True)
class DyadicOwner:
    """One unresolved owner in the exact dyadic cover of ``[0,1]``."""

    left: Fraction
    right: Fraction
    contribution_lower: Fraction
    contribution_upper: Fraction

    @property
    def width(self) -> Fraction:
        return self.contribution_upper - self.contribution_lower


@dataclass(frozen=True)
class ConeProbabilityReceipt:
    """Outward Gaussian probability enclosure and its refinement provenance."""

    dimension: int
    lower: Fraction
    upper: Fraction
    precision_dps: int
    exact_rank: int
    minimum_pair_minor: Fraction
    interval_count: int
    refinements: int
    maximum_depth: int
    cover_width: Fraction
    minimum_proved_denominator_lower: Fraction | None
    widest_owner: DyadicOwner | None
    method: str

    @property
    def width(self) -> Fraction:
        return self.upper - self.lower

    def contains(self, value: Fraction | int) -> bool:
        exact = value if isinstance(value, Fraction) else Fraction(value)
        return self.lower <= exact <= self.upper


@dataclass(frozen=True)
class _BoundedPiece:
    left: Fraction
    right: Fraction
    depth: int
    contribution: Any
    minimum_denominator_lower: Fraction


def _exact_entry(value: Any) -> Fraction:
    if isinstance(value, bool):
        raise SimplicialConeRefusal("boolean facet coefficients are not admitted")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    raise SimplicialConeRefusal(
        "facet coefficients must be Python integers or fractions; binary floats are forbidden"
    )


def _exact_rows(rows: Sequence[Sequence[Any]]) -> ExactRows:
    body = tuple(tuple(_exact_entry(value) for value in row) for row in rows)
    if not body:
        raise SimplicialConeRefusal("a simplicial H-matrix cannot be empty")
    width = len(body[0])
    if width == 0 or any(len(row) != width for row in body):
        raise SimplicialConeRefusal("the H-matrix must be nonempty and rectangular")
    if len(body) != width:
        raise SimplicialConeRefusal("this construction admits square simplicial H-matrices only")
    if not 2 <= width <= 10:
        raise SimplicialConeRefusal(
            "this construction is restricted to dimensions two through ten"
        )
    return body


def exact_h_gram(rows: Sequence[Sequence[Any]]) -> ExactHGram:
    """Form ``D D^T`` and certify exact full rank through TOOLS owners."""

    body = _exact_rows(rows)
    dimension = len(body)
    exact_matrix = qmatrix(body)
    rank = matrix_rank(exact_matrix)
    if rank != dimension:
        raise SimplicialConeRefusal(
            f"simplicial H-matrix has exact rank {rank}, expected {dimension}"
        )
    gram = tuple(
        tuple(sum((body[i][k] * body[j][k] for k in range(dimension)), Fraction(0))
              for j in range(dimension))
        for i in range(dimension)
    )
    if any(gram[i][i] <= 0 for i in range(dimension)):
        raise SimplicialConeRefusal("a full-rank H-matrix must have positive row norms")
    pair_minors = tuple(
        gram[i][i] * gram[j][j] - gram[i][j] * gram[i][j]
        for i, j in combinations(range(dimension), 2)
    )
    if any(minor <= 0 for minor in pair_minors):
        raise SimplicialConeRefusal("two facet rows are dependent, so a correlation reaches unit magnitude")
    return ExactHGram(
        rows=body,
        gram=gram,
        dimension=dimension,
        rank=rank,
        minimum_pair_minor=min(pair_minors),
    )


def _primitive_vector(vector: Sequence[Fraction]) -> ExactRow:
    denominator = 1
    for value in vector:
        denominator = math.lcm(denominator, value.denominator)
    integers = [value.numerator * (denominator // value.denominator) for value in vector]
    divisor = 0
    for value in integers:
        divisor = math.gcd(divisor, abs(value))
    if divisor == 0:
        raise SimplicialConeRefusal("a kernel owner returned the zero vector")
    return tuple(Fraction(value // divisor) for value in integers)


def simplicial_extreme_rays(rows: Sequence[Sequence[Any]]) -> tuple[ExactRow, ...]:
    """Recover one exact oriented ray per omitted facet via ``LinearSystem``.

    This is not a general ray enumerator.  Full-rank square simplicial input
    makes the kernel of every ``n-1``-row subsystem one-dimensional.
    """

    formation = exact_h_gram(rows)
    body = formation.rows
    dimension = formation.dimension
    rays: list[ExactRow] = []
    for omitted in range(dimension):
        system = LinearSystem(dimension)
        for facet, row in enumerate(body):
            if facet == omitted:
                continue
            system.add_row(
                {index: coefficient for index, coefficient in enumerate(row) if coefficient},
                Fraction(0),
            )
        solution = system.solve()
        if not solution.solvable or solution.dimension != 1:
            raise SimplicialConeRefusal("an omitted-facet kernel is not exactly one-dimensional")
        ray = _primitive_vector(solution.kernel_basis[0])
        omitted_value = sum(
            (body[omitted][index] * ray[index] for index in range(dimension)),
            Fraction(0),
        )
        if omitted_value == 0:
            raise SimplicialConeRefusal("an extreme ray is also null on its omitted facet")
        if omitted_value < 0:
            ray = tuple(-value for value in ray)
        products = tuple(
            sum((row[index] * ray[index] for index in range(dimension)), Fraction(0))
            for row in body
        )
        if products[omitted] <= 0 or any(
            value != 0 for facet, value in enumerate(products) if facet != omitted
        ):
            raise SimplicialConeRefusal("the exact kernel ray failed its facet-incidence orientation")
        rays.append(ray)
    return tuple(rays)


def _require_backend() -> None:
    if mpmath.__version__ != "1.3.0":
        raise IntervalCertificateRefusal(
            f"the audited interval backend is mpmath 1.3.0, found {mpmath.__version__}"
        )
    for name in ("sqrt", "atan2", "pi", "mpf"):
        if not hasattr(iv, name):
            raise IntervalCertificateRefusal(f"audited mpmath.iv member {name!r} is unavailable")


def _iv_fraction(value: Fraction | int) -> Any:
    exact = value if isinstance(value, Fraction) else Fraction(value)
    return iv.mpf(exact.numerator) / iv.mpf(exact.denominator)


def _iv_range(left: Fraction, right: Fraction) -> Any:
    if left > right:
        raise IntervalCertificateRefusal("an interval was constructed with reversed exact endpoints")
    lower = _iv_fraction(left)
    upper = _iv_fraction(right)
    return iv.mpf([lower.a, upper.b])


def _endpoint_fraction(value: Any, *, upper: bool) -> Fraction:
    """Return the exact dyadic value of one stored mpmath endpoint.

    ``.a``/``.b``/``.delta`` are the documented endpoint surface.  mpmath
    exposes no public exact-rational serializer for those binary endpoints, so
    this construction-local receipt uses the installed backend's ``_mpi_``
    tuple only at serialization/comparison time.  It never changes arithmetic.
    """

    endpoint = value._mpi_[1 if upper else 0]
    # ``libmp.to_rational`` maps its special infinity/NaN sentinels to a
    # zero-shaped integer packet.  Accepting that packet would turn an
    # unbounded interval into the exact rational endpoint 0, which is
    # unsound.  Certificate paths admit finite dyadic endpoints only.
    if endpoint in (libmp.finf, libmp.fninf, libmp.fnan):
        raise _IntervalDomainRefusal(
            "an outward interval endpoint is infinite or NaN"
        )
    numerator, denominator = libmp.to_rational(endpoint)
    return Fraction(int(numerator), int(denominator))


def _bounds(value: Any) -> tuple[Fraction, Fraction]:
    return _endpoint_fraction(value, upper=False), _endpoint_fraction(value, upper=True)


def _width(value: Any) -> Fraction:
    return _endpoint_fraction(value.delta, upper=True)


def _unit_intersection(value: Any) -> Any:
    one = iv.mpf(1)
    minus_one = -one
    if bool(value.b < minus_one) or bool(value.a > one):
        raise _IntervalDomainRefusal("a proved correlation enclosure missed [-1,1]")
    lower = minus_one if bool(value.a < minus_one) else value.a
    upper = one if bool(value.b > one) else value.b
    return iv.mpf([lower, upper])


def _strict_positive(value: Any, label: str) -> Fraction:
    if not bool(value.a > 0):
        raise _IntervalDomainRefusal(f"interval arithmetic did not prove {label} positive")
    return _endpoint_fraction(value.a, upper=False)


def _asin_interval(correlation: Any) -> Any:
    correlation = _unit_intersection(correlation)
    left = iv.mpf(1) - correlation
    right = iv.mpf(1) + correlation
    if bool(left.a < 0) or bool(right.a < 0):
        raise _IntervalDomainRefusal("unit-correlation intersection failed to make asin factors nonnegative")
    radial = left * right
    if bool(radial.a < 0):
        raise _IntervalDomainRefusal("asin radial interval is not nonnegative")
    return iv.atan2(correlation, iv.sqrt(radial))


def _correlation_enclosures(formation: ExactHGram) -> tuple[tuple[Any, ...], ...]:
    dimension = formation.dimension
    correlations: list[list[Any]] = [
        [iv.mpf(0) for _ in range(dimension)] for _ in range(dimension)
    ]
    for i in range(dimension):
        correlations[i][i] = iv.mpf(1)
    for i, j in combinations(range(dimension), 2):
        denominator = iv.sqrt(
            _iv_fraction(formation.gram[i][i] * formation.gram[j][j])
        )
        correlation = _iv_fraction(formation.gram[i][j]) / denominator
        correlation = _unit_intersection(correlation)
        correlations[i][j] = correlation
        correlations[j][i] = correlation
    return tuple(tuple(row) for row in correlations)


def _path_correlation(correlations: tuple[tuple[Any, ...], ...], t: Any, i: int, j: int) -> Any:
    return iv.mpf(1) if i == j else t * correlations[i][j]


def _conditional_correlation(
    correlations: tuple[tuple[Any, ...], ...],
    t: Any,
    i: int,
    j: int,
    k: int,
    l: int,
) -> tuple[Any, Fraction]:
    a = _unit_intersection(_path_correlation(correlations, t, i, j))
    pair_denominator = (iv.mpf(1) - a) * (iv.mpf(1) + a)
    minimum = _strict_positive(pair_denominator, "conditioning-pair determinant")

    rik = _path_correlation(correlations, t, i, k)
    rjk = _path_correlation(correlations, t, j, k)
    ril = _path_correlation(correlations, t, i, l)
    rjl = _path_correlation(correlations, t, j, l)
    rkl = _path_correlation(correlations, t, k, l)

    variance_k = iv.mpf(1) - (
        rik * rik - iv.mpf(2) * a * rik * rjk + rjk * rjk
    ) / pair_denominator
    variance_l = iv.mpf(1) - (
        ril * ril - iv.mpf(2) * a * ril * rjl + rjl * rjl
    ) / pair_denominator
    minimum = min(
        minimum,
        _strict_positive(variance_k, "first conditional variance"),
        _strict_positive(variance_l, "second conditional variance"),
    )
    conditional_covariance = rkl - (
        rik * ril
        - a * (rik * rjl + rjk * ril)
        + rjk * rjl
    ) / pair_denominator
    variance_product = variance_k * variance_l
    minimum = min(
        minimum,
        _strict_positive(variance_product, "conditional variance product"),
    )
    conditional = conditional_covariance / iv.sqrt(variance_product)
    return _unit_intersection(conditional), minimum


def _conditional_orthant_probability(
    correlations: tuple[tuple[Any, ...], ...],
    t: Any,
    conditioned_i: int,
    conditioned_j: int,
    remaining: tuple[int, ...],
) -> tuple[Any, Fraction]:
    """Closed conditional orthant probability after one Plackett pair.

    Dimension four leaves two variables and dimension five leaves three.  Both
    probabilities are exact functions of conditional correlations, so this is
    still one-dimensional outward integration rather than nested quadrature.
    """

    if len(remaining) not in (2, 3):
        raise IntervalCertificateRefusal(
            "the non-nested Plackett owner requires two or three remaining variables"
        )
    probability = iv.mpf(1) / iv.mpf(1 << len(remaining))
    minimum: Fraction | None = None
    coefficient = iv.mpf(2 ** (len(remaining) - 1)) * iv.pi
    for left_position, right_position in combinations(range(len(remaining)), 2):
        conditional, local_minimum = _conditional_correlation(
            correlations,
            t,
            conditioned_i,
            conditioned_j,
            remaining[left_position],
            remaining[right_position],
        )
        probability += _asin_interval(conditional) / coefficient
        minimum = local_minimum if minimum is None else min(minimum, local_minimum)
    if minimum is None:  # pragma: no cover - two remaining variables have one pair
        raise IntervalCertificateRefusal("the conditional correlation roster is empty")
    return probability, minimum


def _plackett_integrand(
    correlations: tuple[tuple[Any, ...], ...],
    t: Any,
) -> tuple[Any, Fraction]:
    dimension = len(correlations)
    if dimension not in (4, 5):
        raise IntervalCertificateRefusal(
            "the non-nested Plackett integrand admits dimensions four and five"
        )
    total = iv.mpf(0)
    minimum: Fraction | None = None
    for i, j in combinations(range(dimension), 2):
        remaining = tuple(index for index in range(dimension) if index not in (i, j))
        a = _unit_intersection(t * correlations[i][j])
        pair_radial = (iv.mpf(1) - a) * (iv.mpf(1) + a)
        local_minimum = _strict_positive(pair_radial, "Plackett pair radial")
        conditional_probability, conditional_minimum = _conditional_orthant_probability(
            correlations,
            t,
            i,
            j,
            remaining,
        )
        local_minimum = min(local_minimum, conditional_minimum)
        total += correlations[i][j] / (
            iv.mpf(2) * iv.pi * iv.sqrt(pair_radial)
        ) * conditional_probability
        minimum = local_minimum if minimum is None else min(minimum, local_minimum)
    if minimum is None:  # pragma: no cover - six pairs always exist
        raise IntervalCertificateRefusal("the four-dimensional pair roster is empty")
    return total, minimum


def _bound_piece(
    correlations: tuple[tuple[Any, ...], ...],
    left: Fraction,
    right: Fraction,
    depth: int,
) -> _BoundedPiece:
    t = _iv_range(left, right)
    integrand, minimum = _plackett_integrand(correlations, t)
    contribution = _iv_fraction(right - left) * integrand
    return _BoundedPiece(
        left=left,
        right=right,
        depth=depth,
        contribution=contribution,
        minimum_denominator_lower=minimum,
    )


def _valid_descendants(
    correlations: tuple[tuple[Any, ...], ...],
    left: Fraction,
    right: Fraction,
    depth: int,
    *,
    maximum_depth: int,
) -> list[_BoundedPiece]:
    pending = [(left, right, depth)]
    valid: list[_BoundedPiece] = []
    while pending:
        local_left, local_right, local_depth = pending.pop()
        try:
            valid.append(
                _bound_piece(correlations, local_left, local_right, local_depth)
            )
        except _IntervalDomainRefusal as exc:
            if local_depth >= maximum_depth:
                raise IntervalCertificateRefusal(
                    f"domain proof failed at maximum dyadic depth {maximum_depth}: {exc}"
                ) from exc
            midpoint = (local_left + local_right) / 2
            # Stack is LIFO: push right first so the exact walk remains left-first.
            pending.append((midpoint, local_right, local_depth + 1))
            pending.append((local_left, midpoint, local_depth + 1))
    return valid


def _cover_width(pieces: Sequence[_BoundedPiece]) -> Fraction:
    ordered = sorted(pieces, key=lambda piece: piece.left)
    cursor = Fraction(0)
    total = Fraction(0)
    for piece in ordered:
        if piece.left != cursor or piece.right <= piece.left:
            raise IntervalCertificateRefusal("dyadic contribution owners are not a disjoint exact cover")
        total += piece.right - piece.left
        cursor = piece.right
    if cursor != 1 or total != 1:
        raise IntervalCertificateRefusal("dyadic contribution owners do not cover [0,1]")
    return total


def _sum_probability(pieces: Sequence[_BoundedPiece], dimension: int) -> Any:
    total = _iv_fraction(Fraction(1, 1 << dimension))
    for piece in sorted(pieces, key=lambda item: item.left):
        total += piece.contribution
    return total


def _integrate_plackett(
    formation: ExactHGram,
    *,
    precision_dps: int,
    target_bits: int,
    maximum_intervals: int,
    maximum_depth: int,
) -> ConeProbabilityReceipt:
    correlations = _correlation_enclosures(formation)
    pieces = _valid_descendants(
        correlations,
        Fraction(0),
        Fraction(1),
        0,
        maximum_depth=maximum_depth,
    )
    refinements = len(pieces) - 1
    target_width = Fraction(1, 1 << target_bits)
    probability = _sum_probability(pieces, formation.dimension)
    while _width(probability) > target_width:
        if len(pieces) >= maximum_intervals:
            raise IntervalCertificateRefusal(
                f"probability width {_width(probability)} exceeds 2^-{target_bits} "
                f"at the {maximum_intervals}-interval ceiling"
            )
        owner_index = max(
            range(len(pieces)),
            key=lambda index: (_width(pieces[index].contribution), -pieces[index].left),
        )
        owner = pieces.pop(owner_index)
        midpoint = (owner.left + owner.right) / 2
        children = _valid_descendants(
            correlations,
            owner.left,
            midpoint,
            owner.depth + 1,
            maximum_depth=maximum_depth,
        )
        children.extend(
            _valid_descendants(
                correlations,
                midpoint,
                owner.right,
                owner.depth + 1,
                maximum_depth=maximum_depth,
            )
        )
        pieces.extend(children)
        refinements += len(children) - 1
        probability = _sum_probability(pieces, formation.dimension)

    cover = _cover_width(pieces)
    lower, upper = _bounds(probability)
    widest_piece = max(
        pieces,
        key=lambda piece: (_width(piece.contribution), -piece.left),
    )
    contribution_lower, contribution_upper = _bounds(widest_piece.contribution)
    return ConeProbabilityReceipt(
        dimension=formation.dimension,
        lower=lower,
        upper=upper,
        precision_dps=precision_dps,
        exact_rank=formation.rank,
        minimum_pair_minor=formation.minimum_pair_minor,
        interval_count=len(pieces),
        refinements=refinements,
        maximum_depth=max(piece.depth for piece in pieces),
        cover_width=cover,
        minimum_proved_denominator_lower=min(
            piece.minimum_denominator_lower for piece in pieces
        ),
        widest_owner=DyadicOwner(
            left=widest_piece.left,
            right=widest_piece.right,
            contribution_lower=contribution_lower,
            contribution_upper=contribution_upper,
        ),
        method=(
            "outward Plackett homotopy / exact dyadic interval cover"
            if formation.dimension == 4
            else "outward Plackett homotopy / closed conditional trivariate orthants"
        ),
    )


def _closed_parent_probability(
    formation: ExactHGram,
    *,
    precision_dps: int,
) -> ConeProbabilityReceipt:
    correlations = _correlation_enclosures(formation)
    if formation.dimension == 2:
        probability = iv.mpf(1) / iv.mpf(4) + _asin_interval(correlations[0][1]) / (
            iv.mpf(2) * iv.pi
        )
        method = "closed bivariate orthant arc"
    elif formation.dimension == 3:
        probability = iv.mpf(1) / iv.mpf(8)
        for i, j in combinations(range(3), 2):
            probability += _asin_interval(correlations[i][j]) / (
                iv.mpf(4) * iv.pi
            )
        method = "closed trivariate orthant arc sum"
    else:  # pragma: no cover - caller dispatches higher dimensions separately
        raise IntervalCertificateRefusal("closed parent formula received the wrong dimension")
    lower, upper = _bounds(probability)
    return ConeProbabilityReceipt(
        dimension=formation.dimension,
        lower=lower,
        upper=upper,
        precision_dps=precision_dps,
        exact_rank=formation.rank,
        minimum_pair_minor=formation.minimum_pair_minor,
        interval_count=0,
        refinements=0,
        maximum_depth=0,
        cover_width=Fraction(1),
        minimum_proved_denominator_lower=None,
        widest_owner=None,
        method=method,
    )


def simplicial_gaussian_probability(
    rows: Sequence[Sequence[Any]],
    *,
    target_bits: int = 14,
    precision_schedule: Sequence[int] = (60, 90),
    maximum_intervals: int = 200_000,
    maximum_depth: int = 40,
) -> ConeProbabilityReceipt:
    """Return an outward mass enclosure for one exact simplicial cone.

    ``target_bits`` applies to the total four- or five-dimensional probability
    width.
    A failed interval-domain proof or a width ceiling triggers a complete
    rebuild from the exact H-Gram at the next declared precision.  No rounded
    enclosure is reused as a higher-precision parent.
    """

    _require_backend()
    formation = exact_h_gram(rows)
    if target_bits <= 0:
        raise ValueError("target_bits must be positive")
    if not precision_schedule or any(dps <= 0 for dps in precision_schedule):
        raise ValueError("precision_schedule must contain positive decimal precisions")
    if maximum_intervals < 1 or maximum_depth < 0:
        raise ValueError("interval and depth ceilings must be nonnegative")

    old_precision = iv.prec
    failures: list[str] = []
    try:
        for precision_dps in precision_schedule:
            iv.dps = int(precision_dps)
            try:
                if formation.dimension in (2, 3):
                    return _closed_parent_probability(
                        formation,
                        precision_dps=int(precision_dps),
                    )
                return _integrate_plackett(
                    formation,
                    precision_dps=int(precision_dps),
                    target_bits=target_bits,
                    maximum_intervals=maximum_intervals,
                    maximum_depth=maximum_depth,
                )
            except IntervalCertificateRefusal as exc:
                failures.append(f"dps={precision_dps}: {exc}")
    finally:
        iv.prec = old_precision
    raise IntervalCertificateRefusal(
        "all declared precision rebuilds failed: " + " | ".join(failures)
    )
