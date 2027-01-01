"""Certified one-dimensional Gaussian calculus for triangular certificates.

The module deliberately keeps every decision-facing number rational.  Irrational
constants and transcendental values are represented by outward ``Fraction``
intervals.  It implements the contract derived in
``A0_QUADRATURE_CONTRACT_DERIVATION.md`` and the linear-depth envelope route from
``A0_COST_MODEL_DERIVATION.md``.

This is a numerical kernel, not a population certificate.  Callers own the region
partition, probability interpretation, and receipt provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb, isqrt
from typing import Callable, Iterable, Sequence


class CertifiedQuadratureRefusal(ValueError):
    """A requested operation is outside the proved numerical contract."""


def _q(value: int | Fraction) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(value)


@dataclass(frozen=True, slots=True)
class RationalInterval:
    """Closed rational interval with outward arithmetic."""

    lower: Fraction
    upper: Fraction

    def __post_init__(self) -> None:
        object.__setattr__(self, "lower", _q(self.lower))
        object.__setattr__(self, "upper", _q(self.upper))
        if self.lower > self.upper:
            raise CertifiedQuadratureRefusal("INTERVAL_ENDPOINT_ORDER")

    @classmethod
    def point(cls, value: int | Fraction) -> "RationalInterval":
        body = _q(value)
        return cls(body, body)

    @classmethod
    def hull(cls, values: Iterable[int | Fraction]) -> "RationalInterval":
        packet = tuple(_q(value) for value in values)
        if not packet:
            raise CertifiedQuadratureRefusal("EMPTY_INTERVAL_HULL")
        return cls(min(packet), max(packet))

    @property
    def width(self) -> Fraction:
        return self.upper - self.lower

    @property
    def midpoint(self) -> Fraction:
        return (self.lower + self.upper) / 2

    def contains(self, value: int | Fraction) -> bool:
        body = _q(value)
        return self.lower <= body <= self.upper

    def contains_interval(self, other: "RationalInterval") -> bool:
        return self.lower <= other.lower and other.upper <= self.upper

    def intersects(self, other: "RationalInterval") -> bool:
        return max(self.lower, other.lower) <= min(self.upper, other.upper)

    def intersection(self, other: "RationalInterval") -> "RationalInterval":
        if not self.intersects(other):
            raise CertifiedQuadratureRefusal("DISJOINT_INTERVAL_INTERSECTION")
        return RationalInterval(max(self.lower, other.lower), min(self.upper, other.upper))

    def clamp(self, lower: int | Fraction, upper: int | Fraction) -> "RationalInterval":
        lo = _q(lower)
        hi = _q(upper)
        if lo > hi or self.upper < lo or self.lower > hi:
            raise CertifiedQuadratureRefusal("INTERVAL_CLAMP_EMPTY")
        return RationalInterval(max(lo, self.lower), min(hi, self.upper))

    def __add__(self, other: int | Fraction | "RationalInterval") -> "RationalInterval":
        rhs = other if isinstance(other, RationalInterval) else RationalInterval.point(other)
        return RationalInterval(self.lower + rhs.lower, self.upper + rhs.upper)

    __radd__ = __add__

    def __neg__(self) -> "RationalInterval":
        return RationalInterval(-self.upper, -self.lower)

    def __sub__(self, other: int | Fraction | "RationalInterval") -> "RationalInterval":
        rhs = other if isinstance(other, RationalInterval) else RationalInterval.point(other)
        return self + (-rhs)

    def __rsub__(self, other: int | Fraction) -> "RationalInterval":
        return RationalInterval.point(other) - self

    def __mul__(self, other: int | Fraction | "RationalInterval") -> "RationalInterval":
        rhs = other if isinstance(other, RationalInterval) else RationalInterval.point(other)
        products = (
            self.lower * rhs.lower,
            self.lower * rhs.upper,
            self.upper * rhs.lower,
            self.upper * rhs.upper,
        )
        return RationalInterval(min(products), max(products))

    __rmul__ = __mul__

    def reciprocal(self) -> "RationalInterval":
        if self.lower <= 0 <= self.upper:
            raise CertifiedQuadratureRefusal("INTERVAL_DIVISION_BY_ZERO")
        return RationalInterval(1 / self.upper, 1 / self.lower)

    def __truediv__(self, other: int | Fraction | "RationalInterval") -> "RationalInterval":
        rhs = other if isinstance(other, RationalInterval) else RationalInterval.point(other)
        return self * rhs.reciprocal()

    def __pow__(self, exponent: int) -> "RationalInterval":
        if exponent < 0:
            return (self.reciprocal()) ** (-exponent)
        if exponent == 0:
            return RationalInterval.point(1)
        if self.lower >= 0:
            return RationalInterval(self.lower**exponent, self.upper**exponent)
        if self.upper <= 0:
            left = self.lower**exponent
            right = self.upper**exponent
            return RationalInterval(min(left, right), max(left, right))
        if exponent % 2:
            return RationalInterval(self.lower**exponent, self.upper**exponent)
        return RationalInterval(0, max((-self.lower) ** exponent, self.upper**exponent))

    def to_wire(self) -> list[str]:
        return [str(self.lower), str(self.upper)]


def _target(bits: int) -> Fraction:
    if bits < 16:
        raise CertifiedQuadratureRefusal("PRECISION_BELOW_16_BITS")
    return Fraction(1, 1 << bits)


def _dyadic_outward(interval: RationalInterval, *, bits: int) -> RationalInterval:
    """Round one interval outward to a fixed dyadic grid.

    The range-reduced exponential squares its bracket repeatedly.  Without this
    exact outward compression, harmless rational denominators square into an
    exponential-size representation—the very cost failure the envelope route is
    designed to avoid.
    """

    scale = 1 << bits
    lower_scaled = interval.lower.numerator * scale // interval.lower.denominator
    upper_scaled = -(
        (-interval.upper.numerator * scale) // interval.upper.denominator
    )
    return RationalInterval(Fraction(lower_scaled, scale), Fraction(upper_scaled, scale))


def sqrt_fraction_bounds(value: Fraction, *, bits: int = 128) -> RationalInterval:
    """Outward dyadic bracket for ``sqrt(value)`` using integer square root."""

    body = _q(value)
    if body < 0:
        raise CertifiedQuadratureRefusal("SQRT_NEGATIVE")
    if body == 0:
        return RationalInterval.point(0)
    scale = 1 << bits
    scaled_numerator = body.numerator * scale * scale
    floor_radicand = scaled_numerator // body.denominator
    root = isqrt(floor_radicand)
    lower = Fraction(root, scale)
    exact = root * root * body.denominator == scaled_numerator
    upper = lower if exact else Fraction(root + 1, scale)
    return RationalInterval(lower, upper)


def _atan_reciprocal_bounds(denominator: int, *, bits: int) -> RationalInterval:
    if denominator <= 1:
        raise CertifiedQuadratureRefusal("ARCTAN_RECIPROCAL_DOMAIN")
    tolerance = _target(bits + 8)
    total = Fraction(0)
    power = denominator
    k = 0
    while True:
        term = Fraction(1, (2 * k + 1) * power)
        signed = term if k % 2 == 0 else -term
        total += signed
        next_power = power * denominator * denominator
        next_term = Fraction(1, (2 * k + 3) * next_power)
        if next_term <= tolerance:
            neighbor = total + (-next_term if k % 2 == 0 else next_term)
            return RationalInterval(min(total, neighbor), max(total, neighbor))
        power = next_power
        k += 1


@lru_cache(maxsize=None)
def pi_bounds(bits: int = 128) -> RationalInterval:
    """Machin-formula outward bracket for pi."""

    left = _atan_reciprocal_bounds(5, bits=bits + 8) * 16
    right = _atan_reciprocal_bounds(239, bits=bits + 8) * 4
    return left - right


@lru_cache(maxsize=None)
def normal_phi_zero_bounds(bits: int = 128) -> RationalInterval:
    two_pi = pi_bounds(bits + 12) * 2
    lower_sqrt = sqrt_fraction_bounds(two_pi.lower, bits=bits + 12)
    upper_sqrt = sqrt_fraction_bounds(two_pi.upper, bits=bits + 12)
    return RationalInterval(
        1 / upper_sqrt.upper,
        1 / lower_sqrt.lower,
    )


def exp_negative_bounds(value: Fraction, *, bits: int = 128) -> RationalInterval:
    """Outward bracket for ``exp(-value)`` for nonnegative rational ``value``."""

    y = _q(value)
    if y < 0:
        raise CertifiedQuadratureRefusal("EXP_NEGATIVE_ARGUMENT_EXPECTED_NONNEGATIVE")
    if y == 0:
        return RationalInterval.point(1)
    scale_power = 0
    reduced = y
    while reduced > 1:
        reduced /= 2
        scale_power += 1
    tolerance = _target(bits + scale_power + 8)
    total = Fraction(1)
    term = Fraction(1)
    n = 0
    bracket = RationalInterval.point(1)
    while True:
        n += 1
        term = term * reduced / n
        total += -term if n % 2 else term
        if term * reduced / (n + 1) <= tolerance:
            next_term = term * reduced / (n + 1)
            neighbor = total + (next_term if n % 2 else -next_term)
            bracket = RationalInterval(min(total, neighbor), max(total, neighbor))
            break
    for _ in range(scale_power):
        bracket = _dyadic_outward(bracket * bracket, bits=bits + 8)
    return bracket.clamp(0, 1)


def normal_density_bounds(value: Fraction, *, bits: int = 128) -> RationalInterval:
    x = _q(value)
    return normal_phi_zero_bounds(bits + 8) * exp_negative_bounds(x * x / 2, bits=bits + 8)


def _normal_cdf_core_nonnegative(value: Fraction, *, bits: int) -> RationalInterval:
    """Core alternating-series bracket for Phi(x), x >= 0."""

    x = _q(value)
    if x < 0:
        raise CertifiedQuadratureRefusal("CDF_CORE_EXPECTED_NONNEGATIVE")
    if x == 0:
        return RationalInterval.point(Fraction(1, 2))
    tolerance = _target(bits + 12)
    total = Fraction(0)
    absolute = x
    k = 0
    while True:
        total += absolute if k % 2 == 0 else -absolute
        next_absolute = absolute * x * x * (2 * k + 1) / (
            2 * (k + 1) * (2 * k + 3)
        )
        tail_is_decreasing = x * x < 2 * (k + 2)
        if tail_is_decreasing and next_absolute <= tolerance:
            neighbor = total + (-next_absolute if k % 2 == 0 else next_absolute)
            series = RationalInterval(min(total, neighbor), max(total, neighbor))
            integral = normal_phi_zero_bounds(bits + 12) * series
            return (RationalInterval.point(Fraction(1, 2)) + integral).clamp(0, 1)
        absolute = next_absolute
        k += 1


def normal_survival_mills_bounds(value: Fraction, *, bits: int = 128) -> RationalInterval:
    """Two-line Mills bracket for Q(x), x > 0."""

    x = _q(value)
    if x <= 0:
        raise CertifiedQuadratureRefusal("MILLS_EXPECTED_POSITIVE")
    density = normal_density_bounds(x, bits=bits + 8)
    return RationalInterval(
        density.lower * x / (x * x + 1),
        density.upper / x,
    ).clamp(0, 1)


def normal_cdf_bounds(
    value: Fraction,
    *,
    bits: int = 128,
    tail_crossover: Fraction = Fraction(4),
) -> RationalInterval:
    """Certified rational enclosure of the standard normal CDF."""

    x = _q(value)
    if x < 0:
        return RationalInterval.point(1) - normal_cdf_bounds(
            -x, bits=bits, tail_crossover=tail_crossover
        )
    if x >= tail_crossover and x > 0:
        return RationalInterval.point(1) - normal_survival_mills_bounds(x, bits=bits)
    return _normal_cdf_core_nonnegative(x, bits=bits)


def normal_survival_bounds(value: Fraction, *, bits: int = 128) -> RationalInterval:
    return RationalInterval.point(1) - normal_cdf_bounds(value, bits=bits)


def normal_cdf_interval(argument: RationalInterval, *, bits: int = 128) -> RationalInterval:
    lower = normal_cdf_bounds(argument.lower, bits=bits)
    upper = normal_cdf_bounds(argument.upper, bits=bits)
    return RationalInterval(lower.lower, upper.upper)


def normal_interval_mass_bounds(
    lower: Fraction,
    upper: Fraction,
    *,
    bits: int = 128,
) -> RationalInterval:
    a = _q(lower)
    b = _q(upper)
    if a > b:
        raise CertifiedQuadratureRefusal("NORMAL_INTERVAL_ENDPOINT_ORDER")
    return (normal_cdf_bounds(b, bits=bits) - normal_cdf_bounds(a, bits=bits)).clamp(0, 1)


@dataclass(frozen=True, slots=True)
class DerivativeBounds:
    """Nonnegative upper bounds on |f|, |f'|, and |f''|."""

    b0: Fraction
    b1: Fraction
    b2: Fraction

    def __post_init__(self) -> None:
        for value in (self.b0, self.b1, self.b2):
            if _q(value) < 0:
                raise CertifiedQuadratureRefusal("NEGATIVE_DERIVATIVE_BOUND")

    @classmethod
    def constant(cls, absolute_value: Fraction) -> "DerivativeBounds":
        return cls(abs(_q(absolute_value)), Fraction(0), Fraction(0))

    def affine_compose(self, slope: Fraction) -> "DerivativeBounds":
        magnitude = abs(_q(slope))
        return DerivativeBounds(self.b0, self.b1 * magnitude, self.b2 * magnitude * magnitude)

    def product(self, other: "DerivativeBounds") -> "DerivativeBounds":
        return DerivativeBounds(
            self.b0 * other.b0,
            self.b1 * other.b0 + self.b0 * other.b1,
            self.b2 * other.b0 + 2 * self.b1 * other.b1 + self.b0 * other.b2,
        )

    def probability_power(self, exponent: int) -> "DerivativeBounds":
        if exponent < 0 or self.b0 > 1:
            raise CertifiedQuadratureRefusal("PROBABILITY_POWER_CONTRACT")
        if exponent == 0:
            return DerivativeBounds.constant(Fraction(1))
        return DerivativeBounds(
            self.b0**exponent,
            exponent * self.b1,
            exponent * (exponent - 1) * self.b1 * self.b1 + exponent * self.b2,
        )


@lru_cache(maxsize=None)
def normal_density_derivative_bounds(bits: int = 128) -> DerivativeBounds:
    phi0 = normal_phi_zero_bounds(bits).upper
    phi1 = normal_density_bounds(Fraction(1), bits=bits).upper
    return DerivativeBounds(phi0, phi1, phi0)


@lru_cache(maxsize=None)
def normal_cdf_derivative_bounds(bits: int = 128) -> DerivativeBounds:
    density = normal_density_derivative_bounds(bits)
    return DerivativeBounds(Fraction(1), density.b0, density.b1)


@dataclass(frozen=True, slots=True)
class QuadratureResult:
    enclosure: RationalInterval
    method: str
    panels: int
    point_evaluations: int
    predicted_point_evaluations: int
    remainder: Fraction


PointEvaluator = Callable[[Fraction], RationalInterval]


def tier0_lipschitz_integral(
    evaluator: PointEvaluator,
    lower: Fraction,
    upper: Fraction,
    *,
    b1: Fraction,
    panels: int,
    nonnegative: bool = True,
) -> QuadratureResult:
    """Always-sound midpoint/Lipschitz interval integration."""

    a = _q(lower)
    b = _q(upper)
    if a > b or panels <= 0 or _q(b1) < 0:
        raise CertifiedQuadratureRefusal("TIER0_ARGUMENT")
    if a == b:
        return QuadratureResult(RationalInterval.point(0), "TIER0", panels, 0, 0, Fraction(0))
    h = (b - a) / panels
    total = RationalInterval.point(0)
    oscillation = _q(b1) * h / 2
    for index in range(panels):
        midpoint = a + (Fraction(2 * index + 1, 2)) * h
        value = evaluator(midpoint)
        lo = value.lower - oscillation
        if nonnegative:
            lo = max(Fraction(0), lo)
        total += RationalInterval(lo, value.upper + oscillation) * h
    return QuadratureResult(
        total,
        "TIER0",
        panels,
        panels,
        panels,
        _q(b1) * (b - a) * h,
    )


def tier1_midpoint_integral(
    evaluator: PointEvaluator,
    lower: Fraction,
    upper: Fraction,
    *,
    b2: Fraction,
    panels: int,
    nonnegative: bool = True,
) -> QuadratureResult:
    """Composite midpoint with the proved B2 remainder."""

    a = _q(lower)
    b = _q(upper)
    if a > b or panels <= 0 or _q(b2) < 0:
        raise CertifiedQuadratureRefusal("TIER1_ARGUMENT")
    if a == b:
        return QuadratureResult(RationalInterval.point(0), "TIER1", panels, 0, 0, Fraction(0))
    h = (b - a) / panels
    estimate = RationalInterval.point(0)
    for index in range(panels):
        midpoint = a + Fraction(2 * index + 1, 2) * h
        estimate += evaluator(midpoint) * h
    remainder = _q(b2) * (b - a) * h * h / 24
    lo = estimate.lower - remainder
    if nonnegative:
        lo = max(Fraction(0), lo)
    return QuadratureResult(
        RationalInterval(lo, estimate.upper + remainder),
        "TIER1",
        panels,
        panels,
        panels,
        remainder,
    )


def _ceil_sqrt_fraction(value: Fraction) -> int:
    body = _q(value)
    if body < 0:
        raise CertifiedQuadratureRefusal("CEIL_SQRT_NEGATIVE")
    root = isqrt(body.numerator // body.denominator)
    while Fraction(root * root) < body:
        root += 1
    return root


def tier1_required_panels(
    interval_length: Fraction,
    b2: Fraction,
    error_budget: Fraction,
) -> int:
    """Closed-form panel count from B2*length*h^2/24 <= budget."""

    length = _q(interval_length)
    curvature = _q(b2)
    budget = _q(error_budget)
    if length < 0 or curvature < 0 or budget <= 0:
        raise CertifiedQuadratureRefusal("TIER1_PANEL_BUDGET")
    if length == 0 or curvature == 0:
        return 1
    return max(1, _ceil_sqrt_fraction(curvature * length**3 / (24 * budget)))


@dataclass(frozen=True, slots=True)
class LinearEnvelopeSegment:
    lower_x: Fraction
    upper_x: Fraction
    lower_slope: Fraction
    lower_intercept: Fraction
    upper_slope: Fraction
    upper_intercept: Fraction
    interpolation_error: Fraction

    def lower_at(self, value: Fraction) -> Fraction:
        return self.lower_slope * value + self.lower_intercept

    def upper_at(self, value: Fraction) -> Fraction:
        return self.upper_slope * value + self.upper_intercept


@dataclass(frozen=True, slots=True)
class LinearEnvelope:
    segments: tuple[LinearEnvelopeSegment, ...]
    point_evaluations: int
    predicted_point_evaluations: int


def build_piecewise_linear_envelope(
    evaluator: PointEvaluator,
    knots: Sequence[Fraction],
    *,
    b2: Fraction,
) -> LinearEnvelope:
    """Build a certified interpolation envelope once for one recursion level."""

    xs = tuple(_q(value) for value in knots)
    if len(xs) < 2 or any(left >= right for left, right in zip(xs, xs[1:])):
        raise CertifiedQuadratureRefusal("ENVELOPE_KNOT_ORDER")
    curvature = _q(b2)
    if curvature < 0:
        raise CertifiedQuadratureRefusal("ENVELOPE_NEGATIVE_B2")
    values = tuple(evaluator(value) for value in xs)
    segments: list[LinearEnvelopeSegment] = []
    for index, (left, right) in enumerate(zip(xs, xs[1:])):
        width = right - left
        error = curvature * width * width / 8
        left_value = values[index]
        right_value = values[index + 1]
        lower_slope = (right_value.lower - left_value.lower) / width
        upper_slope = (right_value.upper - left_value.upper) / width
        segments.append(
            LinearEnvelopeSegment(
                left,
                right,
                lower_slope,
                left_value.lower - lower_slope * left - error,
                upper_slope,
                left_value.upper - upper_slope * left + error,
                error,
            )
        )
    return LinearEnvelope(tuple(segments), len(xs), len(xs))


def _integrate_affine_against_normal(
    slope: Fraction,
    intercept: Fraction,
    lower: Fraction,
    upper: Fraction,
    *,
    bits: int,
) -> RationalInterval:
    mass = normal_interval_mass_bounds(lower, upper, bits=bits)
    first_moment = normal_density_bounds(lower, bits=bits) - normal_density_bounds(
        upper, bits=bits
    )
    return first_moment * slope + mass * intercept


def integrate_piecewise_linear_envelope(
    envelope: LinearEnvelope,
    *,
    bits: int = 128,
    nonnegative: bool = True,
) -> QuadratureResult:
    """Integrate an inner envelope with closed-form Gaussian moments."""

    total_lower = Fraction(0)
    total_upper = Fraction(0)
    for segment in envelope.segments:
        lower_value = _integrate_affine_against_normal(
            segment.lower_slope,
            segment.lower_intercept,
            segment.lower_x,
            segment.upper_x,
            bits=bits,
        )
        upper_value = _integrate_affine_against_normal(
            segment.upper_slope,
            segment.upper_intercept,
            segment.lower_x,
            segment.upper_x,
            bits=bits,
        )
        total_lower += lower_value.lower
        total_upper += upper_value.upper
    if nonnegative:
        total_lower = max(Fraction(0), total_lower)
    return QuadratureResult(
        RationalInterval(total_lower, total_upper),
        "ENVELOPE_GAUSSIAN_MOMENTS",
        len(envelope.segments),
        envelope.point_evaluations,
        envelope.predicted_point_evaluations,
        Fraction(0),
    )


def predicted_linear_depth_evaluations(panel_counts: Sequence[int]) -> int:
    if not panel_counts or any(count <= 0 for count in panel_counts):
        raise CertifiedQuadratureRefusal("LINEAR_COST_PANEL_COUNTS")
    return sum(count + 1 for count in panel_counts)


def predicted_naive_nested_evaluations(panel_counts: Sequence[int]) -> int:
    if not panel_counts or any(count <= 0 for count in panel_counts):
        raise CertifiedQuadratureRefusal("NAIVE_COST_PANEL_COUNTS")
    total = 1
    for count in panel_counts:
        total *= count
    return total


def require_envelope_route(depth: int, *, shallow_depth_limit: int = 3) -> None:
    if depth > shallow_depth_limit:
        raise CertifiedQuadratureRefusal("DEEP_NAIVE_NESTING_FORBIDDEN_USE_ENVELOPE")


def require_cost_model_match(*, realized: int, predicted: int) -> None:
    if realized != predicted:
        raise CertifiedQuadratureRefusal("ENVELOPE_COST_MODEL_MISMATCH")


def binomial_rank_probability_bounds(
    trials: int,
    exceeders: int,
    exceedance_probability: RationalInterval,
) -> RationalInterval:
    if trials < 0 or not 0 <= exceeders <= trials:
        raise CertifiedQuadratureRefusal("BINOMIAL_RANK_ARGUMENT")
    p = exceedance_probability.clamp(0, 1)
    return RationalInterval.point(comb(trials, exceeders)) * (p**exceeders) * (
        (RationalInterval.point(1) - p) ** (trials - exceeders)
    )


def lifted_rank_row_bounds(
    trials: int,
    threshold: Fraction,
    *,
    bits: int = 128,
) -> tuple[RationalInterval, ...]:
    """Binomial-Phi rank row for iid unseen coordinates in the lifted frame."""

    probability = normal_survival_bounds(threshold, bits=bits)
    return tuple(
        binomial_rank_probability_bounds(trials, rank, probability)
        for rank in range(trials + 1)
    )


def centered_e2_bounds(value: Fraction, *, bits: int = 128) -> RationalInterval:
    """Exact m=2 centered E-family anchor: E_2(v,1)=2*Q(v*sqrt(2))."""

    v = _q(value)
    sqrt_two = sqrt_fraction_bounds(Fraction(2), bits=bits + 12)
    argument = sqrt_two * v
    # Q is decreasing, so interval endpoints reverse.
    lower_q = normal_survival_bounds(argument.upper, bits=bits)
    upper_q = normal_survival_bounds(argument.lower, bits=bits)
    return (RationalInterval(lower_q.lower, upper_q.upper) * 2).clamp(0, 1)


def centered_e_family_bounds(
    block_size: int,
    threshold: Fraction,
    exceeders: int,
    *,
    bits: int = 128,
) -> RationalInterval:
    """Typed centered E-family surface.

    Only the twice-derived m=2 anchor is implemented here.  The lifted iid rank
    calculus is *not* a substitute for centered exchangeable ranks.
    """

    if block_size == 2 and exceeders == 1:
        return centered_e2_bounds(threshold, bits=bits)
    raise CertifiedQuadratureRefusal("CENTERED_E_FAMILY_GENERAL_FOURIER_OWNER_REQUIRED")


__all__ = [
    "CertifiedQuadratureRefusal",
    "DerivativeBounds",
    "LinearEnvelope",
    "LinearEnvelopeSegment",
    "QuadratureResult",
    "RationalInterval",
    "binomial_rank_probability_bounds",
    "build_piecewise_linear_envelope",
    "centered_e2_bounds",
    "centered_e_family_bounds",
    "exp_negative_bounds",
    "integrate_piecewise_linear_envelope",
    "lifted_rank_row_bounds",
    "normal_cdf_bounds",
    "normal_cdf_derivative_bounds",
    "normal_cdf_interval",
    "normal_density_bounds",
    "normal_density_derivative_bounds",
    "normal_interval_mass_bounds",
    "normal_phi_zero_bounds",
    "normal_survival_bounds",
    "normal_survival_mills_bounds",
    "pi_bounds",
    "predicted_linear_depth_evaluations",
    "predicted_naive_nested_evaluations",
    "require_cost_model_match",
    "require_envelope_route",
    "sqrt_fraction_bounds",
    "tier0_lipschitz_integral",
    "tier1_midpoint_integral",
    "tier1_required_panels",
]
