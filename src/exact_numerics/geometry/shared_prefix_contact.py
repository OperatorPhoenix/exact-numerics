"""VI: source-dependent contact of an ordered shared-input native component.

Exact proof arithmetic only. No native/source evaluator. Radius functions are
outer bounds; equal rational identities do not imply zero native relaxation.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from . import exact_rounding_preimage as R, producer_native_rows as P

LAW = 'shared-input-ordered-prefix-contact/v1'


@dataclass(frozen=True)
class Radius:
    slope: Q = Q(0)
    bias: Q = Q(0)
    terms: tuple = ()

    def __post_init__(self):
        P.need(self.slope >= 0 and self.bias >= 0 and all(k >= 0 for k, a, b in self.terms),
               'Nonnegative convex contact coefficients required')

    def at(self, u):
        u = Q(u)
        P.need(0 <= u <= 1, 'Shared stored amplitude outside [0,1]')
        return self.slope*u+self.bias+sum((k*abs(a*u+b) for k, a, b in self.terms), Q(0))

    def scale(self, k):
        k = Q(k)
        P.need(k >= 0, 'Nonnegative contact scaling required')
        return Radius(k*self.slope, k*self.bias, tuple((k*c, a, b) for c, a, b in self.terms if k*c))

    def plus(self, other):
        return Radius(self.slope+other.slope, self.bias+other.bias, self.terms+other.terms)

    def absolute(self, k, a, b):
        k, a, b = Q(k), Q(a), Q(b)
        P.need(k >= 0, 'Nonnegative absolute-value price required')
        if not b:
            return self.plus(Radius(k*abs(a), Q(0)))
        if not a:
            return self.plus(Radius(Q(0), k*abs(b)))
        return Radius(self.slope, self.bias, self.terms+((k, a, b),))

    def maximum(self, lo=0, hi=1):
        lo, hi = Q(lo), Q(hi)
        P.need(0 <= lo <= hi <= 1, 'Ordered shared amplitude interval required')
        return max(self.at(lo), self.at(hi))

    def record(self):
        return dict(slope=str(self.slope), bias=str(self.bias),
                    absolute_terms=[[str(v) for v in row] for row in self.terms])


@dataclass(frozen=True)
class Envelope:
    slope: Q
    bias: Q
    radius: Radius

    def record(self):
        return dict(slope=str(self.slope), bias=str(self.bias), radius=self.radius.record())


def parameters(fmt):
    f = R.format_spec(fmt)
    bias = 2**(f['exponent_bits']-1)-1
    return R.power2(-f['fraction_bits']-1), R.power2(1-bias-f['fraction_bits']), Q(R.finite_domain(f)['largest_finite'])


def finite(a, b, radius, limit):
    maximum = max(abs(b), abs(a+b))+radius.maximum()
    P.need(maximum <= limit, 'Finite native precursor not established')
    return maximum


def affine_store(x, k, c, fmt='binary32'):
    """Real comparison of a SINGLE source store, including native division."""
    u, eta, limit = parameters(fmt)
    k, c = Q(k), Q(c)
    a, b = k*x.slope, k*x.bias+c
    incoming = x.radius.scale(abs(k))
    bound = finite(a, b, incoming, limit)
    error = incoming.scale(1+u).absolute(u, a, b).plus(Radius(Q(0), eta))
    return Envelope(a, b, error), bound


def derive(weights, tail, normalization=None, *, fmt='binary32'):
    """All shared products, fixed tail and optional four-store calibration."""
    P.need(weights, 'Complete nonempty shared weight sequence required')
    weights, tail = tuple(map(Q, weights)), tuple(map(Q, tail))
    u, eta, limit = parameters(fmt)
    P.need(all(abs(w) <= limit for w in weights+tail), 'Finite learned constants required')
    x = Envelope(Q(0), Q(0), Radius())
    steps = []
    for j, w in enumerate(weights):
        product = Radius(u*abs(w), eta) if w else Radius()
        product_bound = finite(w, Q(0), Radius(), limit)
        if j == 0:
            x = Envelope(w, Q(0), product)
            addition_bound = product_bound+product.maximum()
        elif not w:
            addition_bound = finite(x.slope, x.bias, x.radius, limit)
        else:
            a = x.slope+w
            incoming = x.radius.plus(product)
            addition_bound = finite(a, x.bias, incoming, limit)
            radius = incoming.scale(1+u).absolute(u, a, x.bias).plus(Radius(Q(0), eta))
            x = Envelope(a, x.bias, radius)
        steps.append(dict(kind='shared_product_add', ordinal=j, weight=str(w),
                          zero_addition_identity=j == 0 or w == 0,
                          product_precursor_upper=str(product_bound), addition_precursor_upper=str(addition_bound),
                          envelope=x.record()))
    for j, c in enumerate(tail):
        if c:
            x, bound = affine_store(x, 1, c, fmt)
        else:
            bound = finite(x.slope, x.bias, x.radius, limit)
        steps.append(dict(kind='fixed_add', ordinal=j, constant=str(c), precursor_upper=str(bound), envelope=x.record()))
    convolution = x
    if normalization is not None:
        P.need(len(normalization) == 4, 'Mean, paid divisor, gain and offset required')
        mu, divisor, gain, offset = map(Q, normalization)
        P.need(divisor > 0, 'Positive retained native divisor required')
        for name, k, c in [('subtract', Q(1), -mu), ('divide', 1/divisor, Q(0)),
                           ('multiply', gain, Q(0)), ('add', Q(1), offset)]:
            x, bound = affine_store(x, k, c, fmt)
            steps.append(dict(kind='normalization_'+name, factor=str(k), constant=str(c),
                              precursor_upper=str(bound), envelope=x.record()))
    return convolution, x, dict(law=LAW, format=R.format_spec(fmt), weights=list(map(str, weights)),
        tail=list(map(str, tail)), normalization=None if normalization is None else list(map(str, normalization)),
        steps=steps, convolution=convolution.record(), complete=x.record(),
        convex_radius=True, source_native_executions=0, attained_error_extrema=False)


def signed_affine_lower(envelopes, coefficients, lo=0, hi=1):
    """Complete common-amplitude row; exact infimum of the stated outer bound."""
    coefficients = tuple(map(Q, coefficients))
    P.need(len(envelopes) == len(coefficients) and envelopes, 'Complete signed consumer required')
    a = sum((q*x.slope for q, x in zip(coefficients, envelopes)), Q(0))
    b = sum((q*x.bias for q, x in zip(coefficients, envelopes)), Q(0))
    radius = Radius()
    for q, x in zip(coefficients, envelopes):
        radius = radius.plus(x.radius.scale(abs(q)))
    radius.maximum(lo, hi)
    values = [a*Q(t)+b-radius.at(t) for t in (lo, hi)]
    return dict(lower=str(min(values)), merged_slope=str(a), merged_bias=str(b),
                radius=radius.record(), endpoint_values=list(map(str, values)),
                scope='one shared stored amplitude; native contacts enclosed, not independent source states')
