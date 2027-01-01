"""SC: one continuous proof coordinate, complete polynomial products, explicit slack.

Pure outward proof arithmetic. No source evaluator or native primitive calls.
Source provenance, stored divisors and actual source incidence are binding duties.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb
import numpy as np
from . import common_native_field as C, producer_native_rows as R
from . import native_rational_response as NR

LAW = 'shared-continuous-native-source-carrier/v1'
DEGREE = 2


def point(x):
    x = np.asarray(x, np.float64)
    return x, x


def rational(q):
    return np.asarray(C.qlower(Q(q))), np.asarray(C.qupper(Q(q)))


def add(a, b):
    v = C.plus(a, b)
    az = (a[0] == 0) & (a[1] == 0); bz = (b[0] == 0) & (b[1] == 0)
    return tuple(np.where(az, b[i], np.where(bz, a[i], v[i])) for i in (0, 1))


def neg(a): return -a[1], -a[0]
def sub(a, b): return add(a, neg(b))


def mul(a, b):
    v = C.times(a, b)
    az = (a[0] == 0) & (a[1] == 0); bz = (b[0] == 0) & (b[1] == 0)
    one = (a[0] == 1) & (a[1] == 1); other = (b[0] == 1) & (b[1] == 1)
    return tuple(np.where(az | bz, 0, np.where(one, b[i], np.where(other, a[i], v[i]))) for i in (0, 1))


def magnitude(a): return np.maximum(abs(a[0]), abs(a[1]))
def symmetric(e): return -e, e


def polynomial_range(coefficients):
    """Owned Bernstein identity, vectorized with outward coefficient arithmetic."""
    lo, hi = coefficients; n = len(lo)-1
    shape = lo.shape[1:]; power = [point(np.zeros(shape)) for _ in range(n+1)]
    for i in range(n+1):
        for k in range(i+1):
            power[k] = add(power[k], mul((lo[i], hi[i]), point(comb(i, k)*2**k*(-1)**(i-k))))
    bernstein = []
    for j in range(n+1):
        b = point(np.zeros(shape))
        for k in range(j+1): b = add(b, mul(power[k], rational(Q(comb(j, k), comb(n, k)))))
        bernstein.append(b)
    return np.minimum.reduce([v[0] for v in bernstein]), np.maximum.reduce([v[1] for v in bernstein])


@dataclass
class Field:
    coefficients: tuple
    remainder: tuple
    domain: str
    dependent: np.ndarray
    clip: tuple | None = None

    def __post_init__(self):
        self.coefficients = tuple(np.asarray(x, np.float64) for x in self.coefficients)
        self.remainder = tuple(np.asarray(x, np.float64) for x in self.remainder)
        self.dependent = np.asarray(self.dependent, bool)
        a, b = self.coefficients; l, h = self.remainder
        R.need(bool(self.domain) and a.shape == b.shape and a.shape[0] == DEGREE+1
               and a.shape[1:] == l.shape == h.shape == self.dependent.shape, 'Incomplete continuous field layout')
        R.need(np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(l).all()
               and np.isfinite(h).all() and (a <= b).all() and (l <= h).all(), 'Nonfinite or reversed proof enclosure')

    @property
    def shape(self): return self.remainder[0].shape

    def bounds(self):
        v = add(polynomial_range(self.coefficients), self.remainder)
        if self.clip is not None: v = np.maximum(v[0], self.clip[0]), np.minimum(v[1], self.clip[1])
        R.need((v[0] <= v[1]).all(), 'Inconsistent source enclosures')
        return v

    def reshape(self, shape):
        return Field(tuple(x.reshape((DEGREE+1,)+tuple(shape)) for x in self.coefficients),
                     tuple(x.reshape(shape) for x in self.remainder), self.domain,
                     self.dependent.reshape(shape), None if self.clip is None else tuple(x.reshape(shape) for x in self.clip))

    def select(self, key):
        if not isinstance(key, tuple): key = (key,)
        return Field(tuple(x[(slice(None),)+key] for x in self.coefficients),
                     tuple(x[key] for x in self.remainder), self.domain, self.dependent[key],
                     None if self.clip is None else tuple(x[key] for x in self.clip))

    def broadcast(self, shape):
        return Field(tuple(np.broadcast_to(x, (DEGREE+1,)+tuple(shape)) for x in self.coefficients),
                     tuple(np.broadcast_to(x, shape) for x in self.remainder), self.domain,
                     np.broadcast_to(self.dependent, shape),
                     None if self.clip is None else tuple(np.broadcast_to(x, shape) for x in self.clip))

    def pad(self, padding):
        return Field(tuple(np.pad(x, ((0, 0),)+tuple(padding)) for x in self.coefficients),
                     tuple(np.pad(x, padding) for x in self.remainder), self.domain, np.pad(self.dependent, padding),
                     None if self.clip is None else tuple(np.pad(x, padding) for x in self.clip))


def constant(value, domain):
    v = np.asarray(value, np.float64); p = np.stack([v, np.zeros_like(v), np.zeros_like(v)])
    return Field(point(p), point(np.zeros_like(v)), domain, np.zeros_like(v, bool), point(v))


def interval(value, domain):
    shape = np.broadcast_shapes(np.shape(value[0]), np.shape(value[1]))
    return Field(point(np.zeros((DEGREE+1,)+shape)), tuple(np.broadcast_to(x, shape) for x in value),
                 domain, np.ones(shape, bool), value)


def affine_coordinate(mid, radius, domain):
    p = np.array([float(mid), float(radius), 0.0]); r = point(np.zeros(()))
    R.need(Q(p[0]) == Q(mid) and Q(p[1]) == Q(radius), 'Exact dyadic parameter cell required')
    return Field(point(p), r, domain, np.asarray(radius != 0))


def same(x, y):
    R.need(x.domain == y.domain and x.shape == y.shape, 'One identical continuous assignment and shape required')


def plus(x, y):
    same(x, y)
    return Field(add(x.coefficients, y.coefficients), add(x.remainder, y.remainder),
                 x.domain, x.dependent | y.dependent)


def negative(x): return Field(neg(x.coefficients), neg(x.remainder), x.domain, x.dependent, None if x.clip is None else neg(x.clip))


def minus(x, y):
    same(x, y)
    return constant(np.zeros(x.shape), x.domain) if x is y else plus(x, negative(y))


def scale(x, weight):
    w = tuple(np.broadcast_to(v, x.shape) for v in weight)
    return Field(mul(x.coefficients, tuple(v[None] for v in w)), mul(x.remainder, w), x.domain,
                 x.dependent & ~((w[0] == 0) & (w[1] == 0)))


def sum_interval(value):
    """Outward proof-only binary64 sum; full extent, no native reassociation."""
    n = value[0].shape[-1]; u = Q(1, 2**53); eta = Q(1, 2**1074)
    R.need(n > 0 and (n+1)*u < 1, 'Finite proof reduction extent required')
    gamma = C.qupper((n+1)*u/(1-(n+1)*u))
    total = np.sum(magnitude(value), axis=-1, dtype=np.float64)
    # Bound the absolute sum even if its own binary64 reduction rounded down.
    underflow = C.qupper(n*eta/(1-n*u))
    total = C.up(C.up(total+underflow)/C.down(1-gamma))
    error = C.up(C.up(gamma*total)+underflow)
    low = C.down(np.sum(value[0], axis=-1, dtype=np.float64)-error)
    high = C.up(np.sum(value[1], axis=-1, dtype=np.float64)+error)
    exact_zero = (value[0] == 0).all(axis=-1) & (value[1] == 0).all(axis=-1)
    R.need(np.isfinite(low).all() and np.isfinite(high).all(), 'Proof arithmetic overflow')
    return np.where(exact_zero, 0, low), np.where(exact_zero, 0, high)


def linear(x, weights):
    """All signed coefficients merge before a Bernstein support is taken."""
    R.need(len(x.shape) == 1 and weights[0].ndim == 2 and weights[0].shape == weights[1].shape
           and weights[0].shape[1] == x.shape[0], 'Complete proof linear layout required')
    p = sum_interval(mul(tuple(v[:, None, :] for v in x.coefficients), tuple(v[None] for v in weights)))
    r = sum_interval(mul(tuple(v[None] for v in x.remainder), weights))
    dep = (((weights[0] != 0) | (weights[1] != 0)) & x.dependent[None]).any(axis=1)
    return Field(p, r, x.domain, dep)


def with_remainder(x, extra, *, clip=None):
    return Field(x.coefficients, add(x.remainder, extra), x.domain, x.dependent, clip)


def product(x, y):
    same(x, y); shape = x.shape
    out = [point(np.zeros(shape)) for _ in range(2*DEGREE+1)]
    for i in range(DEGREE+1):
        for j in range(DEGREE+1):
            out[i+j] = add(out[i+j], mul(tuple(v[i] for v in x.coefficients), tuple(v[j] for v in y.coefficients)))
    tail = [point(np.zeros(shape)) if i <= DEGREE else v for i, v in enumerate(out)]
    tail_bound = polynomial_range(tuple(np.stack([v[k] for v in tail]) for k in (0, 1)))
    remainder = tail_bound
    for term in (mul(polynomial_range(x.coefficients), y.remainder),
                 mul(polynomial_range(y.coefficients), x.remainder), mul(x.remainder, y.remainder)):
        remainder = add(remainder, term)
    p = tuple(np.stack([v[k] for v in out[:DEGREE+1]]) for k in (0, 1))
    return Field(p, remainder, x.domain, x.dependent | y.dependent), tail_bound


def positive(x):
    l, h = x.bounds(); crossing = (l < 0) & (h > 0)
    # Any nominated slope is valid after the complete remainder check below.
    slope = np.divide(h, h-l, out=np.zeros_like(h), where=crossing)
    slope = np.where(l >= 0, 1.0, slope); intercept = np.where(crossing, -slope*l, 0.0)
    y = plus(scale(x, point(slope)), constant(intercept, x.domain))
    residuals = [sub(point(np.maximum(t, 0)), add(mul(point(slope), point(t)), point(intercept)))
                 for t in (l, np.minimum(h, np.maximum(l, 0)), h)]
    r = np.minimum.reduce([v[0] for v in residuals]), np.maximum.reduce([v[1] for v in residuals])
    clip = np.maximum(l, 0), np.maximum(h, 0)
    y = with_remainder(y, r, clip=clip)
    # A zero response proved only on this cell is not constant original ancestry.
    # In particular it cannot authorize restoration from an anchor outside I.
    y.dependent = x.dependent
    return y, r


def maximum(x, y): return plus(y, positive(minus(x, y))[0])


def native_store(x):
    v = x.bounds(); m = magnitude(v)
    R.need(np.isfinite(m).all() and (m < float(R.LIMIT)/2).all(), 'Finite native store premise not proved')
    error = add(mul(point(m), rational(NR.U)), rational(Q(1, 2**149)))[1]
    return with_remainder(x, symmetric(error)), symmetric(error)


def restore_fixed(x, paid):
    """Only source-proved constant ancestry; equal endpoint values do not suffice."""
    paid = np.asarray(paid, np.float64)
    R.need(paid.shape == x.shape and np.isfinite(paid).all(), 'Complete retained native record required')
    mask = ~x.dependent; p = np.stack([paid, np.zeros_like(paid), np.zeros_like(paid)])
    coefficients = tuple(np.where(mask[None], p, v) for v in x.coefficients)
    remainder = tuple(np.where(mask, 0, v) for v in x.remainder)
    clip = None if x.clip is None else tuple(np.where(mask, paid, v) for v in x.clip)
    return Field(coefficients, remainder, x.domain, x.dependent, clip)


def _curve(reader, z):
    c = reader.constants; x = -Q(z); a = c['a']*x
    k = int((a+Q(1, 2))//1)
    R.need(-12 <= k <= 12, 'Range index outside the admitted native chart')
    r = x+k*(c['c1']+c['c2'])
    def horner(names):
        v = Q(0)
        for name in names: v = v*r+c[name]
        return v
    p = horner(['p5', 'p4', 'p3', 'p2', 'p1', 'p0'])
    q = horner(['q2', 'q1', 'q0']); d = q+Q(2)**k*p
    R.need(d > 0, 'Unproved comparison denominator')
    return q/d


def gain(x, reader):
    l, h = x.bounds(); R.need((l >= -8).all() and (h <= 8).all(), 'Actual native gain argument chart not proved')
    slopes = []; intercepts = []; lows = []; highs = []; cells = 0; widths = []
    for lo, hi in zip(l.flat, h.flat):
        lo, hi = Q(float(lo)), Q(float(hi))
        slope = (_curve(reader, hi)-_curve(reader, lo))/(hi-lo) if lo != hi else Q(0)
        intercept = _curve(reader, lo)-slope*lo; pieces = []; a = reader.constants['a']
        for k in range(-12, 13):
            xl = max(-hi, (Q(k)-Q(1, 2))/a); xu = min(-lo, (Q(k)+Q(1, 2))/a)
            if xl <= xu: pieces.append(reader.cell(xl, xu, k, slope, intercept))
        R.need(pieces, 'Missing rational range-cell cover')
        cover = sorted((Q(p['x'][0]), Q(p['x'][1])) for p in pieces)
        R.need(cover[0][0] == -hi and cover[-1][1] == -lo and
               all(a[1] >= b[0] for a, b in zip(cover, cover[1:])), 'Incomplete rational range-cell cover')
        lower = min(Q(p['remainder'][0]) for p in pieces); upper = max(Q(p['remainder'][1]) for p in pieces)
        # Center the already proved residual; this is an algebraic identity.
        middle = (lower+upper)/2; intercept += middle; lower -= middle; upper -= middle
        slopes.append(rational(slope)); intercepts.append(rational(intercept))
        lows.append(C.qlower(lower)); highs.append(C.qupper(upper)); cells += len(pieces)
        widths.append(max(Q(p['native_curve_discrepancy']) for p in pieces))
    def array(v): return tuple(np.asarray([p[k] for p in v]).reshape(x.shape) for k in (0, 1))
    s = array(slopes); b = array(intercepts)
    beta = Field(tuple(np.stack([v, np.zeros_like(v), np.zeros_like(v)]) for v in b),
                 point(np.zeros(x.shape)), x.domain, np.zeros(x.shape, bool))
    r = np.asarray(lows).reshape(x.shape), np.asarray(highs).reshape(x.shape)
    y = with_remainder(plus(scale(x, s), beta), r)
    return y, dict(range_cells=cells, native_discrepancy_max=str(max(widths)),
                   nonlinear_remainder_width=float(np.max(r[1]-r[0])),
                   argument_lower=float(l.min()), argument_upper=float(h.max()),
                   primitive_executions=0, attained_extrema_claim=False)
