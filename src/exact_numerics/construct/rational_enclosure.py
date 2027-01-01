"""Outward dyadic enclosures with rational sqrt/exp/tanh certificates.

The semantic functions are mathematical real functions. These bounds do not
assert a vendor libm error budget. Fixed grid rounding is outward and exact.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt
from math import isfinite as _isfinite
from numbers import Integral as _Integral, Real as _Real

class Refusal(ValueError):
    pass

def need(condition, message):
    if not condition:
        raise Refusal(message)

def rational(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, _Integral):
        return Fraction(int(value))
    if isinstance(value, _Real):
        need(_isfinite(value), 'coefficient is nonfinite')
        return Fraction(float(value))
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise Refusal('invalid rational coefficient') from None
    raise Refusal('coefficient is not a rational or finite real scalar')

BITS = 120
SCALE = 1 << BITS


def floor_grid(x):
    x = rational(x)
    return Fraction((x.numerator * SCALE) // x.denominator, SCALE)


def ceil_grid(x):
    return -floor_grid(-rational(x))


@dataclass(frozen=True)
class Interval:
    lower: Fraction
    upper: Fraction

    def __post_init__(self):
        lo, hi = rational(self.lower), rational(self.upper)
        need(lo <= hi, 'empty rational interval')
        object.__setattr__(self, 'lower', lo)
        object.__setattr__(self, 'upper', hi)

    @classmethod
    def point(cls, x):
        return cls(x, x)

    @classmethod
    def outward(cls, lo, hi):
        return cls(floor_grid(lo), ceil_grid(hi))

    def __add__(self, other):
        other = as_interval(other)
        return Interval.outward(self.lower + other.lower, self.upper + other.upper)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.upper, -self.lower)

    def __sub__(self, other):
        return self + (-as_interval(other))

    def __rsub__(self, other):
        return as_interval(other) + (-self)

    def __mul__(self, other):
        other = as_interval(other)
        corners = [a*b for a in (self.lower, self.upper) for b in (other.lower, other.upper)]
        return Interval.outward(min(corners), max(corners))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = as_interval(other)
        need(other.upper < 0 or other.lower > 0, 'interval denominator includes zero')
        inverse = Interval.outward(1/other.upper, 1/other.lower)
        return self * inverse

    def square(self):
        lo = 0 if self.lower <= 0 <= self.upper else min(self.lower**2, self.upper**2)
        return Interval.outward(lo, max(self.lower**2, self.upper**2))

    def cube(self):
        return Interval.outward(self.lower**3, self.upper**3)

    def sqrt(self):
        need(self.lower >= 0, 'negative square-root interval')
        return Interval(sqrt_point(self.lower).lower, sqrt_point(self.upper).upper)

    def tanh(self):
        return Interval(tanh_point(self.lower).lower, tanh_point(self.upper).upper)

    def record(self):
        return [str(self.lower), str(self.upper)]

    def contains(self, value):
        value = rational(value)
        return self.lower <= value <= self.upper

    def intersect(self, other):
        other=as_interval(other)
        return Interval(max(self.lower,other.lower),min(self.upper,other.upper))


def as_interval(value):
    return value if isinstance(value, Interval) else Interval.point(value)


def sqrt_point(value):
    value = rational(value)
    need(value >= 0, 'negative square-root argument')
    numerator = value.numerator * SCALE * SCALE
    root = isqrt(numerator // value.denominator)
    low = Fraction(root, SCALE)
    high = low if root * root * value.denominator == numerator else Fraction(root + 1, SCALE)
    return Interval(low, high)


@lru_cache(maxsize=4096)
def exp_point(value):
    value = rational(value)
    need(abs(value) <= 128, 'exp enclosure range requires a new explicit scale contract')
    if value < 0:
        return Interval.point(1) / exp_point(-value)
    if value == 0:
        return Interval.point(1)
    reduced, squares = value, 0
    while reduced > Fraction(1, 8):
        reduced /= 2
        squares += 1
    partial = term = Fraction(1)
    terms = 36
    for n in range(1, terms + 1):
        term *= reduced / n
        partial += term
    first_omitted = term * reduced / (terms + 1)
    tail = first_omitted / (1 - reduced / (terms + 2))
    result = Interval.outward(partial, partial + tail)
    for _ in range(squares):
        result = result.square()
    return result


@lru_cache(maxsize=4096)
def tanh_point(value):
    value = rational(value)
    if value < 0:
        return -tanh_point(-value)
    if value > 32:
        # Monotonic lower bound, exact real upper bound. Never equality to one.
        return Interval(tanh_point(Fraction(32)).lower, 1)
    exponential = exp_point(-2 * value)
    # This scalar map is decreasing in the exponential; retain that relation.
    lo = (1 - exponential.upper) / (1 + exponential.upper)
    hi = (1 - exponential.lower) / (1 + exponential.lower)
    return Interval.outward(lo, hi)


def gelu(value, c, a):
    value = as_interval(value)
    argument = rational(c) * (value + rational(a) * value.cube())
    return Fraction(1, 2) * value * (1 + argument.tanh())


def gelu_derivatives(value,c,a):
    value=as_interval(value);c,a=rational(c),rational(a)
    t=(c*(value+a*value.cube())).tanh()
    complement=(1-t.square()).intersect(Interval(0,1))
    p=c*(1+3*a*value.square())
    q=6*c*a*value
    first=Fraction(1,2)*(1+t)+Fraction(1,2)*value*complement*p
    second=complement*(p+Fraction(1,2)*value*q-value*t*p.square())
    return first,second


def gelu_affine(value,c,a):
    """A rational affine function plus a uniform remainder for the full GELU."""
    value=as_interval(value)
    middle=(value.lower+value.upper)/2
    radius=(value.upper-value.lower)/2
    at_middle=gelu(Interval.point(middle),c,a)
    derivative,_=gelu_derivatives(Interval.point(middle),c,a)
    _,curvature=gelu_derivatives(value,c,a)
    slope=(derivative.lower+derivative.upper)/2
    center_value=(at_middle.lower+at_middle.upper)/2
    error=(at_middle.upper-at_middle.lower)/2
    error+=radius*(derivative.upper-derivative.lower)/2
    error+=max(abs(curvature.lower),abs(curvature.upper))*radius*radius/2
    return slope,center_value-slope*middle,error


def gelu_affine_partition(value,c,a,parts=32):
    """Affine GELU plus its complete residual on a rational interval cover.

    This refines a proof, never the source function. Every subinterval is
    enclosed; endpoint values only propose a slope, not the residual bound.
    """
    need(type(parts) is int and 1<=parts<=4096,'invalid GELU residual partition count')
    value=as_interval(value);c,a=rational(c),rational(a)
    original=gelu_affine(value,c,a)
    if original[2]<=Fraction(1,128) or value.lower==value.upper:return original
    left=gelu(Interval.point(value.lower),c,a);right=gelu(Interval.point(value.upper),c,a)
    secant=((right.lower+right.upper)-(left.lower+left.upper))/(2*(value.upper-value.lower))
    slopes=list(dict.fromkeys((original[0],secant)))
    bounds=[None]*len(slopes);step=(value.upper-value.lower)/parts
    for i in range(parts):
        cell=Interval(value.lower+i*step,value.lower+(i+1)*step)
        gain=(1+(c*(cell+a*cell.cube())).tanh())*Fraction(1,2)
        for j,slope in enumerate(slopes):
            residual=cell*(gain-slope)
            previous=bounds[j]
            bounds[j]=residual if previous is None else Interval(min(previous.lower,residual.lower),
                                                                 max(previous.upper,residual.upper))
    candidates=[original]+[(s,(b.lower+b.upper)/2,(b.upper-b.lower)/2) for s,b in zip(slopes,bounds)]
    return min(candidates,key=lambda candidate:candidate[2])


def check():
    from decimal import Decimal, localcontext
    from random import Random
    from .fractional_count import Refusal
    groups = []
    rng = Random(129470)
    for _ in range(100):
        a, b, c, d = [Fraction(rng.randrange(-1000, 1001), 997) for _ in range(4)]
        left, right = Interval(min(a,b), max(a,b)), Interval(min(c,d), max(c,d))
        for x in (left.lower, (left.lower+left.upper)/2, left.upper):
            for y in (right.lower, (right.lower+right.upper)/2, right.upper):
                need((left+right).contains(x+y) and (left*right).contains(x*y), 'interval arithmetic failure')
                need(left.square().contains(x*x) and left.cube().contains(x**3), 'power enclosure failure')
                if right.lower > 0 or right.upper < 0:
                    need((left/right).contains(x/y), 'division enclosure failure')
        need(floor_grid(a) <= a <= ceil_grid(a), 'outward rounding failure')
    groups.append('outward signed arithmetic, zero-crossing square and division against exact fractions')
    for x in (Fraction(0), Fraction(1,9), Fraction(2), Fraction(1,10**50), Fraction(10**50)):
        bounds = sqrt_point(x)
        need(bounds.lower**2 <= x <= bounds.upper**2, 'integer-root inequality failed')
    groups.append('square-root boundaries checked by exact squaring, including tiny and huge arguments')
    with localcontext() as ctx:
        ctx.prec = 100
        for numerator in range(-128,129):
            x = Fraction(numerator,4)
            decimal = Decimal(x.numerator)/Decimal(x.denominator)
            exp_value = decimal.exp()
            exp_oracle = (Fraction(exp_value.next_minus()), Fraction(exp_value.next_plus()))
            bounds = exp_point(x)
            need(bounds.lower <= exp_oracle[0] <= exp_oracle[1] <= bounds.upper or x == 0,
                 'independent decimal exp enclosure differs')
            e = (2*decimal).exp()
            tanh_value = (e-1)/(e+1)
            error = Fraction(1,10**90)
            bounds = tanh_point(x)
            if x != 0:
                need(bounds.lower <= Fraction(tanh_value)-error and Fraction(tanh_value)+error <= bounds.upper,
                     'independent high-precision tanh reference differs')
            else:
                need(bounds.lower == bounds.upper == 0, 'zero tanh identity failed')
    groups.append('Taylor/ratio exp and tanh enclosures checked against independent 100-digit decimal references')
    bounds = gelu(Interval(-2, 0), Fraction(4,5), Fraction(1,20))
    need(bounds.lower < 0 and bounds.upper == 0, 'negative GELU region was erased')
    for x in (Fraction(-10000), Fraction(10000)):
        bounds = tanh_point(x)
        need(-1 <= bounds.lower <= bounds.upper <= 1 and bounds.lower < bounds.upper,
             'large tanh bound claimed equality')
    for call in (lambda: Interval(2,1), lambda: sqrt_point(-1),
                 lambda: Interval.point(1)/Interval(-1,1), lambda: exp_point(129)):
        try:
            call()
        except Refusal:
            pass
        else:
            raise AssertionError('invalid interval operation accepted')
    groups.append('negative GELU, saturation inequalities and invalid-domain refusals')
    import mpmath as mp
    with mp.workdps(100):
        c,a=Fraction(4,5),Fraction(1,20)
        def mpf(x):return mp.mpf(x.numerator)/x.denominator
        def activation(x):return x/2*(1+mp.tanh(mpf(c)*(x+mpf(a)*x**3)))
        for lower,upper in [(-4,-2),(-2,0),(-1,1),(0,3),(8,10),(-100,-99),(99,100)]:
            interval=Interval(lower,upper)
            slope,intercept,error=gelu_affine(interval,c,a)
            first,second=gelu_derivatives(interval,c,a)
            for t in range(17):
                x=Fraction(lower)+Fraction(t,16)*(upper-lower)
                z=mpf(x)
                value=mpf(slope)*z+mpf(intercept)
                need(abs(activation(z)-value)<=mpf(error)+mp.mpf('1e-80'),'GELU affine remainder failed')
                for order,bound in ((1,first),(2,second)):
                    derivative=mp.diff(activation,z,order)
                    need(mpf(bound.lower)-mp.mpf('1e-80')<=derivative<=mpf(bound.upper)+mp.mpf('1e-80'),
                         'GELU derivative interval failed')
    groups.append('GELU derivative and affine remainder enclose independent high-precision numerical derivatives')
    with mp.workdps(100):
        for c,a in ((Fraction(4,5),Fraction(1,20)),(Fraction(-3,5),Fraction(-1,30))):
            def activation(x):return x/2*(1+mp.tanh(mpf(c)*(x+mpf(a)*x**3)))
            for lower,upper in [(-4,0),(-2,3),(1,4),(-100,-99),(99,100),(0,0),
                                (Fraction(1,3),Fraction(1,3)+Fraction(1,10000))]:
                interval=Interval(lower,upper);old=gelu_affine(interval,c,a)
                slope,intercept,error=gelu_affine_partition(interval,c,a)
                need(error<=old[2],'complete partition worsened its certified remainder')
                for i in range(129):
                    x=Fraction(lower)+Fraction(i,128)*(upper-lower)
                    need(abs(activation(mpf(x))-mpf(slope*x+intercept))<=mpf(error)+mp.mpf('1e-80'),
                         'complete GELU residual cover missed an independent value')
        interval=Interval(-4,0);c,a=Fraction(4,5),Fraction(1,20)
        need(gelu_affine_partition(interval,c,a)[2]<gelu_affine(interval,c,a)[2]/10,
             'wide negative nonlinear residual remained obscured')
        for parts in (0,-1,True,Fraction(3,2),4097):
            try:gelu_affine_partition(interval,c,a,parts)
            except Refusal:pass
            else:raise AssertionError('invalid residual cover accepted')
    groups.append('complete GELU residual covers include signed and singleton domains, improve a loose Taylor bound and refuse invalid partitions')
    return {'status':'pass', 'groups':groups}
