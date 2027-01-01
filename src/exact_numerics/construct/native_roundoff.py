"""Exact upper error propagation for the pinned binary64 source kernels.

This proves differences under the stated primitive contracts. It neither
replaces native arithmetic with real arithmetic nor treats finite tests as
universal kernel validation. The Welford topology is the actual CPU chunk
cascade, including its lane merge and final division, at widths 16, 256 and 768 (the latter admitted by the CC contract).
"""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite as _isfinite
from numbers import Integral as _Integral, Real as _Real
from . import rational_enclosure as E

class _F:
    class Refusal(ValueError):
        pass

    @staticmethod
    def need(condition, message):
        if not condition:
            raise _F.Refusal(message)

    @staticmethod
    def rational(value):
        if isinstance(value, Fraction):
            return value
        if isinstance(value, _Integral):
            return Fraction(int(value))
        if isinstance(value, _Real):
            _F.need(_isfinite(value), 'coefficient is nonfinite')
            return Fraction(float(value))
        if isinstance(value, str):
            try:
                return Fraction(value)
            except (ValueError, ZeroDivisionError):
                raise _F.Refusal('invalid rational coefficient') from None
        raise _F.Refusal('coefficient is not a rational or finite real scalar')

F = _F

LAW='source-cascade-native-binary64-error-envelope/v3'
U=Fraction(1,2**53)
ETA=Fraction(1,2**1074)
MAX=F.rational(float.fromhex('0x1.fffffffffffffp+1023'))


def up(value):
    value=F.rational(value)
    F.need(value>=0,'negative error or magnitude')
    return E.ceil_grid(value)


def rounding(magnitude):return U*F.rational(magnitude)+ETA


def gamma(count):
    F.need(type(count) is int and count>=0 and count*U<1,'invalid rounding path count')
    return count*U/(1-count*U)


@dataclass(frozen=True)
class Bound:
    magnitude: Fraction
    error: Fraction=Fraction(0)

    def __post_init__(self):
        object.__setattr__(self,'magnitude',up(self.magnitude))
        object.__setattr__(self,'error',up(self.error))
        F.need(self.magnitude+self.error<MAX,'possible native overflow')

    def restrict(self,magnitude):
        """Use a separately established identity for the real comparison value."""
        return Bound(min(self.magnitude,F.rational(magnitude)),self.error)

    def __add__(self,other):
        other=as_bound(other)
        magnitude=self.magnitude+other.magnitude
        error=self.error+other.error
        return Bound(magnitude,error+rounding(magnitude+error))

    __sub__=__add__  # Absolute upper bounds; signs are not discarded in the source.

    def __mul__(self,other):
        other=as_bound(other)
        magnitude=self.magnitude*other.magnitude
        error=self.magnitude*other.error+other.magnitude*self.error+self.error*other.error
        return Bound(magnitude,error+rounding(magnitude+error))

    def divide_constant(self,constant):
        value=F.rational(constant);F.need(value>0,'nonpositive constant divisor')
        return Bound(self.magnitude/value,self.error/value+rounding((self.magnitude+self.error)/value))


def as_bound(value):return value if isinstance(value,Bound) else Bound(abs(F.rational(value)))


def stored_ratio(numerator,denominator):
    exact=Fraction(numerator,denominator)
    stored=F.rational(float(exact))
    return Bound(abs(exact),abs(stored-exact))


def welford_errors(magnitude,width=16):
    F.need(type(width) is int and width in (16,256,768),'only source-derived widths 16, 256 and 768 are admitted')
    magnitude=F.rational(magnitude)
    F.need(0<=magnitude<=10**100,'Welford magnitude outside finite premise')
    zero=Bound(0);x=Bound(magnitude)
    def update(state,k):
        _,mean,moment=state
        delta=x-mean
        new_mean=(mean+delta*stored_ratio(1,k)).restrict(magnitude)
        new_moment=(moment+delta*(x-new_mean)).restrict(k*magnitude*magnitude)
        return k,new_mean,new_moment
    def merge(first,second):
        a,ma,sa=first;b,mb,sb=second
        # Under finite intermediate products, the actual c=0/c=1 paths
        # transfer an empty state's counterpart exactly (including its error).
        if not a:return second
        if not b:return first
        delta=mb-ma;c=stored_ratio(b,a+b)
        mean=(ma+c*delta).restrict(magnitude)
        moment=(sa+(sb+delta*delta*c*Bound(a))).restrict((a+b)*magnitude*magnitude)
        return a+b,mean,moment
    records=[]
    for vector in (1,2,4,8):
        count=width//vector
        chunks=(count+15)//16;depth=(chunks-1).bit_length()
        stack=[(0,zero,zero) for _ in range(max(1,depth))]
        for i in range(chunks):
            state=(0,zero,zero)
            for k in range(1,min(16,count-16*i)+1):state=update(state,k)
            stack[0]=merge(stack[0],state)
            mask=i+1;j=1
            while j<depth and mask&1==0:
                stack[j]=merge(stack[j],stack[j-1]);stack[j-1]=(0,zero,zero)
                mask>>=1;j+=1
        for i in range(1,depth):stack[0]=merge(stack[0],stack[i])
        joined=(0,zero,zero)
        for _ in range(vector):joined=merge(joined,stack[0])
        F.need(joined[0]==width,'Welford topology omitted input observations')
        records.append({'vector':vector,'chunks':chunks,'observations':joined[0],
                        'mean_error':joined[1].error,
                        'variance_error':joined[2].divide_constant(width).error})
    return {'mean_error':max(r['mean_error'] for r in records),
            'variance_error':max(r['variance_error'] for r in records),'paths':records}


def dense(magnitudes,errors,weights,bias):
    """Any admitted ordinary binary64 dot reduction of the fixed operands."""
    n=len(magnitudes)
    F.need(n>0 and len(errors)==n and len(weights)==n and bias,'invalid dense geometry')
    out=len(bias)
    F.need(all(F.rational(v)>=0 for v in (*magnitudes,*errors)),'negative dense error premise')
    F.need(all(len(row)==out for row in weights),'dense output geometry differs')
    mags=[];errs=[]
    for j,b in enumerate(bias):
        a=sum(abs(F.rational(row[j]))*F.rational(m) for row,m in zip(weights,magnitudes))+abs(F.rational(b))
        e=sum(abs(F.rational(row[j]))*F.rational(v) for row,v in zip(weights,errors))
        result=Bound(a,e+gamma(2*n+2)*(a+e)+(2*n+2)*ETA/(1-(2*n+2)*U))
        mags.append(result.magnitude);errs.append(result.error)
    return tuple(mags),tuple(errs)


def normalize(magnitudes,errors,sigma,gain,offset,epsilon,*,centered_magnitudes=None):
    """Compare actual Welford/second-pass normalization to the real reference."""
    n=len(magnitudes)
    F.need(n in (16,256,768) and len(errors)==len(gain)==len(offset)==n,'native normalization width differs')
    epsilon=F.rational(epsilon)
    F.need(epsilon>0 and sigma.lower>0,'nonpositive normalization premise')
    errors=tuple(map(F.rational,errors));magnitudes=tuple(map(F.rational,magnitudes))
    F.need(all(v>=0 for v in (*magnitudes,*errors)),'negative normalization error premise')
    input_error=max(errors)
    b=max(m+e for m,e in zip(magnitudes,errors))
    w=welford_errors(b,n)
    root_width={16:4,256:16,768:28}[n]  # rational upper bound on sqrt(width)
    c=min(2*max(magnitudes),root_width*sigma.upper)
    mean_error=input_error+w['mean_error']
    centers=(c,)*n
    if centered_magnitudes is None:
        variance_error=4*c*input_error+4*input_error**2+w['variance_error']
    else:
        centers=tuple(map(F.rational,centered_magnitudes))
        F.need(len(centers)==n and all(v>=0 for v in centers),'invalid centered reference range')
        centers=tuple(min(c,v) for v in centers)
        variance_error=(2*sum(v*e for v,e in zip(centers,errors))+sum(e*e for e in errors))/n+w['variance_error']
    y_error=variance_error+rounding(sigma.upper**2+variance_error)
    lower=sigma.lower**2-y_error;upper=sigma.upper**2+y_error
    F.need(lower>0,'normalization difference bound crosses zero denominator')
    root_lower=E.Interval.point(lower).sqrt().lower
    root_upper=E.Interval.point(upper).sqrt().upper
    root_error=rounding(root_upper)
    rounded_lower=root_lower-root_error
    F.need(rounded_lower>0,'rounded square-root lower endpoint is nonpositive')
    inverse_error=y_error/(2*root_lower**3)
    inverse_error+=root_error/(root_lower*rounded_lower)+rounding(1/rounded_lower)
    inverse=Bound(1/sigma.lower,inverse_error)
    mags=[];errs=[]
    for ci,error,g,shift in zip(centers,errors,gain,offset):
        centered=Bound(ci,error+mean_error+rounding(ci+error+mean_error))
        standardized=(centered*inverse).restrict(root_width)
        result=standardized*as_bound(g)+as_bound(shift)
        mags.append(result.magnitude);errs.append(result.error)
    return tuple(mags),tuple(errs),{'input_error':str(input_error),'mean_error':str(mean_error),
                                 'variance_error':str(variance_error),'inverse_error':str(inverse.error)}


def gelu(magnitude,error,c,a,*,separate_input=False):
    x=Bound(magnitude,error)
    cube=x*x*x
    argument=as_bound(c)*(x+as_bound(a)*cube)
    # Real tanh is 1-Lipschitz. The named MKL VML_HA double unary contract
    # contributes at most one ulp; four unit-roundoffs is conservative here.
    response=Bound(1,argument.error+4*U+ETA)
    value=(as_bound(Fraction(1,2))*x)*(as_bound(1)+response)
    value=value.restrict(magnitude)
    if separate_input:
        F.need(F.rational(c)>0 and F.rational(a)>=0,'global GELU input law needs positive c and nonnegative a')
        # |g'| <= 7/4 follows from |t| sech(t)^2 <= 1/2. Native input
        # displacement and primitive rounding are separate complete terms.
        incoming=F.rational(error)
        native=gelu(F.rational(magnitude)+incoming,0,c,a)
        value=Bound(value.magnitude,min(value.error,Fraction(7,4)*incoming+native.error))
    return value
