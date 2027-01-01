"""Source-operand dependent binary32 contacts for an ordered affine reduction.

Separate rounded products, ordered additions from zero, then optional bias.
Finite intermediate RNE semantics and any input orthant need source admission.
This module evaluates a derived inequality; it does not execute native kernels.
"""
from fractions import Fraction as Q

LAW='ordered-binary32-affine-operand-contact/v1'
U=Q(1,2**24)
ETA=Q(1,2**149)


def parameters(extent):
    if type(extent) is not int or extent<1 or (extent+2)*U>=1:
        raise ValueError('Admitted positive full reduction extent required')
    denominator=1-(extent+2)*U
    return (extent+2)*U/denominator, (2*extent+1)*ETA/denominator


def nonnegative_row(weights,bias,*,extent):
    """Exact signed ideal row plus an affine contact price on the SAME x>=0.

    Explicit zero/padded terms may be absent from weights, but extent retains
    every native source reduction step. Incoming errors are not discarded:
    x denotes the actual native operands, not a separate ideal input state.
    """
    weights=tuple(Q(w) for w in weights);bias=Q(bias)
    if len(weights)>extent:raise ValueError('Bound extent drops source terms')
    gamma,underflow=parameters(extent)
    prices=tuple(gamma*abs(w) for w in weights)
    constant=U*abs(bias)+underflow
    return dict(law=LAW,extent=extent,weights=weights,bias=bias,
                error_coefficients=prices,error_constant=constant,
                lower_coefficients=tuple(w-e for w,e in zip(weights,prices)),
                lower_constant=bias-constant,
                upper_coefficients=tuple(w+e for w,e in zip(weights,prices)),
                upper_constant=bias+constant)


def evaluate(row,values):
    values=tuple(Q(x) for x in values)
    if row['law']!=LAW or len(values)!=len(row['weights']) or any(x<0 for x in values):
        raise ValueError('Nonnegative same-source operand binding required')
    ideal=row['bias']+sum((w*x for w,x in zip(row['weights'],values)),Q(0))
    error=row['error_constant']+sum((e*x for e,x in zip(row['error_coefficients'],values)),Q(0))
    return dict(ideal=ideal,error=error,lower=ideal-error,upper=ideal+error)


def scaled_rows(row,weight,values):
    """C3 perspective: consumes actual scaled operands lambda*x, not x."""
    weight=Q(weight);values=tuple(Q(v) for v in values)
    if not 0<=weight<=1 or len(values)!=len(row['weights']) or any(v<0 for v in values):
        raise ValueError('Admitted conditional weight and nonnegative copies required')
    if weight==0 and any(values):raise ValueError('Zero weight requires zero copied state')
    lower=weight*row['lower_constant']+sum((a*x for a,x in zip(row['lower_coefficients'],values)),Q(0))
    upper=weight*row['upper_constant']+sum((a*x for a,x in zip(row['upper_coefficients'],values)),Q(0))
    return lower,upper
