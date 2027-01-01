"""Signed-prefix contact for the owned sequential binary32 reduction.

This is proof arithmetic, not a native evaluator. The caller supplies finite
RNE, full order, source operands, numerical-zero/fixed-point semantics and
an admitted enclosure. Exact signed prefixes are not independent states.
"""
from fractions import Fraction as Q
from functools import lru_cache
import numpy as np
from exact_numerics.geometry.ordered_affine_native import U, ETA

LAW = 'ordered-binary32-signed-prefix-contact/v1'
GRID = 2**80


@lru_cache(None)
def growth(extent):
    if type(extent) is not int or extent < 1:
        raise ValueError('Positive full source extent required')
    exact = (1+U)**extent
    upper = Q(-((-exact.numerator*GRID)//exact.denominator), GRID)
    if not (exact <= upper < exact + Q(1, GRID)):
        raise AssertionError('exact <= upper < exact + Q(1, GRID)')
    return upper


def integer_summaries(weights, lower, upper):
    """All arrays use exact integers, with a caller-retained common scale.

    weights: (outputs, extent); operands: (extent, positions). Full zero and
    padded positions remain in extent. Only proved-zero products skip a store
    allowance. No data-dependent reordering or native output is computed.
    """
    w,l,h = (np.asarray(v,dtype=object) for v in (weights,lower,upper))
    if w.ndim != 2 or l.ndim != 2 or l.shape != h.shape or w.shape[1] != l.shape[0]:
        raise ValueError('Full ordered reduction geometry required')
    if not np.all(l <= h):
        raise ValueError('Reversed operand interval')
    if any(type(x) is not int for a in (w,l,h) for x in a.flat):
        raise ValueError('Exact integer arrays required')
    shape=(w.shape[0],l.shape[1])
    pl=np.zeros(shape,object);ph=pl.copy();terms=pl.copy();prefixes=pl.copy();active=pl.copy()
    for j in range(w.shape[1]):
        a=w[:,j,None]*l[j,None,:];b=w[:,j,None]*h[j,None,:]
        tl=np.minimum(a,b);th=np.maximum(a,b)
        pl+=tl;ph+=th
        nonzero=(tl!=0)|(th!=0)
        terms+=np.maximum(abs(tl),abs(th))
        prefixes+=np.where(nonzero,np.maximum(abs(pl),abs(ph)),0)
        active+=nonzero
    return dict(term_magnitude=terms,active_prefix_magnitude=prefixes,
                active_count=active,final_lower=pl,final_upper=ph)


def contact(extent,term_magnitude,active_prefix_magnitude,active_count,
            final_lower,final_upper,bias):
    """OP2, including the final rounded bias even if it might be exact."""
    a,p,lo,hi,b = map(Q,(term_magnitude,active_prefix_magnitude,final_lower,final_upper,bias))
    if a<0 or p<0 or type(active_count) is not int or not 0<=active_count<=extent or lo>hi:
        raise ValueError('Invalid signed-prefix summary')
    q=1+U
    return growth(extent)*(q*U*a+U*p+(q+1)*ETA*active_count)+U*max(abs(lo+b),abs(hi+b))+ETA
