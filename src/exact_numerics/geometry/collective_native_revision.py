"""Output-relative arithmetic of one complete multiply/shift/residual revision.

Source premises: finite ordered binary32 RNE; X and controller response h are
nonnegative; Y is the actual numerical ReLU of T. No source execution here.
"""
from fractions import Fraction as Q
from . import ordered_affine_native as A

LAW='complete-native-revision-output-relative-contact/v1'


def constants():
    r=1/(1-A.U)
    return r**3-1,r**2-1,r-1,A.ETA*(r+r*r+r*r*r)


def controller_magnitude(weights,bias,*,extent):
    row=A.nonnegative_row(weights,bias,extent=extent)
    coefficients=tuple(abs(w)+e for w,e in zip(row['weights'],row['error_coefficients']))
    return coefficients,abs(row['bias'])+row['error_constant']


def error_row(weights,bias,*,extent):
    a,b,c,d=constants();h,offset=controller_magnitude(weights,bias,extent=extent)
    return dict(law=LAW,absolute_joined=a,skip=b,hidden=tuple(c*v for v in h),constant=c*offset+d)


def evaluate(row,skip,joined,updated,hidden):
    skip,joined,updated=map(Q,(skip,joined,updated));hidden=tuple(Q(v) for v in hidden)
    if row['law']!=LAW or skip<0 or updated!=max(joined,0) or any(v<0 for v in hidden) or len(hidden)!=len(row['hidden']):
        raise ValueError('Same source skip, rectification and nonnegative hidden response required')
    error=row['absolute_joined']*(2*updated-joined)+row['skip']*skip+row['constant']
    error+=sum((c*v for c,v in zip(row['hidden'],hidden)),Q(0))
    if not (error >= 0):
        raise AssertionError('error >= 0')
    return error


def relative_bound(skip,joined,shift):
    """B2 before source orthant/controller composition; all signs retained."""
    a,b,c,d=constants()
    return a*abs(Q(joined))+b*abs(Q(skip))+c*abs(Q(shift))+d
