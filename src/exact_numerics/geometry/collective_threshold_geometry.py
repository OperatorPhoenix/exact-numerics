"""Q1-Q4 exact threshold geometry, conditional on the shared source contract.

Pure rational/polynomial proof arithmetic. This is not a native source evaluator
or an admission of independent boundary tuples or fractional original copies.
"""
from fractions import Fraction as Q
try:
    from ..construct import function_identity as P
except ImportError:
    P = None  # type: ignore[assignment]
from . import collective_native_revision as B
from . import collective_revision_guard as G

LAW='collective-shared-source-threshold-geometry/v1'


def _vectors(coefficients,intercepts,slopes):
    c,k,p=(tuple(Q(v) for v in a) for a in (coefficients,intercepts,slopes))
    if not len(c)==len(k)==len(p):raise ValueError('Complete shared site vectors required')
    return c,k,p


def value(coefficients,intercepts,slopes,gain):
    c,k,p=_vectors(coefficients,intercepts,slopes);gain=Q(gain)
    return sum((a*max(Q(0),b+gain*d) for a,b,d in zip(c,k,p)),Q(0))


def knot(coefficients,intercepts,slopes,index):
    c,k,p=_vectors(coefficients,intercepts,slopes)
    if not 0<=index<len(p) or p[index]==0:raise ValueError('A nonzero proposal is required for a finite root')
    tau=1 if p[index]>0 else -1
    delta=tuple(b*p[index]-k[index]*d for b,d in zip(k,p))
    numerator=sum((a*max(Q(0),tau*v) for a,v in zip(c,delta)),Q(0))
    root=-k[index]/p[index]
    return dict(root=root,proposal_sign=tau,determinants=delta,numerator=numerator,
                denominator=abs(p[index]),value=numerator/abs(p[index]))


def analyze(coefficients,intercepts,slopes,lower,upper):
    c,k,p=_vectors(coefficients,intercepts,slopes);lower,upper=map(Q,(lower,upper))
    if lower>upper:raise ValueError('Ordered admitted common-gain bounds required')
    roots={lower,upper};interior=[]
    for i in range(len(p)):
        if not c[i] or not p[i]:continue
        tau=1 if p[i]>0 else -1
        if tau*(k[i]+lower*p[i])<0 and tau*(k[i]+upper*p[i])>0:
            record=knot(c,k,p,i);roots.add(record['root']);interior.append(dict(index=i,**record))
    evaluated=[dict(gain=g,value=value(c,k,p,g)) for g in sorted(roots)]
    for record in interior:
        if not (record['value'] == value(c, k, p, record['root'])):
            raise AssertionError("record['value'] == value(c, k, p, record['root'])")
    return dict(law=LAW,lower=lower,upper=upper,coefficients=c,intercepts=k,slopes=p,
                knots=evaluated,interior=interior,minimum=min(x['value'] for x in evaluated),
                scope='exact conditional envelope minimum; source attainment and family positivity not asserted')


def from_component(error,consumer,skips,proposals,shift,hidden,lower,upper):
    q,x,p=_vectors(consumer,skips,proposals);shift=Q(shift)
    hidden=tuple(map(Q,hidden));c=[];k=[]
    for a,s in zip(q,x):
        # No T/Y or observed rounding error is used to prepare this function.
        base=G.interval(error,s,Q(0),shift,hidden)
        sign=1 if a>=0 else -1
        c.append(a/(1+sign*error['absolute_joined']))
        k.append(s+shift-sign*base['budget'])
    return analyze(c,k,p,lower,upper)


def determinant(k_left,p_left,k_right,p_right):
    """Exact owned polynomial algebra; all repeated atoms retain their alias."""
    return P.add(P.multiply(k_left,p_right),P.multiply(k_right,p_left),-1)


def controller_intercept(skip,hidden,contact,weights,bias,error,sign):
    if sign not in (-1,1) or error['law']!=B.LAW or len(hidden)!=len(weights) or len(hidden)!=len(error['hidden']):
        raise ValueError('Complete shared controller and signed error binding required')
    result=P.multiply(skip,P.constant(1-sign*error['skip']))
    for h,w,e in zip(hidden,weights,error['hidden']):
        result=P.add(result,P.multiply(h,P.constant(Q(w)-sign*e)))
    return P.add(P.add(result,P.constant(Q(bias)-sign*error['constant'])),contact)


def count_one_reduce(poly,atoms):
    """Conditional quotient by one-hot identities; invalid on a free simplex.

    This algebra helper does not establish the source/count-one premise.
    Scaled conditional copies need theta_i**2=lambda*theta_i instead.
    """
    atoms=tuple(atoms)
    if not atoms or len(set(atoms))!=len(atoms):raise ValueError('Distinct original atoms required')
    selected=set(atoms);out={}
    for monomial,coefficient in poly.items():
        found=set(monomial)&selected
        if len(found)>1:continue
        rest=[a for a in monomial if a not in selected]
        key=tuple(sorted(rest+list(found)))
        out[key]=out.get(key,Q(0))+coefficient
    return P.tidy(out)
