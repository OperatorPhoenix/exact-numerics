"""PC: complete signed quadratic hinges on one authenticated parameter carrier.

Pure exact proof arithmetic with the owned outward sqrt enclosure. Source
authentication and L/U applicability are the binding's duties. Root corridors
retain numerical width and possible dependence loss; no source attainment.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import sha256
import json
from ..construct.rational_enclosure import sqrt_point, BITS

LAW = 'complete-signed-common-parameter-quadratic-hinges/v1'
ZERO = Q(0)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def poly(values):
    need(len(values) == 3, 'Complete degree-two coefficient vector required')
    need(all(isinstance(x, (Q, int, str)) and not isinstance(x, bool) for x in values),
         'Exact rational coefficients required; convert numerical operands explicitly')
    return tuple(Q(x) for x in values)


def add(left, right):
    return tuple(a+b for a,b in zip(left,right))


def scale(value, coefficient):
    return tuple(coefficient*x for x in value)


def value(p, x):
    return p[0]+x*(p[1]+x*p[2])


def extremes(p, lo, hi):
    """Exact closed-interval extrema, with rational attaining candidates."""
    need(lo <= hi, 'Reversed parameter interval')
    points = {lo,hi}
    if p[2]:
        stationary = -p[1]/(2*p[2])
        if lo <= stationary <= hi:
            points.add(stationary)
    points = sorted(points)
    vals = [value(p,x) for x in points]
    return min(vals),max(vals),tuple(points)


class IncompleteCover(ValueError):
    def __init__(self, record):
        self.record = record
        super().__init__('Root cover budget exhausted; no complete support issued')


@dataclass(frozen=True)
class Root:
    term: int
    lower: Q
    upper: Q


@dataclass(frozen=True)
class Corridor:
    lower: Q
    upper: Q
    terms: tuple


@dataclass(frozen=True)
class Arrangement:
    source_binding: str
    parameter_domain: str
    lower: Q
    upper: Q
    polynomials: tuple
    labels: tuple
    roots: tuple
    corridors: tuple
    identity: str


def root_bands(p, lo, hi):
    c,b,a = p
    bands = []
    if not a:
        if b:
            r = -c/b
            if lo <= r <= hi:
                bands.append((r,r))
        return bands
    discriminant = b*b-4*a*c
    if discriminant < 0:
        return bands
    if not discriminant:
        r = -b/(2*a)
        return [(r,r)] if lo <= r <= hi else []
    root = sqrt_point(discriminant)
    need(root.lower*root.lower <= discriminant <= root.upper*root.upper,
         'Invalid square-root enclosure')
    for sign in (-1,1):
        pair = sorted((-b+sign*s)/(2*a) for s in (root.lower,root.upper))
        left,right = max(lo,pair[0]),min(hi,pair[1])
        if left <= right:
            bands.append((left,right))
    return bands


def prepare(polynomials, *, source_binding, parameter_domain,
            interval=(Q(-1),Q(1)), labels=None, max_roots=100000):
    need(isinstance(source_binding,str) and bool(source_binding), 'Source binding required')
    need(isinstance(parameter_domain,str) and bool(parameter_domain), 'Original parameter domain required')
    need(type(max_roots) is int and max_roots >= 0, 'Nonnegative root budget required')
    need(len(interval)==2, 'Complete parameter interval required')
    lo,hi = map(Q,interval)
    need(lo <= hi, 'Reversed parameter interval')
    polynomials = tuple(poly(p) for p in polynomials)
    labels = tuple(str(i) for i in range(len(polynomials))) if labels is None else tuple(labels)
    need(len(labels)==len(polynomials) and all(isinstance(x,str) and x for x in labels)
         and len(set(labels))==len(labels), 'Complete distinct source labels required')
    roots = []
    for i,p in enumerate(polynomials):
        for left,right in root_bands(p,lo,hi):
            roots.append(Root(i,left,right))
        if len(roots)>max_roots:
            raise IncompleteCover(dict(status='INCOMPLETE_ROOT_COVER',law=LAW,
                source_binding=source_binding,parameter_domain=parameter_domain,
                original_interval=[str(lo),str(hi)],whole_interval_unprocessed=True,
                processed_polynomials=i+1,total_polynomials=len(polynomials),
                root_bands=len(roots),max_roots=max_roots,complete_positive_certificate=False))
    roots.sort(key=lambda r:(r.lower,r.upper,r.term))
    merged = []
    for r in roots:
        if merged and r.lower <= merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],r.upper)
            merged[-1][2].add(r.term)
        else:
            merged.append([r.lower,r.upper,{r.term}])
    corridors = tuple(Corridor(a,b,tuple(sorted(ids))) for a,b,ids in merged)
    record = dict(law=LAW,source_binding=source_binding,parameter_domain=parameter_domain,
        interval=[str(lo),str(hi)],labels=labels,
        polynomials=[[str(x) for x in p] for p in polynomials],sqrt_bits=BITS)
    identity='common-parameter-arrangement-'+sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return Arrangement(source_binding,parameter_domain,lo,hi,polynomials,labels,
                       tuple(roots),corridors,identity)


def full_value(arrangement, polynomial, weights, x):
    return value(polynomial,x)+sum(w*max(ZERO,value(p,x))
                                  for w,p in zip(weights,arrangement.polynomials))


def support(arrangement, polynomial, weights, *, source_binding, parameter_domain):
    """Complete event sweep; every price uses the same source parameter."""
    need(isinstance(arrangement,Arrangement), 'Complete prepared arrangement required')
    need((source_binding,parameter_domain)==(arrangement.source_binding,arrangement.parameter_domain),
         'Changed source binding or shared original parameter')
    polynomial = poly(polynomial)
    requested_weights = tuple(Q(w) for w in weights)
    need(len(requested_weights)==len(arrangement.polynomials), 'Complete signed recipient required')
    ps = arrangement.polynomials
    # Reuse exact positive homogeneity before bounding root corridors. Every
    # original source label survives in the identity account, including zeros.
    weights=[ZERO]*len(ps);representatives={};identities=[]
    for i,(p,w) in enumerate(zip(ps,requested_weights)):
        factor=next((abs(x) for x in reversed(p) if x),ZERO)
        if not factor:
            identities.append(dict(term=i,representative=None,positive_scale='0'))
            continue
        key=scale(p,1/factor)
        if key not in representatives:
            representatives[key]=(i,factor)
        representative,base_factor=representatives[key]
        ratio=factor/base_factor
        need(p==scale(ps[representative],ratio), 'Nonzero homogeneous identity residual')
        weights[representative]+=w*ratio
        identities.append(dict(term=i,representative=representative,positive_scale=str(ratio)))
    weights=tuple(weights)
    active = [value(p,arrangement.lower)>0 for p in ps]
    joined = polynomial
    for p,w,on in zip(ps,weights,active):
        if on:
            joined=add(joined,scale(p,w))
    cells=[]

    def emit(lo,hi,base,uncertain,kind,root_terms=()):
        low,high,candidates=extremes(base,lo,hi)
        loss_lo=loss_hi=ZERO
        for i in uncertain:
            l,u,_=extremes(ps[i],lo,hi)
            a,b=sorted((weights[i]*max(ZERO,l),weights[i]*max(ZERO,u)))
            loss_lo+=a;loss_hi+=b
        evaluated=[(value(base,z)+sum(weights[i]*max(ZERO,value(ps[i],z)) for i in uncertain),z)
                   for z in candidates]
        vmin,zmin=min(evaluated);vmax,zmax=max(evaluated)
        cells.append(dict(kind=kind,interval=[str(lo),str(hi)],
            joined_polynomial=list(map(str,base)),root_terms=list(root_terms),
            unresolved_terms=list(uncertain),remaining_correction=[str(loss_lo),str(loss_hi)],
            lower=str(low+loss_lo),upper=str(high+loss_hi),
            minimum_candidate=dict(parameter=str(zmin),value=str(vmin)),
            maximum_candidate=dict(parameter=str(zmax),value=str(vmax))))

    previous=arrangement.lower
    for index,c in enumerate(arrangement.corridors):
        if previous<c.lower:
            emit(previous,c.lower,joined,(),'fixed-sign-cell')
        base=joined
        uncertain=[]
        for i in c.terms:
            if active[i]:
                base=add(base,scale(ps[i],-weights[i]))
            low,high,_=extremes(ps[i],c.lower,c.upper)
            if low>=0:
                base=add(base,scale(ps[i],weights[i]))
            elif high>0 and weights[i]:
                uncertain.append(i)
        emit(c.lower,c.upper,base,tuple(uncertain),'root-corridor',c.terms)
        if c.upper<arrangement.upper:
            right=arrangement.corridors[index+1].lower if index+1<len(arrangement.corridors) else arrangement.upper
            need(c.upper<right,'Root corridors not completely merged')
            probe=(c.upper+right)/2
            for i in c.terms:
                on=value(ps[i],probe)>0
                if on!=active[i]:
                    joined=add(joined,scale(ps[i],weights[i] if on else -weights[i]))
                    active[i]=on
        previous=c.upper
    if previous<arrangement.upper or not cells:
        emit(previous,arrangement.upper,joined,(),'fixed-sign-cell')
    need(cells[0]['interval'][0]==str(arrangement.lower)
         and cells[-1]['interval'][1]==str(arrangement.upper)
         and all(a['interval'][1]==b['interval'][0] for a,b in zip(cells,cells[1:])),
         'Incomplete parameter cover')
    minimum_lower=min(Q(c['lower']) for c in cells)
    maximum_upper=max(Q(c['upper']) for c in cells)
    minimum_upper=min(Q(c['minimum_candidate']['value']) for c in cells)
    maximum_lower=max(Q(c['maximum_candidate']['value']) for c in cells)
    need(minimum_lower<=minimum_upper and maximum_lower<=maximum_upper,'Inconsistent complete support')
    return dict(law=LAW,status='COMPLETE_SUPPORT',arrangement=arrangement.identity,
        source_binding=source_binding,parameter_domain=parameter_domain,
        source_interval=[str(arrangement.lower),str(arrangement.upper)],
        polynomial=list(map(str,polynomial)),weights=list(map(str,requested_weights)),
        effective_weights=list(map(str,weights)),homogeneous_identities=identities,
        lower=str(minimum_lower),upper=str(maximum_upper),
        minimum_upper=str(minimum_upper),maximum_lower=str(maximum_lower),
        cells=cells,root_corridors=len(arrangement.corridors),
        maximum_root_corridor_width=str(max((c.upper-c.lower for c in arrangement.corridors),default=ZERO)),
        arithmetic='exact rational quadratic extrema; owned outward root enclosure',
        numerical_width_retained=True,actual_source_attainment=False,
        actual_native_or_future_guarantee=False)


def band_hinges(lower, upper, slope):
    """PC-B components: (polynomial, [(weight, hinge polynomial), ...]).

    Caller must prove lower(z)<=upper(z) on the same parameter domain.
    The source adapter, not this algebraic identity, admits those source bands.
    """
    lower,upper,slope=poly(lower),poly(upper),Q(slope)
    need(0<=slope<=1,'Rectification slope must lie in [0,1]')
    low=((ZERO,ZERO,ZERO),((1-slope,lower),(slope,scale(upper,-1))))
    high=(scale(lower,-slope),((Q(1),add(scale(upper,1-slope),scale(lower,slope))),))
    return low,high
