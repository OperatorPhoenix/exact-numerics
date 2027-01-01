"""Exact expressivity check for an existing complete-response certificate.

No source guard, selection map, native allowance or reference is refitted.
An upper witness excludes only this frozen common-coordinate proof class.
"""
from fractions import Fraction as Q
from . import complete_response_source as T, complete_response_slope as S

LAW = 'complete-response-coordinate-feasibility/v1'


def lines(record, arguments, contact=0, *, owner=None):
    S.need(record['law'] == S.LAW, 'Owned complete selection record required')
    x = list(map(Q, arguments)); contact = Q(contact)
    S.need(len(x) == len(record['coefficients']), 'Complete source arguments required')
    t = [x[i] for i in record['positive_indices']]
    u = [x[i] for i in record['negative_indices']]
    out = []
    for ir, r in enumerate(record['strips']):
        anchor, lo, hi = map(Q, (r['anchor'], r['lower'], r['upper']))
        center = anchor + sum((v*a for v,a in zip(r['v'], t)), Q(0))
        base = record['bias'] + contact + sum((v*a for v,a in zip(r['a'], t)), Q(0))
        m, b = -lo, base + lo*center
        jumps = {center: lo-hi}
        for n, f, a in zip(record['n'], record['f'], u):
            a = a + anchor*f
            if f > 0: m += n*f; b -= n*a
            elif f == 0: b -= n*max(a,Q(0))
            if f:
                knot = a/f
                jumps[knot] = jumps.get(knot,Q(0))-n*abs(f)
        S.need(m >= 0, 'Invalid left resource support slope')
        out.append(dict(slope=m, intercept=b, owner=owner, strip=ir, start=None))
        for knot, dm in sorted(jumps.items()):
            S.need(dm <= 0, 'Nonconcave coordinate support')
            if dm:
                m += dm; b -= dm*knot
                out.append(dict(slope=m, intercept=b, owner=owner, strip=ir, start=knot))
        S.need(m <= 0, 'Invalid right resource support slope')
    return out


def envelope(rows):
    S.need(bool(rows), 'A complete nonempty collection is required')
    by_slope = {}
    for i,row in enumerate(rows):
        m,b = Q(row['slope']),Q(row['intercept'])
        if m not in by_slope or b < by_slope[m][0]: by_slope[m] = (b,i)
    hull = []
    for m,(b,index) in sorted(by_slope.items(), reverse=True):
        at = None
        while hull:
            old = hull[-1]
            at = (b-old['intercept'])/(old['slope']-m)
            if old['start'] is None or at > old['start']: break
            hull.pop()
        hull.append(dict(slope=m,intercept=b,index=index,start=at if hull else None))
    return hull


def value(rows, coordinate):
    x = Q(coordinate)
    return min(Q(r['slope'])*x+Q(r['intercept']) for r in rows)


def maximize(rows, domain=None):
    """Exact concave PL maximum, with a checkable global upper certificate."""
    hull = envelope(rows)
    if domain is None:
        S.need(hull[0]['slope'] >= 0 and hull[-1]['slope'] <= 0,
               'Coordinate upper bound is unbounded on the real line')
        lo = hi = None; points = {Q(0)}
    else:
        S.need(len(domain)==2, 'Closed coordinate interval required')
        lo,hi = map(Q,domain); S.need(lo<=hi, 'Empty coordinate interval')
        points = {lo,hi}
    points |= {r['start'] for r in hull if r['start'] is not None and
               (lo is None or lo<=r['start']<=hi)}
    x = min(points,key=lambda p:(-value(rows,p),p)); gamma = value(rows,x)
    active = [i for i,r in enumerate(rows) if Q(r['slope'])*x+Q(r['intercept'])==gamma]
    zero = next((i for i in active if Q(rows[i]['slope'])==0), None)
    positive = next((i for i in active if Q(rows[i]['slope'])>0), None)
    negative = next((i for i in active if Q(rows[i]['slope'])<0), None)
    if zero is not None: kind, indices, weights = 'constant-upper-line',[zero],[Q(1)]
    elif positive is not None and negative is not None:
        a,b = Q(rows[positive]['slope']),Q(rows[negative]['slope'])
        kind,indices,weights = 'balanced-upper-lines',[positive,negative],[-b/(a-b),a/(a-b)]
    elif lo is not None and x==lo and negative is not None:
        kind,indices,weights = 'left-domain-endpoint',[negative],[Q(1)]
    elif hi is not None and x==hi and positive is not None:
        kind,indices,weights = 'right-domain-endpoint',[positive],[Q(1)]
    elif lo is not None and lo==hi:
        kind,indices,weights = 'singleton-domain',[active[0]],[Q(1)]
    else: raise AssertionError('No exact upper witness at the proposed maximum')
    m = sum((w*Q(rows[i]['slope']) for w,i in zip(weights,indices)),Q(0))
    b = sum((w*Q(rows[i]['intercept']) for w,i in zip(weights,indices)),Q(0))
    S.need(sum(weights,Q(0))==1 and min(weights)>=0 and m*x+b==gamma,
           'Invalid convex upper witness')
    if kind in ('constant-upper-line','balanced-upper-lines'): S.need(m==0 and b==gamma,'Upper cancellation failed')
    elif kind=='left-domain-endpoint': S.need(m<=0 and x==lo,'Left upper witness failed')
    elif kind=='right-domain-endpoint': S.need(m>=0 and x==hi,'Right upper witness failed')
    return dict(law=LAW,maximum=gamma,coordinate=x,domain=domain,
                upper=dict(kind=kind,indices=indices,weights=weights,slope=m,intercept=b),
                hull=hull,source_family_implication=False,source_extremum=False)


def assess(requests, domain=None):
    """One shared coordinate, complete strips, all supplied rival obligations."""
    rows=[]
    for i,r in enumerate(requests): rows.extend(lines(r['record'],r['arguments'],r.get('contact',0),owner=i))
    result=maximize(rows,domain)
    actual=[T.support(r['record'],r['arguments'],result['coordinate'],r.get('contact',0))['lower']
            for r in requests]
    S.need(min(actual)==result['maximum'],'Owned T lower witness differs from exact upper')
    result['comparison_lowers']=actual;result['lines']=rows
    result['strict_weak_conditions_at_witness']=all(v>0 if r.get('strict',False) else v>=0 for v,r in zip(actual,requests))
    result['negative_optimum_excludes_frozen_common_coordinate']=result['maximum']<0
    return result
