"""Exact sparse supports for signed native producers; no source evaluation.

Rows use actual native coordinates, not independent ideal operands. Crossing
absolute values use an explicit source-range chord. Finite RNE/gradual-underflow
semantics remain a runtime premise. See source-producer-arithmetic/DERIVATION.md.
"""
from fractions import Fraction as Q
import math
from .ordered_affine_native import U, ETA, parameters

LAW = 'source-operand-producer-rows/v1'
LIMIT = Q(2**127)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def bounds(pair):
    need(len(pair) == 2, 'Complete finite range required')
    lo, hi = map(Q, pair)
    need(lo <= hi and max(abs(lo), abs(hi)) < LIMIT, 'Unadmitted finite source range')
    return lo, hi


def absolute_support(pair, shift=0):
    lo, hi = bounds(pair); shift = Q(shift)
    l, h = lo-shift, hi-shift
    if l >= 0:
        return Q(1), -shift, 'proved-nonnegative'
    if h <= 0:
        return Q(-1), shift, 'proved-nonpositive'
    slope = (h+l)/(h-l)
    return slope, -slope*shift-2*l*h/(h-l), 'absolute-chord-relaxation'


def row(terms, bias, origin):
    combined = {}
    for key, coefficient in terms:
        combined[key] = combined.get(key, Q(0))+Q(coefficient)
    return dict(coefficients={k: str(v) for k, v in sorted(combined.items()) if v},
                bias=str(Q(bias)), origin=origin, strict=False)


def evaluate(r, values, weight=1):
    weight = Q(weight)
    need(0 <= weight <= 1, 'Conditional weight outside [0,1]')
    if weight == 0:
        need(all(Q(values[k]) == 0 for k in r['coefficients']), 'Zero weight requires zero copies')
    return weight*Q(r['bias'])+sum((Q(a)*Q(values[k]) for k, a in r['coefficients'].items()), Q(0))


def enclose(output, ideal, bias, errors, error_constant, origin, metadata):
    ideal = list(ideal); errors = list(errors)
    lower = row([(output, 1)]+[(k, -a) for k, a in ideal]+errors,
                -Q(bias)+error_constant, origin+'/lower')
    upper = row([(output, -1)]+ideal+errors,
                Q(bias)+error_constant, origin+'/upper')
    return dict(law=LAW, output=output, rows=[lower, upper],
                ideal=row(ideal, bias, origin+'/ideal'),
                allowance=row(errors, error_constant, origin+'/allowance'), **metadata)


def affine(output, terms, bias, ranges, *, extent):
    """terms retain ordered padding (None,w) and repeated coordinate aliases."""
    terms = [(k, Q(w)) for k, w in terms]; bias = Q(bias)
    need(len(terms) == extent, 'Full ordered native extent, including padding, required')
    gamma, nu = parameters(extent)
    errors = []; e0 = U*abs(bias)+nu; absolute_sum = Q(0); modes = set()
    for key, w in terms:
        if key is None:
            continue
        lo, hi = bounds(ranges[key]); absolute_sum += abs(w)*max(abs(lo), abs(hi))
        s, b, mode = absolute_support((lo, hi)); modes.add(mode)
        errors.append((key, gamma*abs(w)*s)); e0 += gamma*abs(w)*b
    need(absolute_sum+abs(bias)+gamma*absolute_sum+U*abs(bias)+nu < LIMIT,
         'Finite ordered product/add range not established')
    return enclose(output, [(k,w) for k,w in terms if k is not None], bias, errors, e0,
                   output, dict(kind='ordered-affine', extent=extent, signed_modes=sorted(modes),
                                box_allowance=str(gamma*absolute_sum+U*abs(bias)+nu)))


def normalization(output, key, mean, divisor, gain, offset, ranges):
    mean, d, g, b = map(Q, (mean, divisor, gain, offset))
    need(d > 0, 'Positive prepared native divisor required')
    lo, hi = bounds(ranges[key]); z = max(abs(lo-mean), abs(hi-mean)); q=1+U
    # Sufficient finite premises for each separate native operation.
    for scale, addition in ((1, 0), (1/d, 0), (abs(g), 0), (1, abs(b))):
        z = scale*z+addition
        need(z*q+ETA < LIMIT, 'Finite normalization intermediate not established')
        z = z*q+ETA
    a = (q**4-1)*abs(g)/d
    c = q*(q*abs(g)*(q*ETA/d+ETA)+ETA)+U*abs(b)+ETA
    s, intercept, mode = absolute_support((lo, hi), mean)
    return enclose(output, [(key, g/d)], b-g*mean/d, [(key, a*s)], c+a*intercept,
                   output, dict(kind='unfused-fixed-normalization', signed_modes=[mode],
                     prepared_divisor=str(d), box_allowance=str(c+a*max(abs(lo-mean),abs(hi-mean)))))


def mean(output, keys, ranges):
    n=len(keys); need(0 < n < 2**24, 'Exactly represented positive mean extent required')
    den=1-n*U; gamma=n*U/den; nu=n*ETA/den
    price=((1+U)*gamma+U)/n; e0=(1+U)*nu/n+ETA
    total=Q(0); errors=[]; modes=set(); constant=e0
    for k in keys:
        lo,hi=bounds(ranges[k]); total+=max(abs(lo),abs(hi))
        s,b,mode=absolute_support((lo,hi)); modes.add(mode)
        errors.append((k,price*s)); constant+=price*b
    need(total*(1+gamma)+nu < LIMIT, 'Finite ordered mean range not established')
    return enclose(output, [(k,Q(1,n)) for k in keys], 0, errors, constant, output,
                   dict(kind='ordered-add-then-divide', extent=n, signed_modes=sorted(modes),
                        box_allowance=str(price*total+e0)))


def relu(output, key, ranges):
    lo,hi=bounds(ranges[key]); rows=[row([(output,1)],0,output+'/positive'),
                                    row([(output,1),(key,-1)],0,output+'/identity-lower')]
    if lo>=0:
        rows.append(row([(output,-1),(key,1)],0,output+'/positive-equality'))
    elif hi<=0:
        rows.append(row([(output,-1)],0,output+'/zero-equality'))
    else:
        slope=hi/(hi-lo)
        rows.append(row([(output,-1),(key,slope)],-slope*lo,output+'/triangle-relaxation'))
    return dict(law=LAW,output=output,kind='relu',rows=rows)


def stored_row(r, ranges):
    """Signed-safe binary64 storage with complete exact discrepancy readback."""
    exact={k:Q(v) for k,v in r['coefficients'].items()}
    stored={k:float(v) for k,v in exact.items()}; b=float(Q(r['bias']))
    need(all(math.isfinite(v) for v in stored.values()) and math.isfinite(b), 'Nonfinite row storage')
    delta={k:Q(stored[k])-v for k,v in exact.items()}
    worst=Q(b)-Q(r['bias'])+sum((v*bounds(ranges[k])[0 if v>=0 else 1] for k,v in delta.items()),Q(0))
    target=Q(b)+max(Q(0),-worst)
    final=float(target)
    if Q(final)<target:
        final=math.nextafter(final,math.inf)
    need(math.isfinite(final), 'Nonfinite widened storage')
    residual=Q(final)-Q(r['bias'])+sum((v*bounds(ranges[k])[0 if v>=0 else 1] for k,v in delta.items()),Q(0))
    need(residual>=0, 'Stored row fails complete signed readback')
    return dict(coefficients=stored,bias=final,origin=r['origin'],strict=False,
                coefficient_discrepancy={k:str(v) for k,v in delta.items() if v},
                bias_discrepancy=str(Q(final)-Q(r['bias'])),minimum_storage_slack=str(residual),
                exact_aggregation=True)


def conditional_cell(records, ranges, *, frame):
    """Small requested consumer cell; existing source rows must also be joined."""
    from . import conditional_source_rows as C
    rows=[r for record in records for r in record['rows']]
    keys=sorted({k for r in rows for k in r['coefficients']})
    dense=[dict(coefficients=[r['coefficients'].get(k,'0') for k in keys],
                bias=r['bias'],strict=False,origin=r['origin']) for r in rows]
    cell=C.prepare(dense,[[str(v) for v in bounds(ranges[k])] for k in keys],frame=frame)
    return keys,cell,C.perspective(cell)
