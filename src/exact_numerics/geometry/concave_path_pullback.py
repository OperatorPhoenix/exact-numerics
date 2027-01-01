"""Complete concave policy support of an anchored reflected-path box.

Exact rational proof calculations only. Neither box is a native/source state
domain. Source applicability, shared affine images and native allowances are
supplied by authenticated owners, not inferred by these algebraic routines.
"""
from fractions import Fraction as Q
from . import complete_response_slope as S, complete_response_source as T

LAW = 'complete-concave-reflected-path-pullback/v1'


def directed_box(faces, lower, upper, *, representation='minimum-of-affine'):
    """CP-B/CP-E for complete affine faces with their coefficients kept together."""
    S.need(representation == 'minimum-of-affine', 'Concave complete face representation required')
    lo, hi = list(map(Q, lower)), list(map(Q, upper))
    S.need(lo and len(lo) == len(hi) and all(a <= b for a, b in zip(lo, hi)),
           'Complete ordered directed box required')
    S.need(faces, 'All affine faces required')
    rows = []
    for face in faces:
        row = list(map(Q, face['row'])); bias = Q(face['bias'])
        S.need(len(row) == len(lo), 'Incomplete affine face')
        point = [a if w >= 0 else b for a, b, w in zip(lo, hi, row)]
        value = bias + sum((w*x for w, x in zip(row, point)), Q(0))
        rows.append(dict(value=value, point=point))
    chosen = min(range(len(rows)), key=lambda i: (rows[i]['value'], i))
    return dict(law=LAW, lower=rows[chosen]['value'], face=chosen,
                box_witness=rows[chosen]['point'], faces=rows,
                exact_box_minimum=True, source_attainment_claim=False)


def complete_head_box(record, lower, upper, coordinate, contact=0):
    """Exact minimum of each owned T strip over a complete head-argument box.

    Combine a+q*v before minimizing. The positive and negative index sets are
    disjoint; every negative hinge decreases with its own argument. Only q's
    two endpoints are needed because T takes their minimum. A larger affine
    image containing this box would be a different statement: the caller must
    report the loss of shared source dependence from enclosing that image.
    """
    S.need(record['law'] == S.LAW, 'Owned complete signed slope law required')
    lo, hi = list(map(Q, lower)), list(map(Q, upper))
    coordinate, contact = Q(coordinate), Q(contact)
    coeff = list(map(Q, record['coefficients']))
    S.need(len(lo) == len(hi) == len(coeff) and coeff and
           all(a <= b for a, b in zip(lo, hi)), 'Complete ordered head box required')
    pi, ni = record['positive_indices'], record['negative_indices']
    S.need(pi == [i for i, c in enumerate(coeff) if c > 0] and
           ni == [i for i, c in enumerate(coeff) if c < 0], 'Complete signed partition required')
    S.need(list(record['n']) == [-coeff[i] for i in ni] and
           len(record['f']) == len(ni), 'Complete negative response binding required')
    S.need(record['strips'], 'All complete selection strips required')
    result = []
    for j, strip in enumerate(record['strips']):
        S.need(len(strip['a']) == len(strip['v']) == len(pi) and
               strip['lower'] <= strip['upper'], 'Complete ordered strip required')
        eta = coordinate-strip['anchor']; choices = []
        for endpoint in (strip['lower'], strip['upper']):
            prices = [a+endpoint*v for a, v in zip(strip['a'], strip['v'])]
            point = list(lo)
            for i, price in zip(pi, prices):
                point[i] = lo[i] if price >= 0 else hi[i]
            for i in ni:
                point[i] = hi[i]
            positive = sum((price*point[i] for i, price in zip(pi, prices)), Q(0))
            negative = sum((n*S.positive(hi[i]-eta*f)
                            for i, n, f in zip(ni, record['n'], record['f'])), Q(0))
            bound = record['bias']+contact-endpoint*eta+positive-negative
            choices.append(dict(value=bound, endpoint=endpoint, point=point,
                                positive=positive, negative=negative))
        chosen = min(choices, key=lambda r: r['value'])
        # Attainment in the relaxation is exact, but is NOT source attainment.
        read = T.support(record, chosen['point'], coordinate, contact)['strips'][j]['lower']
        S.need(read == chosen['value'], 'Complete head-box attainment mismatch')
        result.append(dict(strip=j, lower=chosen['value'], witness=chosen['point'],
                           endpoint=chosen['endpoint'], endpoints=choices))
    return dict(law=LAW, strips=result, lower=min(r['lower'] for r in result),
                exact_head_box_minimum=True, source_attainment_claim=False,
                affine_image_attainment_claim=False, future_guarantee=False)
