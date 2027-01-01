"""Perspective copies and checked supports of an admitted bounded source cell.

This extends the owned affine-row / exact dual-residual pattern to nonnegative
mixing weights. Source applicability and native graph covers remain premises;
the module never turns a relaxed point into an original source witness.
"""
from fractions import Fraction as Q

from . import exact_affine_feasibility as F

LAW = 'conditional-bounded-source-row-support/v1'


def seal(body, prefix):
    return dict(body, id=prefix + F.digest(body))


def prepare(rows, bounds, *, frame):
    F.need(isinstance(frame, str) and bool(frame), 'Bound source frame required')
    limits = [tuple(map(F.number, pair)) for pair in bounds]
    n = len(limits)
    F.need(n > 0 and all(len(p) == 2 and p[0] <= p[1] for p in limits),
           'Complete finite coordinate bounds required')
    source_rows = F.admitted(rows, n)
    F.need(all(not r['strict'] for r in source_rows),
           'Perspective closure requires weak rows; strict source guards stay separate')
    result = list(source_rows)
    for i, (lo, hi) in enumerate(limits):
        for sign, bias, side in ((1, -lo, 'lower'), (-1, hi, 'upper')):
            a = [Q(0)] * n
            a[i] = Q(sign)
            result.append(dict(coefficients=list(map(str, a)), bias=str(bias),
                               strict=False, origin=f'finite-bound/{i}/{side}'))
    return seal(dict(law=LAW+'/cell', frame=frame, dimension=n,
                     source_rows=len(source_rows), rows=result,
                     bounds=[list(map(str, p)) for p in limits]), 'conditional-cell-')


def authenticate(cell):
    F.need(cell == prepare(cell['rows'][:cell['source_rows']], cell['bounds'],
                           frame=cell['frame']), 'Conditional source cell changed')


def perspective(cell):
    authenticate(cell)
    n = cell['dimension']
    rows = [dict(coefficients=r['coefficients']+[r['bias']], bias='0',
                 strict=False, origin='perspective/'+r['origin']) for r in cell['rows']]
    rows += [dict(coefficients=['0']*n+[str(sign)], bias=str(bias),
                  strict=False, origin=label)
             for sign, bias, label in ((1, 0, 'weight/lower'), (-1, 1, 'weight/upper'))]
    return seal(dict(law=LAW+'/perspective', cell=cell['id'], frame=cell['frame'],
                     dimension=n+1, weight_coordinate=n, rows=rows,
                     zero_weight_forces_zero_copy=True,
                     scope='Nonnegative scaled copy of this bounded weak-row cell; no new source admission'),
                'conditional-perspective-')


def certify(cell, objective, constant, multipliers):
    authenticate(cell)
    a = list(map(F.number, objective)); k = F.number(constant)
    weights = list(map(F.number, multipliers)); n = cell['dimension']
    F.need(len(a) == n and len(weights) == len(cell['rows']) and all(w >= 0 for w in weights),
           'Complete objective and nonnegative row prices required')
    transported = [sum((w*Q(row['coefficients'][j]) for w, row in zip(weights, cell['rows'])), Q(0))
                   for j in range(n)]
    offset = sum((w*Q(row['bias']) for w, row in zip(weights, cell['rows'])), Q(0))
    residual = [x-y for x, y in zip(a, transported)]
    support = sum((r*Q(bounds[0 if r >= 0 else 1])
                   for r, bounds in zip(residual, cell['bounds'])), Q(0))
    lower = k-offset+support
    F.need(all(x == y+r for x, y, r in zip(a, transported, residual)),
           'Complete coefficient account differs')
    # Verify the lower implication using the owned exact affine checker. The
    # extra strict row says the proposed lower bound is violated.
    rows = cell['rows']+[dict(coefficients=list(map(str, (-v for v in a))),
                             bias=str(lower-k), strict=True, origin='claimed-lower-violated')]
    prices = list(weights)+[Q(1)]
    for j, r in enumerate(residual):
        index = cell['source_rows'] + 2*j + (0 if r >= 0 else 1)
        prices[index] += abs(r)
    obstruction = dict(schema=F.LAW, source=F.source_id(rows, n), dimension=n, rows=rows,
        status='EMPTY', certificate=dict(nonnegative_original_combination=[
            [i, str(w)] for i, w in enumerate(prices) if w], constant='0', strict=True))
    obstruction['id'] = 'affine-feasibility-'+F.digest(obstruction)
    F.verify(rows, n, obstruction)
    return seal(dict(law=LAW+'/support', cell=cell['id'], frame=cell['frame'],
        objective=list(map(str, a)), constant=str(k), multipliers=list(map(str, weights)),
        transported=list(map(str, transported)), complete_coefficient_defect=list(map(str, residual)),
        defect_box_support=str(support), proved_lower=str(lower),
        coefficient_account_residual='0', nomination_defect_is_zero=not any(residual),
        relaxed_cell_attainment_claim=False, source_attainment_claim=False,
        exact_implication=obstruction), 'conditional-support-')


def verify(cell, record):
    F.need(record == certify(cell, record['objective'], record['constant'], record['multipliers']),
           'Conditional source support changed')
    return dict(checked=True, lower=record['proved_lower'], cell=cell['id'])
