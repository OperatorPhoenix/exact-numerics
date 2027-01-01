"""Native response inclusions on an issued, shared source partition.

This checks G3 conditional on the caller's certified source intervals/cover.
It neither authenticates a whole upstream proof nor establishes realizability.
No source evaluator, labels, response fit or global affine remainder is used.
"""
from fractions import Fraction as Q
from itertools import product
from . import native_response_order as N
from .exact_affine_feasibility import need

LAW = 'same-guard-native-response-inclusion/v1'


def interval(values):
    need(isinstance(values, list) and len(values) == 2, 'Two exact interval endpoints required')
    lo, hi = map(Q, values)
    need(lo <= hi, 'Reversed issued interval')
    return lo, hi


def forbidden(previous, included):
    """A real native value admitted by the old interval but excluded by G3."""
    lo, hi = previous
    result = []
    for side, request in [('lower', lo), ('upper', -hi)]:
        candidate = N.R.least_native('binary32', request)['candidate']
        if candidate is None:
            continue
        value, bits = Q(candidate['value']), candidate['bits']
        if side == 'upper':
            value, bits = -value, bits ^ 0x80000000
        if lo <= value <= hi and not included[0] <= value <= included[1]:
            result.append(dict(value=str(value), bits=bits, side=side,
                               reason='outside same-guard native response inclusion'))
    return result


def derive(reader, parent, rows):
    reader.context()
    keys = {'source', 'issued_proof', 'basis', 'argument_wire', 'response_wire',
            'shape', 'choices', 'primitive_contract'}
    need(type(parent) is dict and set(parent) == keys, 'Complete issued source binding required')
    need(parent['primitive_contract'] == reader.contract['id'], 'Changed native response contract')
    need(all(isinstance(parent[k], str) and parent[k] for k in
             ('source', 'issued_proof', 'basis', 'argument_wire', 'response_wire')),
         'Nonempty source and shared-assignment identities required')
    shape, choices = parent['shape'], parent['choices']
    need(isinstance(shape, list) and all(type(n) is int and n > 0 for n in shape),
         'Complete positive response shape required')
    need(type(choices) is int and choices > 0, 'Nonempty shared guard cover required')
    expected = {(i, tuple(at)) for i in range(choices)
                for at in product(*(range(n) for n in shape))}
    need(isinstance(rows, list) and len(rows) == len(expected), 'Complete guard/response roster required')
    seen, output = set(), []
    for row in rows:
        need(type(row) is dict and set(row) == {'basis', 'guard', 'coordinate', 'argument', 'previous'},
             'Complete conditional response row required')
        need(row['basis'] == parent['basis'], 'Changed common original assignment')
        need(type(row['guard']) is int and isinstance(row['coordinate'], list)
             and all(type(v) is int for v in row['coordinate']), 'Typed original guard and coordinate required')
        key = row['guard'], tuple(row['coordinate'])
        need(key in expected and key not in seen, 'Missing or repeated source guard/response')
        seen.add(key)
        argument, previous = interval(row['argument']), interval(row['previous'])
        evidence = reader.interval(*map(str, argument), function='sigmoid')
        need(evidence['status'] == 'INCLUDED', 'Issued source argument has no finite native value')
        included = Q(evidence['output']['lower']), Q(evidence['output']['upper'])
        intersection = max(previous[0], included[0]), min(previous[1], included[1])
        need(intersection[0] <= intersection[1], 'Inconsistent issued source/response inclusions')
        output.append(dict(**row, native_response=evidence,
            intersection=list(map(str, intersection)),
            previous_width=str(previous[1]-previous[0]),
            intersection_width=str(intersection[1]-intersection[0]),
            excluded_native_pairs=forbidden(previous, included)))
    need(seen == expected, 'Incomplete shared response roster')
    output.sort(key=lambda r: (r['guard'], r['coordinate']))
    result = dict(law=LAW, parent=parent, rows=output,
        premises=['issued source cover is disjoint/exhaustive on its admitted domain',
                  'each argument and previous interval is valid under that SAME guard',
                  'source operation is the pinned native sigmoid with this runtime contract'],
        guard_required_at_consumption=True, upstream_proof_replayed=False,
        original_realizability_claim=False, within_guard_dependencies_eliminated=False,
        attained_extrema_claim=False, complete_decision_claim=False, future_claim=False,
        scalar_native_interval_calls=len(rows), native_exp_endpoint_values=2*len(rows),
        complete_source_evaluations=0, original_model_queries=0)
    result['id'] = 'guarded-native-response-' + N.A.digest(result)
    return result


def verify(reader, record):
    need(record.get('law') == LAW, 'Changed guarded response law')
    rows = [{k: r[k] for k in ('basis', 'guard', 'coordinate', 'argument', 'previous')}
            for r in record['rows']]
    need(record == derive(reader, record['parent'], rows), 'Changed conditional response certificate')
    return True
