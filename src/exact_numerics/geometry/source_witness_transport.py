"""WT: exact transport of an authenticated CR proof, not source execution.

Actual source inclusion and native applicability are caller obligations. The
same source departure is carried through all rows; u/z remain proof variables.
"""
from fractions import Fraction as Q
from copy import deepcopy
import hashlib
import json
from . import concave_path_region as CR, producer_native_rows as R, complete_response_source as T

LAW = 'shared-source-concave-proof-transport/v1'
REGION_LAW = LAW+'/coordinate-region'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    default=str).encode()).hexdigest()


def release_coordinate(region, record, key):
    """Compose the already-owned T7 coordinate law; preserve the old slice."""
    suffix, head, direct, u, z = layout(region)
    R.need(not region.get('coordinate_port') and key not in suffix+head+direct+u+z,
           'The shared proof coordinate must have a distinct role')
    expected = dict(indices=list(record['negative_indices']),
                    direction=list(map(str, record['f'])),
                    anchors=[str(s['anchor']) for s in record['strips']])
    R.need(region['response_binding'] == expected, 'Changed complete consumer binding')
    template = T.inequalities(record, head, 'coordinate-template', key)
    out = deepcopy(region); old = Q(region['coordinate'])
    corrections = {}
    for jr, keys in enumerate(region['response_ports']):
        for j, (port, f) in enumerate(zip(keys, record['f'])):
            # Match by its unique proof-variable role, never a source label.
            matching = [r for r in out['guards'] if port in r['coefficients']
                        and len(r['coefficients']) > 1]
            R.need(len(matching) == 1, 'Incomplete or ambiguous response guard')
            corrections[matching[0]['origin']] = Q(f)
    for row, ref in zip(out['comparisons'], template['comparisons']):
        corrections[row['origin']] = Q(ref['coefficients'].get(key, '0'))
    for row in out['guards']+out['comparisons']:
        if row['origin'] in corrections:
            c = corrections[row['origin']]
            if c: row['coefficients'][key] = str(c)
            row['bias'] = str(Q(row['bias'])-c*old)
    out['guards'] += template['guards'][:2]
    out['coordinate_port'] = key
    out['law'] = REGION_LAW
    out['base_law'] = CR.LAW
    out['coordinate_transport_law'] = T.LAW+'/existential-source-region'
    out['coordinate_slice_digest'] = digest(region)
    return out


def layout(region):
    R.need(region['law'] in (CR.LAW, REGION_LAW), 'An owned complete CR/WT region is required')
    R.need(not region.get('coordinate_port') if region['law']==CR.LAW else
           region.get('coordinate_port') and region.get('base_law')==CR.LAW,
           'Fixed and free proof-coordinate contracts must have distinct types')
    n, depth = region['suffix_extent'], region['suffix_depth']
    source = region['source_ports']
    suffix = source[:n*depth]
    head = source[n*depth:n*depth+len(region['head_upper'])]
    direct = source[n*depth+len(head):]
    u = region['suffix_upper_ports']
    z = [k for row in region['response_ports'] for k in row]
    R.need(len(suffix) == n*depth and len(u) == n and len(direct) <= 1
           and len(head) == len(region['head_lower']), 'Incomplete source layout')
    R.need(len(set(source+u+z)) == len(source+u+z), 'Source/proof alias collision')
    R.need(not region.get('coordinate_port') or region['coordinate_port'] not in source+u+z,
           'Proof coordinate aliases another role')
    return suffix, head, direct, u, z


def prepare(region, left, right):
    suffix, head, direct, u, z = layout(region)
    keys = set(suffix+head+direct+u+z)
    if region.get('coordinate_port'): keys.add(region['coordinate_port'])
    R.need(set(left) == set(right) == keys, 'Complete endpoint source/proof roles required')
    ends = [{k: Q(v) for k, v in values.items()} for values in (left, right)]
    rows = region['guards']+region['comparisons']
    slacks = [[R.evaluate(r, v) for r in rows] for v in ends]
    R.need(all(x >= 0 for row in slacks for x in row), 'Infeasible endpoint proof')
    for row, a, b in zip(rows, *slacks):
        R.need(not row.get('strict', False) or min(a, b) > 0, 'Strict endpoint comparison fails')
    return dict(law=LAW, region_digest=digest(region), left=ends[0], right=ends[1],
                endpoint_slacks=slacks, actual_source_path_proved=False)


def lift(region, prepared, coordinate, actual_source):
    """Least upward u/z correction; exact WT-B/F account on every complete row."""
    R.need(prepared['law'] == LAW and prepared['region_digest'] == digest(region),
           'Changed region or response/source contract')
    t = Q(coordinate)
    R.need(0 <= t <= 1, 'Interpolation coordinate outside the declared segment')
    suffix, head, direct, u, z = layout(region)
    R.need(set(actual_source) == set(region['source_ports']), 'Complete actual source ports required')
    left, right = prepared['left'], prepared['right']
    base = {k: (1-t)*Q(left[k])+t*Q(right[k]) for k in left}
    actual = dict(base, **{k: Q(v) for k, v in actual_source.items()})
    n, depth = region['suffix_extent'], region['suffix_depth']
    for i, key in enumerate(u):
        actual[key] = max([base[key], Q(0)]+[actual[suffix[k*n+i]] for k in range(depth)])
    binding = region['response_binding']
    for j, keys in enumerate(region['response_ports']):
        coordinate_value = actual[region['coordinate_port']] if region.get('coordinate_port') else Q(region['coordinate'])
        eta = coordinate_value-Q(binding['anchors'][j])
        for key, i, f in zip(keys, binding['indices'], binding['direction']):
            actual[key] = max(base[key], Q(0), R.evaluate(region['head_upper'][i], actual)-eta*Q(f))
    rows = region['guards']+region['comparisons']
    delta = {k: actual[k]-base[k] for k in actual}
    guards = []; comparisons = []
    for row, a, b in zip(rows, *prepared['endpoint_slacks']):
        change = sum((Q(c)*delta[k] for k, c in row['coefficients'].items()), Q(0))
        predicted = (1-t)*Q(a)+t*Q(b)+change
        observed = R.evaluate(row, actual)
        R.need(predicted == observed, 'Whole-row transport identity failed')
        item = dict(origin=row['origin'], baseline=(1-t)*Q(a)+t*Q(b),
                    source_and_proof_change=change, slack=observed, residual=Q(0))
        (guards if len(guards) < len(region['guards']) else comparisons).append(item)
    R.need(all(r['slack'] >= 0 for r in guards), 'Upward lift failed its guards')
    accepted = all(x['slack'] > 0 if r.get('strict', False) else x['slack'] >= 0
                   for r, x in zip(region['comparisons'], comparisons))
    return dict(law=LAW, coordinate=t, values=actual,
                upward_suffix={k: delta[k] for k in u}, upward_response={k: delta[k] for k in z},
                guards=guards, comparisons=comparisons, accepted=accepted,
                actual_source_path_proved=False, future_guarantee=False)


def budgets(region, prepared):
    """WT-G after exact shared-row cancellation; no inverse or fitting."""
    R.need(prepared['region_digest'] == digest(region), 'Changed prepared region')
    suffix, head, direct, u, z = layout(region)
    suffix, head, direct, u, z = map(set, (suffix, head, direct, u, z))
    norms = []
    for lower, upper in zip(region['head_lower'], region['head_upper']):
        lp = {k: Q(v) for k, v in lower['coefficients'].items() if k in u}
        up = {k: Q(v) for k, v in upper['coefficients'].items() if k in u}
        R.need(all(x <= 0 for x in lp.values()) and all(x >= 0 for x in up.values()),
               'Head witness is not the admitted monotone image')
        norms.append(sum(up.values(), Q(0))-sum(lp.values(), Q(0)))
    by_z = {key: norms[i] for row in region['response_ports']
            for key, i in zip(row, region['response_binding']['indices'])}
    offset = len(region['guards']); result = []
    for j, row in enumerate(region['comparisons']):
        a = {k: Q(v) for k, v in row['coefficients'].items()}
        R.need(all(v <= 0 for k, v in a.items() if k in u | z),
               'Upward proof correction has a positive comparison coefficient')
        ks = sum((abs(v) for k, v in a.items() if k in suffix), Q(0))
        ks += sum((-v for k, v in a.items() if k in u), Q(0))
        ks += sum((-v*by_z[k] for k, v in a.items() if k in z), Q(0))
        ke = sum((abs(v) for k, v in a.items() if k in head), Q(0))
        ke += sum((-v for k, v in a.items() if k in z), Q(0))
        kc = sum((abs(v) for k, v in a.items() if k in direct), Q(0))
        margin = min(Q(s[offset+j]) for s in prepared['endpoint_slacks'])
        result.append(dict(origin=row['origin'], endpoint_floor=margin,
            suffix_price=ks, head_contact_price=ke, direct_contact_price=kc,
            equal_coordinate_half_margin_radius=None if ks+ke+kc == 0 else margin/(2*(ks+ke+kc))))
    return dict(law=LAW, rows=result, head_absolute_row_sums=norms,
                original_input_radius_claim=False, source_attainment_claim=False)
