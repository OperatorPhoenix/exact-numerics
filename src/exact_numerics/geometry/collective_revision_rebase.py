"""RB: complete finite boundary remainder composed with owned B6.

Exact rational proof arithmetic only. Source incidence, reference provenance,
gain/native correspondence and shared boundary feasibility remain premises.
This is neither a source evaluator nor an independent family certificate.
"""
from fractions import Fraction as Q
from . import collective_native_revision as B
from . import collective_revision_consumer as C
from . import ordered_affine_native as A

LAW = 'complete-coupled-revision-rebase/v1'


def dot(a, b):
    if len(a) != len(b):
        raise ValueError('Complete matching extents required')
    return sum((Q(x)*Q(y) for x, y in zip(a, b)), Q(0))


def matrix(a):
    return tuple(tuple(Q(x) for x in row) for row in a)


def prepare(r, incoming, reference, gain_weights, shift_weights, shift_bias,
            gain_slopes, lower, upper, *, proof_rows=None):
    """Use exact coefficients; enclosures require the explicit RB6 remainder."""
    r, incoming, lower, upper = map(matrix, (r, incoming, lower, upper))
    V, W = map(matrix, (gain_weights, shift_weights))
    b0, f0 = (tuple(map(Q, x)) for x in (shift_bias, gain_slopes))
    ref = {k: matrix(reference[k]) for k in ('X', 'P', 'T', 'Y')}
    ref.update({k: tuple(map(Q, reference[k])) for k in ('h', 'g')})
    channels, hidden = len(r), len(ref['h'])
    if not channels or not hidden or not r[0]:
        raise ValueError('Nonempty complete revision required')
    sites = len(r[0])
    matrices = [r, incoming, lower, upper, *(ref[k] for k in ('X', 'P', 'T', 'Y'))]
    if any(len(a) != channels or any(len(row) != sites for row in a) for a in matrices):
        raise ValueError('Complete channel/site extents required')
    if any(len(a) != channels or any(len(row) != hidden for row in a) for a in (V, W)):
        raise ValueError('One shared hidden interface required')
    if any(len(a) != channels for a in (b0, f0, ref['g'])):
        raise ValueError('Complete gain and shift rows required')
    if any(x < 0 for row in ref['X'] for x in row) or any(x < 0 for x in ref['h']):
        raise ValueError('Reference nonnegative source roles required')
    if any(t == 0 or y != max(t, 0) for tr, yr in zip(ref['T'], ref['Y']) for t, y in zip(tr, yr)):
        raise ValueError('The inherited reference has strict response signs')
    q = tuple(tuple(a*int(t > 0) for a, t in zip(rr, tr)) for rr, tr in zip(r, ref['T']))
    tq = tuple(sum(row, Q(0)) for row in q)
    D0 = tuple(dot(row, p0) for row, p0 in zip(q, ref['P']))
    U = tuple(sum((W[c][j]*tq[c]+V[c][j]*f0[c]*D0[c] for c in range(channels)), Q(0))
              for j in range(hidden))
    k0 = dot(U, ref['h'])
    for c in range(channels):
        k0 += -dot(r[c], ref['Y'][c])+dot(q[c], ref['X'][c])+ref['g'][c]*D0[c]
    rows, shift_errors = [], []
    for c in range(channels):
        error = B.error_row(W[c], b0[c], extent=hidden)
        shift_errors.append(A.nonnegative_row(W[c], b0[c], extent=hidden))
        rows.append(tuple(C.prepare(error, r[c][s]+incoming[c][s], lower[c][s], upper[c][s],
                         proof_coefficient=None if proof_rows is None else proof_rows[c][s])
                          for s in range(sites)))
    return dict(law=LAW, r=r, incoming=incoming, reference=ref, q=q, U=U, k0=k0,
                gain_weights=V, shift_weights=W, shift_bias=b0, gain_slopes=f0,
                rows=tuple(rows), shift_errors=tuple(shift_errors),
                source_family_guarantee=False, future_guarantee=False)


def account(contract, state):
    """Conditional exact lower account; caller must bind one actual source."""
    if contract['law'] != LAW:
        raise ValueError('Admitted complete rebase contract required')
    a = {k: matrix(state[k]) for k in ('X', 'P', 'T', 'Y')}
    a.update({k: tuple(map(Q, state[k])) for k in ('h', 'g', 'b')})
    ref, q, U = contract['reference'], contract['q'], contract['U']
    channels, sites, hidden = len(q), len(q[0]), len(U)
    if any(len(a[k]) != channels or any(len(row) != sites for row in a[k]) for k in ('X', 'P', 'T', 'Y')):
        raise ValueError('Complete source site interface required')
    if len(a['h']) != hidden or len(a['g']) != channels or len(a['b']) != channels:
        raise ValueError('Complete shared controller interface required')
    if any(x < 0 for x in a['h']):
        raise ValueError('Nonnegative shared controller required')
    full = dot(U, [x-y for x, y in zip(ref['h'], a['h'])])
    incoming = lower = graph_gap = arithmetic_gap = shift_gap = Q(0)
    skip_rows, proposal_rows, hidden_row = [], [], [-u for u in U]
    constant = contract['k0']
    for c in range(channels):
        full += dot(contract['r'][c], [x-y for x, y in zip(a['Y'][c], ref['Y'][c])])
        full -= dot(q[c], [x-y for x, y in zip(a['X'][c], ref['X'][c])])
        full -= ref['g'][c]*dot(q[c], [x-y for x, y in zip(a['P'][c], ref['P'][c])])
        incoming += dot(contract['incoming'][c], a['Y'][c])
        tw = sum((row['w'] for row in contract['rows'][c]), Q(0))
        er = contract['shift_errors'][c]
        shift_allowance = dot(er['error_coefficients'], a['h'])+er['error_constant']
        shift_contact = a['b'][c]-dot(contract['shift_weights'][c], a['h'])-contract['shift_bias'][c]
        if abs(shift_contact) > shift_allowance:
            raise ValueError('Shared shift readout contact outside source allowance')
        shift_gap += tw*shift_contact+abs(tw)*shift_allowance
        sx, sp = [], []
        for s, row in enumerate(contract['rows'][c]):
            receipt = C.account(row, a['X'][c][s], a['g'][c]*a['P'][c][s],
                                a['b'][c], a['T'][c][s], a['Y'][c][s], a['h'])
            graph_gap += receipt['graph_slack']; arithmetic_gap += receipt['arithmetic_slack']
            sx.append(row['skip']-q[c][s])
            sp.append(row['w']*a['g'][c]-q[c][s]*ref['g'][c])
            for j in range(hidden): hidden_row[j] += row['hidden'][j]
            constant += row['constant']
        for j in range(hidden):
            hidden_row[j] += tw*contract['shift_weights'][c][j]-abs(tw)*er['error_coefficients'][j]
        constant += tw*contract['shift_bias'][c]-abs(tw)*er['error_constant']
        skip_rows.append(tuple(sx)); proposal_rows.append(tuple(sp))
    lower = constant+dot(hidden_row, a['h'])
    lower += sum((dot(sx, x)+dot(sp, p) for sx, x, sp, p in zip(skip_rows, a['X'], proposal_rows, a['P'])), Q(0))
    actual = full+incoming
    if not (actual - lower == graph_gap + arithmetic_gap + shift_gap):
        raise AssertionError('actual - lower == graph_gap + arithmetic_gap + shift_gap')
    if not (min(graph_gap, arithmetic_gap, shift_gap) >= 0):
        raise AssertionError('min(graph_gap, arithmetic_gap, shift_gap) >= 0')
    return dict(actual=actual, lower=lower, gap=actual-lower, block_remainder=full,
                graph_slack=graph_gap, arithmetic_slack=arithmetic_gap, shift_slack=shift_gap,
                skip_rows=tuple(skip_rows), proposal_rows=tuple(proposal_rows),
                hidden_row=tuple(hidden_row), constant=constant, identity_residual=Q(0),
                native_gain_evaluated=False, source_family_guarantee=False, future_guarantee=False)
