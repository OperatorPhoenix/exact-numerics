"""A common binary32 offset selects a nested spatial activation configuration.

The source schedule is product -> rounded offset add -> rounded residual add
-> positive response. Products are supplied as actual rounded words. This
component reuses exact RNE cells; it neither admits arbitrary internal states
as originals nor replaces numerical output stores with rational arithmetic.
"""
from fractions import Fraction
from . import exact_rounding_preimage as R

LAW = 'native-shared-offset-filtration/v1'
FORMAT = 'binary32'


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def value(bits):
    return R.decoded(FORMAT, bits)['value']


def activation_cut(previous_bits, product_bits):
    """Exact offset cut, conditional on the two following stores being finite."""
    value(previous_bits)
    product = value(product_bits)
    opposite = previous_bits ^ (1 << 31)
    cell = R.cell(FORMAT, opposite)
    return dict(law=LAW, previous_bits=previous_bits, product_bits=product_bits,
                upper_cell=cell['id'], threshold=str(Fraction(cell['upper']) - product),
                strict=cell['upper_closed'], observation='numerical-positive-response',
                premise='actual rounded product; finite ordered offset and residual stores',
                signed_zero_bits_preserved=False, original_membership_proved=False)


def verify_cut(cut):
    _need(type(cut) is dict and cut.get('law') == LAW, 'Complete native offset cut required')
    _need(cut == activation_cut(cut['previous_bits'], cut['product_bits']),
          'Changed source operand, rounding boundary, parity or scope')
    return True


def _passes(cut, offset):
    threshold = Fraction(cut['threshold'])
    return offset > threshold if cut['strict'] else offset >= threshold


def active(cut, offset_bits):
    verify_cut(cut)
    return _passes(cut, value(offset_bits))


def configuration(previous_bits, product_bits, offset_bits):
    """Retain every site and its exact cut; one shared offset selects a prefix."""
    _need(len(previous_bits) == len(product_bits) and len(previous_bits) > 0,
          'One complete nonempty matching spatial family required')
    offset = value(offset_bits)
    cuts = [activation_cut(x, p) for x, p in zip(previous_bits, product_bits)]
    order = sorted(range(len(cuts)), key=lambda s: (Fraction(cuts[s]['threshold']), cuts[s]['strict'], s))
    mask = [_passes(cut, offset) for cut in cuts]
    count = sum(mask)
    _need([mask[s] for s in order] == [True] * count + [False] * (len(mask) - count),
          'Shared source offset failed its ordered-prefix identity')
    return dict(law=LAW, offset_bits=offset_bits, sites=len(cuts), cuts=cuts,
                order=order, active=mask, prefix_length=count,
                ambient_configuration_bound=len(cuts) + 1,
                scope='fixed previous values and rounded products; finite source stores',
                source_realizable_prefixes='separate shared-controller/original obligation',
                numerical_state_replacement=False, future_guarantee=False)


def read_literal_site(previous_bits, product_bits, offset_bits,
                      adjustment_bits, joined_bits, output_bits):
    """Verify both actual add contacts before comparing the complete gate value.

    Numerical RNE cells merge zero signs. Original words are retained verbatim;
    this function never asserts a new bitwise guarantee at a zero store.
    """
    x, p, b, a, j, y = map(value, (previous_bits, product_bits, offset_bits,
                                  adjustment_bits, joined_bits, output_bits))
    _need(R.contains(R.cell(FORMAT, adjustment_bits), p + b),
          'Offset store does not round the same product and offset')
    _need(R.contains(R.cell(FORMAT, joined_bits), x + a),
          'Residual store does not round the same previous value and adjustment')
    _need(y == max(j, Fraction(0)), 'Positive response differs from the complete source value')
    cut = activation_cut(previous_bits, product_bits)
    selected = _passes(cut, b)
    _need(selected == (j > 0) == (y > 0), 'Native source gate differs from the derived cut')
    return dict(cut=cut, active=selected, adjustment_bits=adjustment_bits,
                joined_bits=joined_bits, output_bits=output_bits,
                contacts=dict(offset=str(a - p - b), residual=str(j - x - a)),
                numerical_store_correspondence=True,
                signed_zero_bit_correspondence='inherited source; not proved by numerical cells')


def compare_cuts(left, right, left_offset_bits, right_offset_bits):
    """Exact movement of a source boundary, not independent causal effects."""
    verify_cut(left)
    verify_cut(right)
    p0, p1 = value(left['product_bits']), value(right['product_bits'])
    b0, b1 = value(left_offset_bits), value(right_offset_bits)
    t0, t1 = Fraction(left['threshold']), Fraction(right['threshold'])
    u0, u1 = t0 + p0, t1 + p1
    margin_change = (b1 - t1) - (b0 - t0)
    _need(margin_change == (b1 - b0) + (p1 - p0) - (u1 - u0), 'Boundary displacement identity failed')
    return dict(shared_offset_change=str(b1 - b0), rounded_delivery_change=str(p1 - p0),
                residual_cell_boundary_change=str(u1 - u0), margin_change=str(margin_change),
                left_strict=left['strict'], right_strict=right['strict'],
                left_active=_passes(left, b0), right_active=_passes(right, b1),
                same_site_and_original_source_binding='caller obligation',
                independent_causal_effects=False)


def shared_gain_cell(proposal_bits, product_bits):
    """Exact shared-gain preimage, reusing the owned affine/native proof reader.

    The scalar native carrier here is the gain interface, not a model original.
    A feasible gain does not establish a shared learned-controller preimage.
    """
    _need(len(proposal_bits) == len(product_bits) and len(proposal_bits) > 0,
          'Every signed proposal and corresponding rounded product is required')
    stores = [R.affine_preimage(FORMAT, p, [value(proposal)], origin='site/'+str(i))
              for i, (proposal, p) in enumerate(zip(proposal_bits, product_bits))]
    domain = [dict(coefficients=['1'], bias='0', strict=False, origin='nonnegative gain'),
              dict(coefficients=['-1'], bias='1', strict=False, origin='gain at most one')]
    proof = R.native_one_dimensional(stores, domain, FORMAT)
    return dict(law=LAW+'/shared-gain-cell', proposal_bits=list(proposal_bits),
                product_bits=list(product_bits), proof=proof,
                carrier='one shared native gain interface in [0,1]',
                zero_signs='numerical cell quotient; literal source bits retained separately',
                learned_controller_or_original_membership=False)


def offset_interval(config, prefix_length=None):
    """Exact native interval for one complete prefix, including impossible ones."""
    cuts = config['cuts']
    _need(config == configuration([c['previous_bits'] for c in cuts],
                                 [c['product_bits'] for c in cuts], config['offset_bits']),
          'Complete unchanged common-offset configuration required')
    k = config['prefix_length'] if prefix_length is None else prefix_length
    n = len(cuts)
    _need(type(k) is int and 0 <= k <= n, 'Prefix length outside the complete spatial family')
    maximum = Fraction(R.finite_domain(FORMAT)['largest_finite'])
    lower, upper, lower_closed, upper_closed = -maximum, maximum, True, True
    if k:
        cut = cuts[config['order'][k-1]]
        boundary = Fraction(cut['threshold'])
        if boundary >= lower:
            lower, lower_closed = boundary, not cut['strict']
    if k < n:
        cut = cuts[config['order'][k]]
        boundary = Fraction(cut['threshold'])
        if boundary <= upper:
            upper, upper_closed = boundary, cut['strict']
    search = R.least_native(FORMAT, lower, strict=not lower_closed)
    witness = search['candidate']
    feasible = witness is not None and (Fraction(witness['value']) < upper or
                                        Fraction(witness['value']) == upper and upper_closed)
    if feasible:
        mask = [_passes(c, Fraction(witness['value'])) for c in cuts]
        _need([mask[s] for s in config['order']] == [True]*k+[False]*(n-k),
              'Native offset witness does not select the requested complete prefix')
    return dict(law=LAW+'/prefix-interval', prefix_length=k,
                lower=str(lower), upper=str(upper), lower_closed=lower_closed, upper_closed=upper_closed,
                status='FEASIBLE' if feasible else 'EMPTY',
                native_offset_witness=witness if feasible else None, search=search,
                source_controller_preimage=False,
                finite_source_add_stores='separate source-domain premise for ambient offset witnesses')


def joint_configuration(previous_bits, proposal_bits, product_bits, gain_bits, offset_bits):
    """Gain prepares an ordered collective configuration; offset selects it."""
    gain = value(gain_bits)
    _need(0 <= gain <= 1, 'Source gain outside its admitted native range')
    cell = shared_gain_cell(proposal_bits, product_bits)
    _need(cell['proof']['status'] == 'FEASIBLE', 'No shared native gain realizes these products')
    stores = cell['proof']['real_preimage']['stores']
    _need(all(R.contains(s['cell'], gain * value(p)) for s, p in zip(stores, proposal_bits)),
          'Products do not share the supplied actual gain')
    config = configuration(previous_bits, product_bits, offset_bits)
    interval = offset_interval(config)
    _need(interval['status'] == 'FEASIBLE', 'Actual common offset escaped its complete prefix')
    return dict(law=LAW+'/joint-configuration', gain_bits=gain_bits, gain_cell=cell,
                configuration=config, offset_interval=interval,
                original_admission='actual shared source selector and producer required',
                observation='complete activity; native magnitudes and future field retained separately')


def update(proposal, previous, gain, offset, *, observe=False):
    """Execute the collective-prefix revision with all native value stores.

    Same interface as the authenticated source revision, with a new collective
    selection law. Source admission/provenance belongs to the enclosing owner.
    Numerical zero cells classify activity; positive-zero initialization and
    unchanged native stores separately preserve the source output words.
    """
    import numpy as np
    f = np.float32
    _need(isinstance(previous, np.ndarray) and previous.dtype == f and
          previous.ndim >= 2 and previous.size > 0, 'Complete binary32 spatial field required')
    _need(isinstance(proposal, np.ndarray) and proposal.dtype == f and
          proposal.shape == previous.shape, 'Complete matching binary32 proposal field required')
    n = previous.shape[0]
    _need(all(isinstance(a, np.ndarray) and a.dtype == f and a.shape == (n,) for a in (gain, offset)),
          'One complete native gain/offset pair per spatial channel required')
    _need(all(np.isfinite(a).all() for a in (previous, proposal, gain, offset)) and
          ((gain >= 0) & (gain <= 1)).all(), 'Finite field and source gains in [0,1] required')
    broadcast_shape = (n,)+(1,)*(previous.ndim-1)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        product = np.multiply(gain.reshape(broadcast_shape), proposal, dtype=f)
    _need(np.isfinite(product).all(), 'Source product outside the finite-store contract')
    active = np.zeros(previous.shape, dtype=bool)
    configs = []
    for c in range(n):
        record = configuration(list(map(int, previous[c].view(np.uint32).flat)),
                               list(map(int, product[c].view(np.uint32).flat)),
                               int(offset[c].view(np.uint32)))
        active[c] = np.asarray(record['active'], dtype=bool).reshape(previous.shape[1:])
        if observe:
            configs.append(record)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        adjustment = np.add(product, offset.reshape(broadcast_shape), dtype=f)
        joined = np.add(previous, adjustment, dtype=f)
    _need(np.isfinite(adjustment).all() and np.isfinite(joined).all(),
          'Revision outside the declared finite native stores')
    _need(np.array_equal(active, joined > 0), 'Collective prefix differs from native response')
    output = np.zeros(previous.shape, dtype=f)
    output[active] = joined[active]
    return dict(value=output, active=active,
                product=product if observe else None, adjustment=adjustment if observe else None,
                joined=joined if observe else None,
                contract=dict(law=LAW+'/collective-revision', configurations=configs,
                              native_stores='same product, offset add and residual add',
                              output_zero='positive binary32 zero; copy unchanged joined word only at selected sites',
                              source_original_membership='enclosing authenticated producer/selector obligation'),
                counts=dict(sites=proposal.size, active=int(active.sum()),
                            final_update_evaluations=proposal.size, omitted_final_updates=0,
                            boundary_queries=0))
