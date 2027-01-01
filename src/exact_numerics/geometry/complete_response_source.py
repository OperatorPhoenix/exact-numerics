"""Order-free complete-response support using one common proof coordinate.

Consumes the existing slope transport. No source execution, membership claim,
native primitive, negative-priority assumption or optimizer is introduced.
"""
from fractions import Fraction as Q
from . import complete_response_slope as S

LAW = 'complete-response-common-coordinate-source-support/v1'


def support(record, arguments, coordinate, contact=0):
    """T-A/T-D/T-E, preserving every signed response and contact."""
    S.need(record['law'] == S.LAW, 'Complete slope transport required')
    x = list(map(Q, arguments)); coordinate, contact = Q(coordinate), Q(contact)
    S.need(len(x) == len(record['coefficients']), 'Missing complete arguments')
    pi, ni = record['positive_indices'], record['negative_indices']
    t, u = [x[i] for i in pi], [x[i] for i in ni]
    ref = [a+coordinate*d for a, d in zip(record['left'], record['delta'])]
    dt, du = [x[i]-ref[i] for i in pi], [x[i]-ref[i] for i in ni]
    de = contact-record['contact_left']-coordinate*record['contact_delta']
    dot = lambda a, b: sum((v*w for v, w in zip(a, b)), Q(0))
    strips = []
    for strip in record['strips']:
        anchor = strip['anchor']; eta = coordinate-anchor
        ar, vr = strip['a'], strip['v']; lo, hi = strip['lower'], strip['upper']
        shifted = [v-eta*f for v, f in zip(u, record['f'])]
        remainder = dot(vr, t)-eta
        cost = dot(record['n'], list(map(S.positive, shifted)))
        bound = record['bias']+contact+dot(ar, t)+min(lo*remainder, hi*remainder)-cost
        at = [a+anchor*d for a, d in zip(record['left'], record['delta'])]
        margin = record['bias']+record['contact_left']+anchor*record['contact_delta']
        margin += dot(record['coefficients'], list(map(S.positive, at)))
        negative_change = dot(record['n'], [S.positive(at[i]+d)-S.positive(at[i])
                                           for i, d in zip(ni, du)])
        slope = record['contact_delta']+dot(ar, [record['delta'][i] for i in pi])
        j = dot(vr, dt)+eta*(dot(vr, [record['delta'][i] for i in pi])-1)
        expanded = margin+de+dot(ar, dt)-negative_change+eta*slope+min(lo*j, hi*j)
        S.need(expanded == bound and j == remainder, 'Complete transverse identity mismatch')
        strips.append(dict(anchor=anchor, price=eta, lower=bound,
                           reference_margin=margin, transverse_contact=de,
                           transverse_positive=dot(ar, dt), transverse_negative=negative_change,
                           resource_remainder=j, source_direction_term=eta*slope,
                           resource_endpoint_term=min(lo*j, hi*j)))
    return dict(law=LAW, lower=min(s['lower'] for s in strips), strips=strips,
                coordinate=coordinate, negative_priority_required=False,
                exact_resource_optimum_claim=False, original_membership_claim=False,
                source_state_quotient=False, future_guarantee=False)


def price_slack(record, strip, arguments, coordinate, beta):
    """T-C exact nonnegative slack for an admitted proof selection, not a source."""
    x, beta = list(map(Q, arguments)), list(map(Q, beta)); coordinate = Q(coordinate)
    S.need(len(x) == len(record['coefficients']) and len(beta) == len(record['n']),
           'Complete arguments and selection required')
    S.need(all(0 <= b <= n for b, n in zip(beta, record['n'])), 'Selection outside capacity')
    q = sum((f*b for f, b in zip(record['f'], beta)), Q(0))
    S.need(strip['lower'] <= q <= strip['upper'], 'Selection outside strip')
    eta = coordinate-strip['anchor']
    j = sum((v*x[i] for v, i in zip(strip['v'], record['positive_indices'])), Q(0))-eta
    w = [x[i]-eta*f for i, f in zip(record['negative_indices'], record['f'])]
    parts = [q*j-min(strip['lower']*j, strip['upper']*j)]
    parts += [n*S.positive(v)-b*v for n, b, v in zip(record['n'], beta, w)]
    S.need(all(v >= 0 for v in parts), 'Negative resource-price slack')
    return dict(total=sum(parts, Q(0)), parts=parts, proof_selection_only=True)


def inequalities(record, keys, prefix, coordinate_key, contact_key=None):
    """T-J: a convex sufficient comparison region with existential proof ports."""
    from . import producer_native_rows as R
    S.need(record['law'] == S.LAW, 'Complete slope transport required')
    S.need(len(keys) == len(record['coefficients']) and len(set(keys)) == len(keys),
           'Complete unique source argument keys required')
    S.need(coordinate_key not in keys and (contact_key is None or
           contact_key not in keys and contact_key != coordinate_key),
           'Proof/contact ports cannot alias argument values')
    guards = [R.row([(coordinate_key,1)],0,prefix+'/coordinate/lower'),
              R.row([(coordinate_key,-1)],1,prefix+'/coordinate/upper')]
    comparisons=[];ports=[]
    for ir,strip in enumerate(record['strips']):
        names=[]
        for j,(index,f) in enumerate(zip(record['negative_indices'],record['f'])):
            name=f'{prefix}/hinge/{ir}/{j}';names.append(name)
            S.need(name not in keys and name != coordinate_key and name != contact_key,
                   'Proof hinge aliases a source or proof coordinate')
            guards += [R.row([(name,1)],0,name+'/nonnegative'),
                       R.row([(name,1),(keys[index],-1),(coordinate_key,f)],
                             -f*strip['anchor'],name+'/complete-response')]
        ports.append(names)
        for endpoint,q in [('lower',strip['lower']),('upper',strip['upper'])]:
            terms=[(keys[i],a+q*v) for i,a,v in zip(record['positive_indices'],strip['a'],strip['v'])]
            terms += [(coordinate_key,-q)]+[(name,-n) for name,n in zip(names,record['n'])]
            if contact_key is not None:terms.append((contact_key,1))
            comparisons.append(R.row(terms,record['bias']+q*strip['anchor'],f'{prefix}/strip/{ir}/{endpoint}'))
    return dict(law=LAW+'/existential-source-region',guards=guards,comparisons=comparisons,
                hinge_ports=ports,coordinate_port=coordinate_key,source_ports=list(keys),
                contact_port=contact_key,quantifiers='source fixed; proof ports existential',
                original_source_implication=False,future_guarantee=False)
