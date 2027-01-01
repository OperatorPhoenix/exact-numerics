"""Joint common-original pullback of native producer supports.

Original source/field admission is a separate, explicit premise. This module
contracts each signed row BEFORE supporting the common residual enclosure.
"""
from fractions import Fraction as Q
from . import producer_native_rows as R

LAW='common-original-controller-preimage/v1'


def pullback(record, keys, constant, coefficients, residual_bounds):
    """Derive L(theta)<=actual output<=U(theta) from m=c+B theta+r."""
    c=list(map(Q,constant));b=[list(map(Q,a)) for a in coefficients]
    limits=[R.bounds(x) for x in residual_bounds]
    R.need(len(c)==len(keys)==len(limits) and b and all(len(a)==len(keys) for a in b),
           'Complete shared mean-field extent required')
    R.need(len(keys)==len(set(keys)),'Mean coordinates must be unique')
    ideal=record['ideal'];error=record['allowance']
    R.need(set(ideal['coefficients'])|set(error['coefficients'])<=set(keys),'Unbound mean operand')
    sides={}
    for name,sign in (('lower',-1),('upper',1)):
        v=[Q(ideal['coefficients'].get(k,'0'))+sign*Q(error['coefficients'].get(k,'0')) for k in keys]
        native_constant=Q(ideal['bias'])+sign*Q(error['bias'])
        residual=sum((a*limits[i][0 if (a>=0)==(sign==-1) else 1] for i,a in enumerate(v)),Q(0))
        offset=native_constant+sum((a*x for a,x in zip(v,c)),Q(0))+residual
        original=[sum((a*x for a,x in zip(v,row)),Q(0)) for row in b]
        sides[name]=dict(mean_coefficients=list(map(str,v)),native_constant=str(native_constant),
                         residual_support=str(residual),constant=str(offset),coefficients=list(map(str,original)),
                         original_vertices=[str(offset+a) for a in original])
    return dict(law=LAW,output=record['output'],**sides,
                residual_scope='signed box support of one inherited shared residual; not an attained extremum',
                coefficient_account='exact rational contraction of source ideal and SAME-operand error rows')


def partition(lower,upper):
    lower=list(map(Q,lower));upper=list(map(Q,upper))
    R.need(lower and len(lower)==len(upper) and all(l<=u for l,u in zip(lower,upper)),
           'Complete consistent original bounds required')
    sets=dict(negative=[],positive=[],zero=[],unresolved=[])
    for j,(lo,hi) in enumerate(zip(lower,upper)):
        role='negative' if hi<0 else 'positive' if lo>0 else 'zero' if lo==hi==0 else 'unresolved'
        sets[role].append(j)
    return dict(**sets,strict_cover=not sets['zero'] and not sets['unresolved'],
                boundary_excluded=all(lo>0 or hi<0 for lo,hi in zip(lower,upper)),
                negative_margin=str(min((-upper[j] for j in sets['negative']),default=Q(0))),
                positive_margin=str(min((lower[j] for j in sets['positive']),default=Q(0))))


def original_bounds(pullback,theta,weight=1,*,relaxed=False):
    theta=list(map(Q,theta));weight=Q(weight)
    n=len(pullback['lower']['coefficients'])
    R.need(len(theta)==n and 0<=weight<=1 and sum(theta)==weight and all(v>=0 for v in theta),
           'Same nonnegative original assignment and conditional weight required')
    if not relaxed:
        R.need(all(v in (0,weight) for v in theta),'Actual copied original must be one-hot, not a free simplex')
    return tuple(weight*Q(pullback[side]['constant'])+
                 sum((Q(a)*x for a,x in zip(pullback[side]['coefficients'],theta)),Q(0))
                 for side in ('lower','upper'))


def branch_copy(pullback,theta,test,weight=1,*,relaxed=False):
    """Check a supplied branch-labelled copy. Zero mass has no attained branch."""
    lo,hi=original_bounds(pullback,theta,weight,relaxed=relaxed);test=Q(test);weight=Q(weight)
    R.need(lo<=test<=hi,'Test violates the source-original pullback')
    p=partition(pullback['lower']['original_vertices'],pullback['upper']['original_vertices'])
    R.need(p['strict_cover'],'Strict branch coverage not established')
    neg=sum((Q(theta[j]) for j in p['negative']),Q(0));pos=sum((Q(theta[j]) for j in p['positive']),Q(0))
    if weight==0:
        R.need(test==0,'Zero conditional copy must vanish')
        role='zero-weight-copy'
    elif neg==weight:
        R.need(test<=-Q(p['negative_margin'])*weight,'Missing negative source margin')
        role='negative'
    elif pos==weight:
        R.need(test>=Q(p['positive_margin'])*weight,'Missing positive source margin')
        role='positive'
    else:
        R.need(relaxed,'Mixed original assignment is not actual source')
        role='mixed-relaxation-no-branch-attainment'
    return dict(role=role,weight=str(weight),negative_mass=str(neg),positive_mass=str(pos),
                original_attainment_claim=False,source_copy_kind='convex relaxation' if relaxed else 'actual scaled original')


def joint_rows(keys,c,b,residual_bounds,records,pullbacks,*,mean_prefix='mean-residual',contact_prefix='test-contact'):
    """Exact coupling rows; source original membership/other rows remain required."""
    n=len(b);rows=[]
    original=[f'original:{j}' for j in range(n)]
    for i,k in enumerate(keys):
        terms=[(k,1),(f'{mean_prefix}:{i}',-1)]+[(o,-Q(b[j][i])) for j,o in enumerate(original)]
        for sign in (1,-1):rows.append(R.row([(v,sign*a) for v,a in terms],-sign*Q(c[i]),f'joint-mean/{i}/{sign}'))
        lo,hi=map(Q,residual_bounds[i])
        rows.extend([R.row([(f'{mean_prefix}:{i}',1)],-lo,f'mean-residual/{i}/lower'),
                     R.row([(f'{mean_prefix}:{i}',-1)],hi,f'mean-residual/{i}/upper')])
    for i,(record,pull) in enumerate(zip(records,pullbacks)):
        ideal=record['ideal'];terms=[(record['output'],1),(f'{contact_prefix}:{i}',-1)]
        terms.extend((k,-Q(a)) for k,a in ideal['coefficients'].items())
        for sign in (1,-1):rows.append(R.row([(v,sign*a) for v,a in terms],-sign*Q(ideal['bias']),f'joint-test/{i}/{sign}'))
        rows.extend(record['rows'])
        for side,sign in (('lower',1),('upper',-1)):
            p=pull[side]
            rows.append(R.row([(record['output'],sign)]+[(o,-sign*Q(a)) for o,a in zip(original,p['coefficients'])],
                              -sign*Q(p['constant']),f'original-pullback/{i}/{side}'))
    return rows
