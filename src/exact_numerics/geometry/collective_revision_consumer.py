"""B6-B8 exact whole-revision consumer elimination; no source execution."""
from fractions import Fraction as Q
from . import collective_native_revision as B

LAW='complete-native-revision-consumer-elimination/v1'


def prepare(error,q,lower,upper,*,proof_coefficient=None):
    q,lower,upper=map(Q,(q,lower,upper));a=error['absolute_joined'];b=error['skip']
    if error['law']!=B.LAW or lower>upper or not 0<=a<1:
        raise ValueError('Admitted collective arithmetic and source joined bounds required')
    if proof_coefficient is not None:w=Q(proof_coefficient)
    elif upper<=0:w=Q(0)
    elif q>=0:w=q/(1+a)
    else:
        slope=Q(1) if lower>=0 else upper/(upper-lower)
        w=slope*q/(1+a*(1-2*slope))
    q0=q-2*a*abs(w);a0=w-a*abs(w)
    knots=sorted(set([lower,upper]+([Q(0)] if lower<=0<=upper else [])))
    beta=min(q0*max(t,0)-a0*t for t in knots)
    if not (q0 + 2 * a * abs(w) == q and a0 == w - a * abs(w)):
        raise AssertionError('q0 + 2 * a * abs(w) == q and a0 == w - a * abs(w)')
    return dict(law=LAW,error=error,q=q,lower=lower,upper=upper,w=w,
                relu_output=q0,relu_input=a0,relu_constant=beta,
                skip=w-b*abs(w),product=w,shift=w,
                hidden=tuple(-abs(w)*v for v in error['hidden']),
                constant=beta-abs(w)*error['constant'])


def account(contract,skip,product,shift,joined,updated,hidden):
    skip,product,shift,joined,updated=map(Q,(skip,product,shift,joined,updated));hidden=tuple(Q(v) for v in hidden)
    if contract['law']!=LAW or not contract['lower']<=joined<=contract['upper']:
        raise ValueError('Source joined state is outside the component guard')
    error=B.evaluate(contract['error'],skip,joined,updated,hidden)
    discrepancy=joined-skip-product-shift
    if abs(discrepancy)>error:raise ValueError('Complete source arithmetic relation is not admitted')
    graph_slack=contract['relu_output']*updated-contract['relu_input']*joined-contract['relu_constant']
    arithmetic_slack=contract['w']*discrepancy+abs(contract['w'])*error
    rhs=contract['skip']*skip+contract['product']*product+contract['shift']*shift+contract['constant']
    rhs+=sum((v*x for v,x in zip(contract['hidden'],hidden)),Q(0))
    gap=contract['q']*updated-rhs
    if not (gap == graph_slack + arithmetic_slack and graph_slack >= 0 and (arithmetic_slack >= 0)):
        raise AssertionError('gap == graph_slack + arithmetic_slack and graph_slack >= 0 and (arithmetic_slack >= 0)')
    return dict(lower=rhs,actual=contract['q']*updated,gap=gap,graph_slack=graph_slack,
                arithmetic_slack=arithmetic_slack,identity_residual=Q(0))
