"""B9-B12 joint-force guard; never reads an output to choose a branch."""
from fractions import Fraction as Q
from . import collective_native_revision as B

LAW='complete-native-revision-joint-force-guard/v1'


def interval(error,skip,product,shift,hidden):
    skip,product,shift=map(Q,(skip,product,shift));hidden=tuple(Q(v) for v in hidden)
    if error['law']!=B.LAW or skip<0 or len(hidden)!=len(error['hidden']) or any(v<0 for v in hidden):
        raise ValueError('Same nonnegative residual/controller and joint source moment required')
    a=error['absolute_joined']
    if not 0<=a<1 or error['skip']<0 or error['constant']<0 or any(v<0 for v in error['hidden']):
        raise ValueError('Admitted nonnegative source arithmetic coefficients required')
    force=skip+product+shift
    budget=error['skip']*skip+error['constant']+sum((v*x for v,x in zip(error['hidden'],hidden)),Q(0))
    lower=max(Q(0),(force-budget)/(1+a));upper=max(Q(0),(force+budget)/(1-a))
    guard='zero' if force+budget<=0 else ('positive' if force-budget>0 else 'unresolved')
    if not (0 <= lower <= upper):
        raise AssertionError('0 <= lower <= upper')
    return dict(law=LAW,force=force,budget=budget,lower=lower,upper=upper,guard=guard)


def verify(record,error,skip,product,shift,hidden,joined,updated):
    if record!=interval(error,skip,product,shift,hidden):raise ValueError('Guard or source operands differ')
    joined,updated=map(Q,(joined,updated))
    allowance=B.evaluate(error,skip,joined,updated,hidden)
    if abs(joined-record['force'])>allowance:raise ValueError('Native revision relation is not established')
    if not record['lower']<=updated<=record['upper']:raise ValueError('Collective interval failed')
    if record['guard']=='zero' and updated!=0:raise ValueError('Zero guard failed')
    if record['guard']=='positive' and updated<=0:raise ValueError('Positive guard failed')
    return True
