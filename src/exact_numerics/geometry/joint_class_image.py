"""Joint nonnegative class image, using the owned exact source-row checker.

Zero support gap concerns this boundary carrier, never original reachability.
Every coefficient is contracted before support; contacts remain source-bound.
"""
from fractions import Fraction as Q
from . import conditional_source_rows as C,exact_affine_feasibility as F

LAW='joint-source-class-image-support/v1'


def partition(groups, dimension, *, context):
    if (type(dimension) is not int or dimension<1 or not groups or
        any(not g or any(type(j) is not int for j in g) for g in groups) or
        sorted(j for g in groups for j in g)!=list(range(dimension))):
        raise ValueError('Complete disjoint source-coordinate partition required')
    if not isinstance(context,dict) or set(context)!= {'source','assignment','supplier','recipients'}:
        raise ValueError('Complete shared source/assignment/supplier/recipients required')
    if any(not context[k] for k in context):raise ValueError('Missing source interface premise')
    return C.seal(dict(law=LAW,groups=[list(g) for g in groups],dimension=dimension,context=context),'joint-class-image-')


def authenticate(record, context):
    if record!=partition(record['groups'],record['dimension'],context=record['context']):
        raise ValueError('Changed joint source partition')
    if context!=record['context']:raise ValueError('Source, assignment, supplier or recipients changed')


def support(record, coefficients, totals, *, context, native_prices=None, native_constant=0):
    authenticate(record,context)
    a=list(map(Q,coefficients));z=list(map(Q,totals));n=record['dimension']
    r=[Q(0)]*n if native_prices is None else list(map(Q,native_prices));beta=Q(native_constant)
    if len(a)!=n or len(r)!=n or len(z)!=len(record['groups']) or min(z)<0 or min(r)<0 or beta<0:
        raise ValueError('Complete nonnegative totals/prices and signed coefficients required')
    combined=[v-e for v,e in zip(a,r)];primal=[Q(0)]*n;proofs=[];bound=-beta
    for group,total in zip(record['groups'],z):
        costs=[combined[j] for j in group];m=min(costs);where=costs.index(m)
        primal[group[where]]=total;bound+=total*m
        if total==0:
            proofs.append(dict(total='0',minimum=str(m),attaining_index=group[where],
                rule='nonnegativity and zero complete class sum force all copied coordinates zero'))
            continue
        rows=[dict(coefficients=[str(sign)]*len(group),bias=str(-sign*total),strict=False,origin='same-class-total') for sign in (1,-1)]
        cell=C.prepare(rows,[(0,total)]*len(group),frame=record['id'])
        prices=[max(m,Q(0)),max(-m,Q(0))]+[Q(0)]*(len(cell['rows'])-2)
        cert=C.certify(cell,costs,0,prices)
        if not (Q(cert['proved_lower']) == m * total):
            raise AssertionError("Q(cert['proved_lower']) == m * total")
        proofs.append(dict(total=str(total),minimum=str(m),attaining_index=group[where],cell=cell,certificate=cert))
    attained=-beta+sum((v*h for v,h in zip(combined,primal)),Q(0))
    if not (attained == bound):
        raise AssertionError('attained == bound')
    return dict(law=LAW,partition=record['id'],lower=str(bound),primal=list(map(str,primal)),groups=proofs,
                boundary_carrier_attained=True,original_source_attainment=False,
                native_price_premise='external source-bound inequality; no new native allowance inferred')


def account(record, coefficients, values, *, context, native_prices=None, native_constant=0):
    authenticate(record,context);h=list(map(Q,values))
    if len(h)!=record['dimension'] or min(h)<0:raise ValueError('Same nonnegative source field required')
    z=[sum((h[j] for j in group),Q(0)) for group in record['groups']]
    cert=support(record,coefficients,z,context=context,native_prices=native_prices,native_constant=native_constant)
    a=list(map(Q,coefficients));r=[Q(0)]*len(a) if native_prices is None else list(map(Q,native_prices))
    value=-Q(native_constant)+sum(((v-e)*x for v,e,x in zip(a,r,h)),Q(0))
    slack=sum((h[j]*(a[j]-r[j]-min(a[k]-r[k] for k in group)) for group in record['groups'] for j in group),Q(0))
    if not (value == Q(cert['lower']) + slack and slack >= 0):
        raise AssertionError("value == Q(cert['lower']) + slack and slack >= 0")
    return dict(value=str(value),lower=cert['lower'],slack=str(slack),coefficient_residual='0')


def split(record, values, *, context):
    authenticate(record,context);h=list(map(Q,values))
    if len(h)!=record['dimension']:raise ValueError('Complete source field required')
    z=[];contrast=list(h)
    for group in record['groups']:
        total=sum((h[j] for j in group),Q(0));z.append(total)
        for j in group:contrast[j]-=total/len(group)
        if not (sum((contrast[j] for j in group), Q(0)) == 0):
            raise AssertionError('sum((contrast[j] for j in group), Q(0)) == 0')
    return z,contrast


def join(record, totals, contrast, *, context):
    authenticate(record,context);z=list(map(Q,totals));h=list(map(Q,contrast))
    if len(z)!=len(record['groups']) or len(h)!=record['dimension']:
        raise ValueError('Complete totals and contrasts required')
    for group,total in zip(record['groups'],z):
        if sum((h[j] for j in group),Q(0))!=0:raise ValueError('Contrast does not have zero class sum')
        for j in group:h[j]+=total/len(group)
    return h
