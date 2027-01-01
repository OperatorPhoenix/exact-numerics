"""CD1-CD5: the owned value cone as a universal signed-consumer family.

Preparing or checking one direction proves neither universal coverage of the
ellipsoid nor source-family protection. No source or native execution occurs.
"""
from fractions import Fraction as Q
from . import value_consumer_quadratic as V
from .producer_native_rows import need

LAW = 'value-cone-complete-signed-consumers/v1'


def prepare(matrix, readout, capacity, eta_d, eta_u, *, sigma, epsilon):
    """One exact member of CD-B; the incoming capacity must be authenticated."""
    need(sigma in (-1, 1), 'Explicit signed observation required')
    l, gamma, mu, k1 = (V.vector(capacity[k]) for k in ('lam', 'gamma', 'mu', 'k1'))
    ed, eu, q = map(V.vector, (eta_d, eta_u, readout))
    outer, inner = capacity['outer'], capacity['inner']
    need(len(matrix)==outer and all(len(row)==inner for row in matrix) and
         len(ed)==len(l)==len(q)==outer and len(eu)==len(gamma)==len(mu)==len(k1)==inner,
         'Complete two-stage dual interface required')
    delta=[m-g for m,g in zip(mu,gamma)]
    need(all(x>0 for x in l+delta) and Q(capacity['K'])>0, 'Positive complete capacity required')
    budget=sum((x*x/d for x,d in zip(ed,l)),Q(0))
    budget+=sum((x*x*d for x,d in zip(eu,delta)),Q(0))
    need(budget<=Q(capacity['K']), 'Direction outside the complete source-capacity ellipsoid')
    kappa=[sigma*k/(2*d)+e for k,d,e in zip(k1,delta,eu)]
    pz=[-m*k for m,k in zip(mu,kappa)]
    pd=[-sigma*qj/2-e-lj*sum((Q(a)*k for a,k in zip(row,kappa)),Q(0))/2
        for row,qj,e,lj in zip(matrix,q,ed,l)]
    return dict(law=LAW,sigma=sigma,epsilon=Q(epsilon),eta_d=ed,eta_u=eu,
                kappa=kappa,price_z=pz,price_d=pd,price_tail=Q(-sigma),
                budget=budget,capacity=Q(capacity['K']),capacity_law=capacity['law'],
                uniform_direction_coverage=False,source_family_proved=False)


def account(matrix, readout, capacity, contract, z, d, *, tail=0):
    """Exact same-source price identity; supplied operands are not evaluated."""
    need(contract['law']==LAW, 'Complete dual consumer contract required')
    # Rebind every coefficient; cached or mutated prices are not accepted.
    expected=prepare(matrix,readout,capacity,contract['eta_d'],contract['eta_u'],
                     sigma=contract['sigma'],epsilon=contract['epsilon'])
    need(contract==expected, 'Changed dual consumer or source coefficient binding')
    z,d=map(V.vector,(z,d));l,gamma,mu=(V.vector(capacity[k]) for k in ('lam','gamma','mu'))
    delta=[m-g for m,g in zip(mu,gamma)]
    need(len(z)==len(mu) and len(d)==len(l), 'Complete source operands required')
    u=[m*x+sum((Q(row[i])*lj*dj/2 for row,lj,dj in zip(matrix,l,d)),Q(0))
       for i,(m,x) in enumerate(zip(mu,z))]
    forms=V.forms(matrix,readout,capacity,z,d,tail)
    support=V.dot(contract['eta_d'],d)+V.dot(contract['eta_u'],u)
    dual=contract['epsilon']-contract['sigma']*Q(forms['J'])-support
    carried=contract['epsilon']+V.dot(contract['price_z'],z)+V.dot(contract['price_d'],d)+contract['price_tail']*Q(tail)
    norm=sum((lj*x*x for lj,x in zip(l,d)),Q(0))+sum((x*x/de for x,de in zip(u,delta)),Q(0))
    need(norm==4*Q(forms['F']) and dual==carried, 'Complete value factor/price identity failed')
    # Weighted Cauchy; its exact gap is not assumed zero or attained here.
    cauchy=contract['budget']*norm-support*support
    need(cauchy>=0, 'Common-source weighted Cauchy failed')
    return dict(law=LAW,condition=dual,carried_condition=carried,identity_residual=Q(0),
                weighted_cauchy_slack=cauchy,unused_budget_slack=(contract['capacity']-contract['budget'])*norm,
                forms=forms,one_direction_only=True,universal_value_protection=False,source_family_proved=False)
