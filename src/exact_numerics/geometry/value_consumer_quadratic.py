"""Two-stage rectifier sector-square certificate, exact rational arithmetic.

V1-V10: source/native admission belongs to value_consumer_source. This owner
does not nominate outcomes, execute a model or assert a source-image bound.
"""
from fractions import Fraction as Q
from .producer_native_rows import need

LAW = 'two-stage-value-sector-square/v1'


def vector(xs):
    return [Q(x) for x in xs]


def dot(a, b):
    need(len(a) == len(b), 'Incomplete common vector')
    return sum((x*y for x, y in zip(a, b)), Q(0))


def dyadic_capacity(x):
    """Smallest power of two >= x, checked with integers, not float logs."""
    x=Q(x);need(x>0,'Positive source capacity required')
    n=x.numerator.bit_length()-x.denominator.bit_length()
    y=Q(2)**n
    return y if y>=x else 2*y


def capacity(matrix, readout):
    a = [vector(r) for r in matrix]; q = vector(readout)
    need(a and len(a) == len(q) and a[0], 'Complete two-stage matrix required')
    n = len(a[0]); need(all(len(r) == n for r in a), 'Ragged source matrix')
    need(all(q), 'Zero readout requires separate zero-column admission')
    lam = [abs(v) for v in q]
    mass = [sum(map(abs, row), Q(0)) for row in a]
    gamma = [Q(0)]*n; k1 = [Q(0)]*n
    for row, l, s, w in zip(a, lam, mass, q):
        for i, x in enumerate(row):
            gamma[i] += l*s*abs(x)/4
            k1[i] += w*x/2
    need(all(x > 0 for x in gamma), 'Unbound zero-capacity inner coordinate')
    minimum=gamma;gamma=list(map(dyadic_capacity,minimum))
    mu = [2*x for x in gamma]
    K = sum((w*w/(4*l) for w, l in zip(q, lam)), Q(0))
    K += sum((x*x/(4*g) for x, g in zip(k1, gamma)), Q(0))
    return dict(law=LAW, inner=n, outer=len(a), lam=list(map(str, lam)),
                row_mass=list(map(str, mass)), minimum_gamma=list(map(str,minimum)),gamma=list(map(str, gamma)),
                mu=list(map(str, mu)), k1=list(map(str, k1)), K=str(K),
                witness='weighted-Cauchy-each-complete-signed-row',
                source_image_proved=False)


def authenticate(matrix, readout, record):
    need(record == capacity(matrix, readout), 'Coefficient/capacity certificate changed')
    return True


def forms(matrix, readout, record, z, d, tail=0):
    """Factored F,J,K with no evaluation of either response stage.

    Absolute: z=actual inner tests, d=outer bias+actual contact, tail=b0+e3.
    Difference: z=delta tests, d=delta outer contact, tail=delta final contact.
    Authentication is required once when constructing the source Reader.
    """
    a = matrix; q = readout; z = vector(z); d = vector(d)
    need(len(z) == record['inner'] and len(d) == record['outer'], 'Incomplete field')
    l, gam, mu, k1 = (vector(record[k]) for k in ('lam', 'gamma', 'mu', 'k1'))
    k0 = [Q(0)]*len(z)
    for row, lj, dj in zip(a, l, d):
        for i, x in enumerate(row):
            k0[i] += Q(x)*lj*dj/2
    v = [m*x+k for m, x, k in zip(mu, z, k0)]
    F = sum((lj*dj*dj/4 for lj, dj in zip(l, d)), Q(0))
    F += sum((x*x/(4*(m-g)) for x, m, g in zip(v, mu, gam)), Q(0))
    J = Q(tail)+dot(q, d)/2
    J += sum((x*k/(2*(m-g)) for x, k, m, g in zip(v, k1, mu, gam)), Q(0))
    return dict(F=str(F), J=str(J), K=record['K'],
                radius_squared=str(4*F*Q(record['K'])),
                relation='(raw-J)^2 <= radius_squared',
                original_family_antecedent_proved=False)


def protection(family_J, family_F_upper, K, *, epsilon, radius):
    """Check the numerical part of V10; source proof binding remains required."""
    lo, hi = vector(family_J); F, K, eps, r = map(Q, (family_F_upper, K, epsilon, radius))
    need(lo <= hi and F >= 0 and K > 0 and eps >= 0 and r >= 0, 'Invalid support premise')
    ok = -eps+r <= lo and hi <= eps-r and 4*K*F <= r*r
    return dict(status='conditional-implication' if ok else 'insufficient-premise',
                antecedent_numeric_conditions_checked=True,
                source_proof_required='joint-source support for F_delta and J_delta',
                conclusion='abs(delta_raw) <= epsilon' if ok else None,
                epsilon=str(eps), radius=str(r), original_family_proved=False)


def gap_account(matrix, readout, record, z, d, h, g, *, tail=0, sigma=1,
                rho=1, incremental=False):
    """Independent-use diagnostic, not a source executor. All responses supplied."""
    need(sigma in (-1, 1), 'Both explicit signed directions only')
    rho=Q(rho);need(rho > 0, 'Positive square capacity required')
    a=[vector(row) for row in matrix];q=vector(readout)
    z,d,h,g=map(vector,(z,d,h,g))
    need(len(h)==record['inner'] and len(g)==record['outer'], 'Complete responses required')
    t=[dot(row,h)+dj for row,dj in zip(a,d)]
    if incremental:
        need(all(v*(x-v)>=0 for v,x in zip(h,z)), 'Inner incremental sector violated')
        need(all(v*(x-v)>=0 for v,x in zip(g,t)), 'Outer incremental sector violated')
    else:
        need(h==[max(x,0) for x in z] and g==[max(x,0) for x in t], 'Response graph violated')
    lam=vector(record['lam']);gamma=vector(record['gamma']);mu=vector(record['mu'])
    masses=vector(record['row_mass']); k1=vector(record['k1'])
    k0=[sum((lj*dj*row[i]/2 for lj,dj,row in zip(lam,d,a)),Q(0)) for i in range(len(h))]
    outer=sum((rho*lj*(gj-tj/2-sigma*qj/(2*rho*lj))**2
               for lj,gj,tj,qj in zip(lam,g,t,q)),Q(0))
    capacity_gap=sum((rho*lj/4*(sj*sum((abs(ai)*hi*hi for ai,hi in zip(row,h)),Q(0))-dot(row,h)**2)
                      for row,lj,sj in zip(a,lam,masses)),Q(0))
    capacity_gap+=rho*sum(((ga-mn)*hi*hi for ga,mn,hi in zip(gamma,vector(record['minimum_gamma']),h)),Q(0))
    inner=sum((rho*(m-ga)*(hi-(rho*m*zi+rho*ki+sigma*wi)/(2*rho*(m-ga)))**2
               for m,ga,hi,zi,ki,wi in zip(mu,gamma,h,z,k0,k1)),Q(0))
    inner_sector=rho*sum((m*hi*(zi-hi) for m,hi,zi in zip(mu,h,z)),Q(0))
    outer_sector=rho*sum((l*gj*(tj-gj) for l,gj,tj in zip(lam,g,t)),Q(0))
    f=forms(a,q,record,z,d,tail)
    E=rho*Q(f['F'])+sigma*Q(f['J'])+Q(f['K'])/rho
    raw=dot(q,g)+Q(tail)
    parts=[outer,capacity_gap,inner,inner_sector,outer_sector]
    need(all(x>=0 for x in parts) and E-sigma*raw==sum(parts,Q(0)), 'Complete square identity failed')
    need((raw-Q(f['J']))**2<=Q(f['radius_squared']), 'Joint cone violated')
    return dict(forms=f, gap=str(E-sigma*raw), residual='0',
                slacks=dict(zip(('outer_square','row_capacity','inner_square','inner_sector','outer_sector'),map(str,parts))))
