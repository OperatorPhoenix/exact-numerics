"""Rational comparison curve of the already authenticated native exp kernel.

No primitive execution, ideal exp accuracy, native derivative or whole-source
claim. The original ordered kernel remains the numerical implementation.
"""
from fractions import Fraction as Q
import hashlib
from pathlib import Path
import struct
from . import exact_rounding_preimage as R, exact_affine_feasibility as A
from ..construct import rational_enclosure as E
try:
    from ..construct import function_identity as P
except ImportError:
    P = None  # type: ignore[assignment]
try:
    from ..construct import shared_kernel_direction as B
except ImportError:
    B = None  # type: ignore[assignment]

LAW='native-binary32-rational-response-support/v1'
KERNEL='a7f525bf178a582fd3738c453bd24cb948d6d57a5188b877610306a237feb5eb'
CONTRACT='native-response-order-c1678592a6ed7f1022efd4305784ddad03402364d45f1c3efe8f29026094e947'
I=E.Interval
U=Q(1,2**24)
ETA=Q(1,2**150)
LITERALS=dict(
    a='1.442695040888963407359924681001892137',
    c1='-6.93145752e-1',c2='-1.42860677e-6',
    p5='5.082762527590693718096e-04',p4='6.757896990527504603057e-03',
    p3='5.114512081637298353406e-02',p2='2.473615434895520810817e-01',
    p1='7.257664613233124478488e-01',p0='9.999999999980870924916e-01',
    q2='2.159509375685829852307e-02',q1='-2.742335390411667452936e-01',
    q0='1.000000000000000000000e+00')


def magnitude(v):return max(abs(v.lower),abs(v.upper))
def sym(e):return I(-e,e)
def add(a,b):return P.add(a,b)
def sub(a,b):return P.add(a,b,-1)
def mul(a,b):return P.multiply(a,b)
def const(a):return P.constant(Q(a))


def polynomial(coefficients,argument):
    out=const(0)
    for c in coefficients:out=add(mul(out,argument),const(c))
    return out


def polynomial_range(poly):
    A.need(all(all(k=='t' for k in monomial) for monomial in poly),'One shared chart coordinate required')
    degree=max(map(len,poly),default=0)
    coefficients=[I.point(poly.get(('t',)*i,Q(0))) for i in range(degree+1)]
    return B.poly_range(coefficients)


def rounded(precursor):
    # Bound the actual one-rounding contact; interval endpoints themselves are
    # outward proof enclosures and need not be attained native values.
    error=E.ceil_grid(U*magnitude(precursor)+ETA)
    return precursor+sym(error),error


class Prepared:
    def __init__(self,kernel,contract):
        kernel=Path(kernel);data=kernel.read_bytes()
        A.need(hashlib.sha256(data).hexdigest()==KERNEL,'Changed admitted native kernel')
        A.need(contract.get('id')==CONTRACT and contract.get('kernel_sha256')==KERNEL,
               'Authenticated native response contract required')
        self.contract=contract;self.constants={};self.bindings=[]
        source=data.decode('utf-8')
        for name,literal in LITERALS.items():
            A.need(literal in source,'Constant no longer occurs in the authenticated kernel')
            # Nomination only. Exact decimal membership in the RNE cell below
            # proves the stored single-precision value, avoiding a double-round
            # assumption for this compiler literal.
            bits=struct.unpack('<I',struct.pack('<f',float(literal)))[0]
            cell=R.cell('binary32',bits)
            A.need(R.contains(cell,Q(literal)),'Compiler constant rounding differs')
            value=R.decoded('binary32',bits)['value'];self.constants[name]=value
            self.bindings.append(dict(name=name,decimal=literal,bits=bits,value=str(value),rounding_cell=cell['id']))

    def cell(self,lo,hi,k,slope,intercept):
        """Uniform proof on x=-z in one closed range-reduction cell."""
        c=self.constants;x=I(lo,hi);scale=Q(2)**k
        A.need(-8<=lo<=hi<=8 and -12<=k<=12,'Unsupported native rational chart')
        A.need(Q(k)-Q(1,2)<=c['a']*lo and c['a']*hi<=Q(k)+Q(1,2),'Range-index guard missing')
        # Magic rounding is in the binade with spacing exactly one.
        A.need(2**23 < c['a']*lo+12582912 <= c['a']*hi+12582912 < 2**24,'Range-index spacing differs')
        r0=x+k*(c['c1']+c['c2'])
        r1,e1=rounded(x+k*c['c1']);r,e2=rounded(r1+k*c['c2']);er=e1+e2
        records=[dict(operation='range_fma_1',value=r1.record(),contact=str(e1)),
                 dict(operation='range_fma_2',value=r.record(),contact=str(e2))]

        def horner(names):
            native=ideal=I.point(c[names[0]]);error=Q(0)
            for name in names[1:]:
                nxt,rounding=rounded(native*r+c[name])
                error=E.ceil_grid(error*magnitude(r)+magnitude(ideal)*er+rounding)
                ideal=ideal*r0+c[name];native=nxt
                records.append(dict(operation='horner_'+name,value=native.record(),
                                    contact=str(rounding),comparison_error=str(error)))
            return native,ideal,error

        ph,p0,ep=horner(['p5','p4','p3','p2','p1','p0'])
        qh,q0,eq=horner(['q2','q1','q0'])
        A.need(min(ph.lower,p0.lower,qh.lower,q0.lower)>0,'Unproved positive native/kernel numerator or denominator')
        a0=p0/q0;ah,ediv=rounded(ph/qh)
        ea=E.ceil_grid((ep+magnitude(a0)*eq)/qh.lower+ediv)
        # These sufficient binade checks imply exact normal power-of-two scaling
        # by the kernel's exponent-bit operation (no denormal branch here).
        A.need(Q(1,2)<ah.lower and ah.upper<2 and k>-125,'Unadmitted scaling significand/branch')
        y=scale*ah
        A.need(Q(2)**-126<y.lower and y.upper<Q(2)**127,'Scale could underflow or overflow')
        dh,eadd=rounded(1+y);d0=1+scale*a0
        A.need(dh.lower>0 and d0.lower>0,'Positive final denominator not proved')
        gh,eout=rounded(I.point(1)/dh)
        epsilon=E.ceil_grid((scale*ea+eadd)/(dh.lower*d0.lower)+eout)
        records += [dict(operation='rational_divide',value=ah.record(),contact=str(ediv),comparison_error=str(ea)),
                    dict(operation='normal_scale',value=y.record(),contact='0'),
                    dict(operation='one_plus_exp',value=dh.record(),contact=str(eadd)),
                    dict(operation='reciprocal',value=gh.record(),contact=str(eout))]

        # z=mid+radius*t, t in[-1,1]. Contract the complete rational numerator
        # BEFORE interval enclosure. All coefficients here are exact rationals.
        zl,zu=-hi,-lo;zm=(zl+zu)/2;zr=(zu-zl)/2
        z={():zm,('t',):zr};z={m:v for m,v in z.items() if v}
        rp=add(mul(const(-1),z),const(k*(c['c1']+c['c2'])))
        pp=polynomial([c['p'+str(i)] for i in range(5,-1,-1)],rp)
        qp=polynomial([c['q'+str(i)] for i in range(2,-1,-1)],rp)
        denominator=add(qp,mul(const(scale),pp))
        affine=add(mul(const(slope),z),const(intercept))
        numerator=sub(qp,mul(affine,denominator))
        db,db_record=polynomial_range(denominator);nb,nb_record=polynomial_range(numerator)
        A.need(db.lower>0,'Kernel comparison denominator positivity failed')
        residual=nb/db+sym(epsilon)
        return dict(k=k,x=[str(lo),str(hi)],z=[str(zl),str(zu)],
            range_index_guard=[str(Q(k)-Q(1,2)),str(Q(k)+Q(1,2))],
            range_reduction_error=str(er),operations=records,native_curve_discrepancy=str(epsilon),
            curve_numerator=P.serial(qp),curve_denominator=P.serial(denominator),
            contracted_remainder_numerator=P.serial(numerator),
            denominator_proof=db_record,remainder_numerator_proof=nb_record,
            remainder=residual.record(),normal_exact_scaling=True,ideal_exp_accuracy_used=False)

    def affine(self,cover):
        A.need(cover.get('contract')==CONTRACT and cover.get('shared_argument_required') is True,'Unadmitted paid affine cover')
        lo,hi=map(Q,cover['requested'])
        A.need(-8<=lo<=hi<=8,'Required domain exceeds the proved native rational chart')
        a=self.constants['a'];cells=[]
        for k in range(-12,13):
            xl=max(-hi,(Q(k)-Q(1,2))/a);xu=min(-lo,(Q(k)+Q(1,2))/a)
            if xl<=xu:cells.append(self.cell(xl,xu,k,Q(cover['slope']),Q(cover['intercept'])))
        intervals=sorted((Q(r['x'][0]),Q(r['x'][1])) for r in cells)
        A.need(intervals and intervals[0][0]==-hi and intervals[-1][1]==-lo,'Incomplete range-cell cover')
        A.need(all(a[1]>=b[0] for a,b in zip(intervals,intervals[1:])),'Gap in native range-cell cover')
        low=min(Q(r['remainder'][0]) for r in cells);high=max(Q(r['remainder'][1]) for r in cells)
        old=I(*map(Q,cover['residual']));new=I(low,high);joined=old.intersect(new)
        return dict(law=LAW,contract=CONTRACT,parent_cover=cover['id'],requested=cover['requested'],
            slope=cover['slope'],intercept=cover['intercept'],rational_remainder=new.record(),
            inherited_remainder=old.record(),intersection=joined.record(),cells=cells,
            gained_lower=new.lower>old.lower,gained_upper=new.upper<old.upper,
            bound_ratio=str((joined.upper-joined.lower)/(old.upper-old.lower)) if old.upper>old.lower else None,
            scalar_bound_only=True,joint_source_binding_required=True,native_graph_derivative_claim=False,
            shared_curve_law='NR-A/NR-C, with same hidden response, proposal, original and contacts',
            complete_decision_guarantee=False,actual_future_guarantee=False)
