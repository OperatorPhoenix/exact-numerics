"""Conditional finite native-pair modulus; P1-P7 retain displacement.

The smooth polynomials are the pinned implementation's own coefficients.
No ideal tanh fact or native monotonicity supplies the proof.
"""
from fractions import Fraction as Q
from . import native_tanh32_contract as N
from .ordered_affine_native import U,ETA

LAW='native-tanh32-paired-modulus/v1'
def mul(a,b):
    v=[x*y for x in a for y in b];return min(v),max(v)
def add(a,b):return a[0]+b[0],a[1]+b[1]
def scale(a,x):return mul(a,(x,x))
def mag(a):return max(map(abs,a))
def rnd(m):return U*m+ETA/2
def interval(a):return list(map(str,a))

def polynomial(row,x):
    b,*c=map(N.val,row);y=x-b;h=c[-1]
    for ci in reversed(c[:-1]):h=h*y+ci
    return h

def derive(rows):
    """Rational uniform proof on the complete structural carrier; no calls."""
    pieces=[]
    for i,(lo,hi) in enumerate(N.bins()):
        if i==31:
            pieces.append(dict(index=i,bits=[lo,hi],real_interval=interval((N.val(lo),N.val(hi))),
                derivative_bound='0',native_error='0',steps=[],rule='paid-saturation'))
            continue
        b,*c=map(N.val,rows[i])
        for start,end in N.subpieces(lo,hi):
            # Includes the real gap through the next native argument.
            real=(N.val(start),N.val(end+1));y=(real[0]-b,real[1]-b)
            my=mag(y);ey=rnd(my);h=(c[-1],c[-1]);d=(Q(0),Q(0));e=Q(0);steps=[]
            for ci in reversed(c[:-1]):
                bound=(mag(h)+e)*(my+ey)+abs(ci)
                N.need(bound<=N.val(N.MAX),'Unproved finite intermediate')
                e=(my+ey)*e+mag(h)*ey+rnd(bound)
                d=add(mul(d,y),h);h=add(mul(h,y),(ci,ci))
                steps.append(dict(polynomial=interval(h),derivative=interval(d),native_error=str(e),
                                  native_precursor_magnitude=str(bound)))
            pieces.append(dict(index=i,bits=[start,end],real_interval=interval(real),
                derivative_bound=str(mag(d)),native_error=str(e),steps=steps,
                center_error=str(ey),rule='polynomial-derivative-and-fma-error'))
    joins=[]
    for i,(lo,_) in enumerate(N.bins()[1:],1):
        t=N.val(lo);left=polynomial(rows[i-1],t);right=polynomial(rows[i],t)
        joins.append(dict(index=i,threshold=str(t),left=str(left),right=str(right),jump=str(abs(right-left))))
    N.need(polynomial(rows[0],Q(0))==0,'Zero crossing has a missing join')
    return dict(law=LAW,arithmetic_binding=N.BINDING_SHA,parts_per_regime=8,pieces=pieces,joins=joins,
        exact_rational=True,native_primitive_calls=0,
        trusted_boundary='inherited reviewed pinned binary correspondence; IEEE RNE and gradual underflow',
        slack='polynomial interval derivatives, triangle join sum and uniform native-error envelopes; none claimed optimal')

class Reader:
    def __init__(self,native,proof=None):
        N.need(isinstance(native,N.Reader),'An admitted pinned native reader is required')
        self.native=native;derived=derive(native.rows)
        N.need(proof is None or proof==derived,'Paired coefficient/arithmetic proof differs')
        self.proof=derived

    def pair(self,lower,upper,delta,*,same_raw_bits=False):
        lo,hi,d=map(N.rational,(lower,upper,delta))
        N.need(d>=0 and type(same_raw_bits)is bool,'Nonnegative raw displacement and explicit equality premise required')
        scalar=self.native.interval(lo,hi)
        N.need(scalar['status']=='INCLUDED','Empty raw-pair domain')
        ul,uh=map(Q,scalar['output']);baseline=uh-ul
        # Intersect the numerical source range with the exact native carrier.
        l=Q(N.R.least_native('binary32',lo)['candidate']['value'])
        h=-Q(N.R.least_native('binary32',-hi)['candidate']['value'])
        d=min(d,h-l)
        positive=(max(Q(0),l),h);negative=(max(Q(0),-h),-l)
        active=[]
        for k,p in enumerate(self.proof['pieces']):
            a,b=map(Q,p['real_interval'])
            if any(y>=0 and x<=y and max(x,a)<=min(y,b) for x,y in (positive,negative)):active.append(k)
        L=max(Q(self.proof['pieces'][k]['derivative_bound']) for k in active)
        E=max(Q(self.proof['pieces'][k]['native_error']) for k in active)
        joins=[]
        for j in self.proof['joins']:
            t=Q(j['threshold'])
            for sign in (-1,1):
                if l<=sign*t<=h:joins.append(dict(index=j['index'],sign=sign,jump=j['jump']))
        J=sum((Q(j['jump']) for j in joins),Q(0))
        envelope=L*d+J+2*E;bound=min(baseline,envelope);rule='paired-polynomial-modulus'
        bit_equal=False
        if same_raw_bits or d==0:
            bound=Q(0);rule='deterministic-equality'
            bit_equal=same_raw_bits or not l<=0<=h
        elif scalar['constant_output_bits'] is not None:
            bound=Q(0);rule='paid-signed-saturation';bit_equal=True
        elif scalar['identity_bits_preserved']:
            bound=d;rule='paid-bit-identity-region'
        return dict(law=LAW,requested_region=list(map(str,(lo,hi))),delta_raw_upper=str(N.rational(delta)),
            effective_delta_raw_upper=str(d),same_raw_bits_antecedent=same_raw_bits,
            abs_delta_native_upper=str(bound),delta_native=interval((-bound,bound)),rule=rule,
            baseline_independent_hulls=str(baseline),strictly_stronger_than_hulls=bound<baseline,
            polynomial_displacement_coefficient=str(L),table_join_budget=str(J),one_execution_native_error=str(E),
            raw_modulus_before_hull_intersection=str(envelope),active_pieces=active,possible_joins=joins,
            conditional_bit_equality=bit_equal,numeric_equality_preserves_zero_sign=False,
            source_raw_pair_required=True,original_family_proved=False,future_guarantee=False,
            native_primitive_calls=0,arithmetic_binding=N.BINDING_SHA)
