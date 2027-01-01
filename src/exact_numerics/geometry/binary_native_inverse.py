"""A certified discrete inverse of a complete ordered native aggregation.

The candidate decoder is only a nomination. Acceptance uses the exact identity
D(y-b)-x=(DK-I)x+D e(x), a charged outward coefficient enclosure and the complete
ordered native error bound. No learned value is put on the proof grid.
"""
import base64
from fractions import Fraction as Q
import numpy as np
from . import exact_affine_feasibility as A
try:
    from ..construct.joint_categorical_decoder import _idot, _absmax, BITS, SCALE, LIMIT
except ImportError:
    _idot = None  # type: ignore[assignment]
    _absmax = None  # type: ignore[assignment]
    BITS = None  # type: ignore[assignment]
    SCALE = None  # type: ignore[assignment]
    LIMIT = None  # type: ignore[assignment]

LAW='certified-shared-binary-native-inverse/v1'


def pack(a):
    a=np.asarray(a)
    A.need(a.dtype==np.int64 and a.ndim in (1,2),'Literal integer coefficient array required')
    a=np.ascontiguousarray(a.astype('<i8'))
    return dict(dtype='<i8',shape=list(a.shape),data=base64.b64encode(a.tobytes()).decode())


def unpack(p):
    A.need(type(p)is dict and set(p)=={'dtype','shape','data'} and p['dtype']=='<i8',
           'Declared integer coefficient payload required')
    A.need(type(p['shape'])is list and len(p['shape'])in (1,2) and all(type(x)is int and x>0 for x in p['shape']),
           'Nonempty coefficient extents required')
    a=np.frombuffer(base64.b64decode(p['data'],validate=True),dtype='<i8').reshape(p['shape'])
    A.need(pack(a)==p,'Noncanonical integer coefficient payload');return a


def dyadic(values):
    """Clear literal finite binary denominators without changing any value."""
    a=np.asarray(values)
    A.need(a.dtype in (np.dtype('float32'),np.dtype('float64')) and np.isfinite(a).all(),
           'Literal finite native coefficients required')
    ratios=[float(v).as_integer_ratio() for v in a.flat]
    power=max((d.bit_length()-1 for _,d in ratios),default=0)
    integers=[n*(1<<power)//d for n,d in ratios]
    A.need(max(map(abs,integers),default=0)<LIMIT,'Exact coefficient integer capacity exceeded')
    return np.asarray(integers,np.int64).reshape(a.shape),power


def grid_bounds(integers,power):
    A.need(type(power)is int and 0<=power<=1074 and np.asarray(integers).dtype==np.int64,
           'Exact dyadic coefficient frame required')
    if power>=BITS:
        divisor=1<<(power-BITS)
        if divisor<LIMIT:
            lo=integers//divisor;hi=-((-integers)//divisor)
        else:
            lo=np.asarray([int(v)//divisor for v in integers.flat],np.int64).reshape(integers.shape)
            hi=np.asarray([-(-int(v)//divisor) for v in integers.flat],np.int64).reshape(integers.shape)
    else:
        factor=1<<(BITS-power)
        A.need(_absmax(integers)*factor<LIMIT,'Proof grid scaling exceeds integer capacity')
        lo=hi=integers*factor
    return lo,hi


def nominate(K,power):
    """One fixed coefficient-only nomination; SVD rank is not an acceptance."""
    a=np.ldexp(np.asarray(K,np.float64),-power)
    D=np.linalg.pinv(a,rcond=1e-12)
    scaled=np.ldexp(D,BITS)
    A.need(np.isfinite(scaled).all() and np.max(np.abs(scaled))<2**30,
           'Nominated decoder exceeds fixed exact-contraction capacity')
    return np.rint(scaled).astype(np.int64)


def certify(K,power,alpha,additions,D):
    K=np.asarray(K);alpha=np.asarray(alpha);D=np.asarray(D)
    A.need(K.dtype==alpha.dtype==D.dtype==np.int64 and K.ndim==2 and D.shape==K.T.shape and
           alpha.shape==(K.shape[0],) and np.all(alpha>=0),'Complete exact source and decoder matrices required')
    A.need(type(additions)is int and 0<additions<2**24,'Ordered binary32 reduction extent required')
    A.need(type(power)is int and 0<=power<=1074,'Literal common coefficient denominator required')
    A.need(_absmax(K)<LIMIT and _absmax(alpha)<LIMIT and _absmax(D)<2**30,'Coefficient capacity exceeded')
    # This bound also establishes every exact partial precursor stays below the
    # largest finite value, so overflow is not assumed away in the error proof.
    largest=Q((2**24-1)*2**104)
    headroom=Q(int(alpha.max()),1<<power)*Q(2**24,2**24-additions)
    A.need(headroom<largest,'No uniform finite headroom for the declared ordered source')
    lo,hi=grid_bounds(K,power);_,a_hi=grid_bounds(alpha,power)
    pos=np.maximum(D,0);neg=np.minimum(D,0)
    lower=_idot(pos,lo)+_idot(neg,hi)
    upper=_idot(pos,hi)+_idot(neg,lo)
    identity=np.eye(K.shape[1],dtype=np.int64)*(SCALE*SCALE)
    lower-=identity;upper-=identity
    radius=np.maximum(np.abs(lower),np.abs(upper))
    A.need(K.shape[1]*_absmax(radius)<LIMIT,'Residual row sum exceeds integer capacity')
    residual=radius.sum(axis=1,dtype=np.int64)
    noise=_idot(np.abs(D),a_hi[:,None]).reshape(-1)
    denominator=SCALE*SCALE*(2**24-additions)
    numerators=[int(r)*(2**24-additions)+int(n)*additions for r,n in zip(residual,noise)]
    accepted=all(2*n<denominator for n in numerators)
    record=dict(law=LAW,status='CERTIFIED' if accepted else 'UNCERTIFIED',
        K=pack(K),power=power,alpha=pack(alpha),additions=additions,decoder=pack(D),
        proof_grid_bits=BITS,source_values_quantized=False,
        residual_lower_sha256=A.digest(pack(lower)),residual_upper_sha256=A.digest(pack(upper)),
        residual_row_numerators=residual.tolist(),native_row_numerators=noise.tolist(),
        total_error_numerators=list(map(str,numerators)),total_error_denominator=str(denominator),
        largest_error=str(Q(max(numerators),denominator)),uniform_native_headroom=str(headroom),
        scope='all shared binary assignments, every repeated role, all ordered aggregation outputs',
        exact_identity='D(y-b)-x=(DK-I)x+D e(x)',
        arithmetic='binary32 separate products and source-ordered RNE sums; binary products exact; numerical zero quotient',
        error_scope='conservative outward coefficient and native rounding bounds, no attainment or zero-gap claim',
        injectivity_proved=accepted,whole_decision_atlas=False,actual_future_guarantee=False,
        cost=dict(checked_integer_matrix_products=5,coefficient_only=True,source_outcome_queries=0))
    record['id']='binary-native-inverse-'+A.digest(record);return record


def verify(record):
    A.need(type(record)is dict and record.get('law')==LAW,'Complete binary original inverse required')
    expected=certify(unpack(record['K']),record['power'],unpack(record['alpha']),
                     record['additions'],unpack(record['decoder']))
    A.need(record==expected,'Changed inverse coefficients, capacities, bounds or source contract')
    return dict(verified=True,status=record['status'],injectivity_proved=record['injectivity_proved'],
                largest_error=record['largest_error'])


def decode(record,values,bias):
    A.need(record.get('status')=='CERTIFIED' and record.get('id')==
           'binary-native-inverse-'+A.digest({k:v for k,v in record.items() if k!='id'}),
           'Certified unmodified inverse required')
    D=unpack(record['decoder']);b=np.asarray(bias)
    A.need(b.dtype==np.int64 and b.shape==(D.shape[1],),'Complete exact source bias required')
    y,p=dyadic(values);A.need(y.shape==b.shape,'Complete native aggregation required')
    power=max(p,record['power'])
    v=y.astype(object)*(1<<(power-p))-b.astype(object)*(1<<(power-record['power']))
    # Same denominator-clearing exact integer contraction as categorical_field;
    # arbitrary-size integers are retained instead of silently overflowing i64.
    numerator=D.astype(object)@v;denominator=1<<(power+BITS)
    bits=np.asarray([int(2*int(n)>=denominator) for n in numerator],np.int64)
    return dict(bits=bits.tolist(),exact_decoder_numerators=list(map(str,numerator)),
                exact_decoder_denominator=str(denominator),
                source_image_membership='requires exact same-source ordered forward check',
                zero_sign_preservation=False)
