"""Exact finite numerical rounding cells and shared affine preimages.

The declared store is round-to-nearest, ties-to-even. This is not a semantics
model for an opaque reduction or elementary approximation kernel. Signed zero
is merged only for numerical equality. Original native-carrier membership and
whole-source applicability remain separate from the rational affine witness.
"""
from fractions import Fraction as Q
from . import exact_affine_feasibility as A

LAW='exact-binary-rne-numerical-preimage/v1'
FORMATS={'binary32':dict(exponent_bits=8,fraction_bits=23),
         'binary64':dict(exponent_bits=11,fraction_bits=52)}


def format_spec(format):
    if type(format)is str:
        A.need(format in FORMATS,'Unadmitted binary format name');format=FORMATS[format]
    A.need(type(format)is dict and set(format)=={'exponent_bits','fraction_bits'},'Explicit binary format required')
    e,f=format['exponent_bits'],format['fraction_bits']
    A.need(type(e)is int and type(f)is int and 2<=e<=11 and 2<=f<=52,'Unsupported binary format extent')
    return dict(exponent_bits=e,fraction_bits=f)


def power2(exponent):
    return Q(2**exponent) if exponent>=0 else Q(1,2**(-exponent))


def decoded(format,bits):
    fmt=format_spec(format);e,f=fmt['exponent_bits'],fmt['fraction_bits'];width=1+e+f
    A.need(type(bits)is int and 0<=bits<2**width,'Literal in-range bit pattern required')
    sign=bits>>(e+f);exponent=(bits>>f)&(2**e-1);fraction=bits&(2**f-1)
    A.need(exponent!=2**e-1,'NaN/infinity has no admitted finite numerical rounding cell')
    bias=2**(e-1)-1
    mantissa=fraction if exponent==0 else 2**f+fraction
    value=mantissa*power2((1-bias if exponent==0 else exponent-bias)-f)
    return dict(format=fmt,bits=bits,sign=sign,exponent=exponent,fraction=fraction,
                magnitude_bits=bits&(2**(e+f)-1),even=mantissa%2==0,value=-value if sign else value)


def finite_domain(format):
    fmt=format_spec(format);e,f=fmt['exponent_bits'],fmt['fraction_bits'];emax=2**(e-1)-1
    largest=decoded(fmt,((2**e-1)<<f)-1)['value'];virtual=power2(emax+1)
    outer=(largest+virtual)/2
    return dict(lower=str(-outer),upper=str(outer),lower_closed=False,upper_closed=False,
                largest_finite=str(largest),virtual_next_power=str(virtual),
                scope='real precursor values whose declared RNE numerical result is finite')


def cell(format,bits,*,observation='numerical-finite-value'):
    A.need(observation=='numerical-finite-value','Signed-zero bit preservation needs a separate native operation premise')
    d=decoded(format,bits);fmt=d['format'];e,f=fmt['exponent_bits'],fmt['fraction_bits']
    magnitude=d['magnitude_bits'];largest=((2**e-1)<<f)-1;bias=2**(e-1)-1
    if magnitude==0:
        eta=power2(1-bias-f);lower,upper=-eta/2,eta/2;closed=True
        previous,next_value=-eta,eta;canonical=0
    else:
        lo=decoded(fmt,magnitude-1)['value']
        hi=decoded(fmt,magnitude+1)['value'] if magnitude<largest else power2(bias+1)
        previous,next_value=(-hi,-lo) if d['sign'] else (lo,hi)
        lower=(previous+d['value'])/2;upper=(d['value']+next_value)/2
        closed=d['even'];canonical=bits
    result=dict(law=LAW,format=fmt,canonical_bits=canonical,observation=observation,
        value=str(d['value']),predecessor=str(previous),successor=str(next_value),
        lower=str(lower),upper=str(upper),lower_closed=closed,upper_closed=closed,
        rounding='nearest with ties to even significand',zero_sign_merged=True,
        outer_neighbor_is_virtual=magnitude==largest,
        arithmetic_premise='one correctly rounded store of the supplied exact real precursor',
        opaque_native_kernel_admitted=False,original_source_membership_proved=False)
    result['id']='native-rounding-cell-'+A.digest(result);return result


def verify(record):
    A.need(type(record)is dict and record.get('law')==LAW,'Complete rounding cell required')
    A.need(record==cell(record['format'],record['canonical_bits'],observation=record['observation']),
           'Changed native rounding boundary, parity or observation contract')
    return True


def contains(record,value):
    verify(record);v=A.number(value);lo,hi=Q(record['lower']),Q(record['upper'])
    return (v>lo or v==lo and record['lower_closed']) and (v<hi or v==hi and record['upper_closed'])


def affine_preimage(format,bits,coefficients,bias=0,*,origin='declared-store'):
    c=cell(format,bits);a=list(map(A.number,coefficients));b=A.number(bias)
    A.need(a and type(origin)is str,'Complete shared original affine precursor required')
    rows=[dict(coefficients=list(map(str,a)),bias=str(b-Q(c['lower'])),strict=not c['lower_closed'],origin=origin+'/lower'),
          dict(coefficients=list(map(str,(-v for v in a))),bias=str(Q(c['upper'])-b),strict=not c['upper_closed'],origin=origin+'/upper')]
    result=dict(law=LAW+'/affine',dimension=len(a),cell=c,coefficients=list(map(str,a)),bias=str(b),rows=rows,
        applicability='the exact precursor is this affine form on the SAME original tuple, followed by exactly this one RNE store',
        native_input_membership='separate; a rational witness does not establish a discrete native original',
        reassociation_or_fusion_allowed=False,decision_or_future_guarantee=False)
    result['id']='native-affine-preimage-'+A.digest(result);return result


def _joint_rows(stores,original_rows,dimension):
    A.need(type(stores)is list and stores,'At least one declared native store required')
    domain=A.admitted(original_rows,dimension);rows=list(domain)
    for s in stores:
        A.need(s.get('law')==LAW+'/affine' and s['dimension']==dimension,'Native stores must share the original tuple')
        origin=s['rows'][0]['origin'].removesuffix('/lower')
        A.need(s==affine_preimage(s['cell']['format'],s['cell']['canonical_bits'],s['coefficients'],s['bias'],origin=origin),
               'Changed exact store preimage')
        rows+=s['rows']
    return domain,rows


def _joint_record(stores,domain,dimension,proof):
    # The existing verifier is independent of the new cell construction.
    A.verify(domain+[r for s in stores for r in s['rows']],dimension,proof)
    result=dict(law=LAW+'/joint',dimension=dimension,original_domain=domain,stores=stores,proof=proof,status=proof['status'],
        shared_original=True,independent_error_choices=False,exact_inverse_relation=True,
        original_native_carrier_membership_proved=False,whole_model_preimage_proved=False,
        source_outcome_queries=0,actual_future_guarantee=False)
    result['id']='native-joint-preimage-'+A.digest(result);return result


def joint_preimage(stores,original_rows,dimension,*,row_budget=20000,pair_budget=200000):
    domain,rows=_joint_rows(stores,original_rows,dimension)
    proof=A.certify(rows,dimension,row_budget=row_budget,pair_budget=pair_budget)
    return _joint_record(stores,domain,dimension,proof)


def verify_joint(record):
    A.need(type(record)is dict and record.get('law')==LAW+'/joint','Complete shared rounding preimage required')
    domain,rows=_joint_rows(record['stores'],record['original_domain'],record['dimension'])
    A.need(record==_joint_record(record['stores'],domain,record['dimension'],record['proof']),
           'Changed shared store binding, applicability or affine proof')
    return True


def finite_rank(format,rank):
    """Increasing numerical order, with exactly one zero in the quotient."""
    fmt=format_spec(format);e,f=fmt['exponent_bits'],fmt['fraction_bits'];m=((2**e-1)<<f)-1
    A.need(type(rank)is int and 0<=rank<=2*m,'Finite numerical rank required')
    bits=((1<<(e+f))|(m-rank)) if rank<m else rank-m
    d=decoded(fmt,bits)
    return dict(rank=rank,bits=bits,value=str(d['value']))


def least_native(format,lower,*,strict=False):
    fmt=format_spec(format);e,f=fmt['exponent_bits'],fmt['fraction_bits'];m=((2**e-1)<<f)-1
    lower=A.number(lower);A.need(type(strict)is bool,'Explicit endpoint strictness required')
    lo,hi=0,2*m+1;steps=[]
    while lo<hi:
        middle=(lo+hi)//2;row=finite_rank(fmt,middle);value=Q(row['value'])
        admitted=value>lower if strict else value>=lower
        steps.append(dict(**row,meets_lower=admitted))
        if admitted:hi=middle
        else:lo=middle+1
    return dict(format=fmt,lower=str(lower),strict=strict,
        candidate=None if lo==2*m+1 else finite_rank(fmt,lo),search=steps,
        proof='monotone exact decoded finite rank; first representable value satisfying the lower endpoint',
        zero_sign_merged=True,original_outcome_queries=0)


def native_one_dimensional(stores,original_rows,input_format,*,row_budget=20000,pair_budget=200000):
    """Exact numerical native-original feasibility for the whole scalar carrier."""
    real=joint_preimage(stores,original_rows,1,row_budget=row_budget,pair_budget=pair_budget)
    return _native_from_real(real,input_format)


def _native_from_real(real,input_format):
    verify_joint(real);A.need(real['dimension']==1,'One actual original coordinate required')
    stores=real['stores'];fmt=format_spec(input_format);maximum=Q(finite_domain(fmt)['largest_finite'])
    lower,upper=-maximum,maximum;lower_closed=upper_closed=True
    lower_owner=upper_owner='finite native input carrier';contradictions=[]
    rows=real['proof']['rows']
    for index,row in enumerate(rows):
        a,b=Q(row['coefficients'][0]),Q(row['bias']);closed=not row['strict']
        if not a:
            if b<0 or b==0 and not closed:contradictions.append(index)
            continue
        value=-b/a
        if a>0:
            if value>lower:lower,lower_closed,lower_owner=value,closed,index
            elif value==lower and not closed:lower_closed=False;lower_owner=index
        else:
            if value<upper:upper,upper_closed,upper_owner=value,closed,index
            elif value==upper and not closed:upper_closed=False;upper_owner=index
    search=least_native(fmt,lower,strict=not lower_closed);candidate=search['candidate']
    feasible=not contradictions and candidate is not None and (Q(candidate['value'])<upper or Q(candidate['value'])==upper and upper_closed)
    if feasible:
        point=Q(candidate['value'])
        A.need(all((Q(r['coefficients'][0])*point+Q(r['bias'])>0 if r['strict'] else
                    Q(r['coefficients'][0])*point+Q(r['bias'])>=0) for r in rows),'Native witness violates a shared source constraint')
        A.need(all(contains(s['cell'],Q(s['coefficients'][0])*point+Q(s['bias'])) for s in stores),
               'Native witness escaped a requested store cell')
    result=dict(law=LAW+'/native-one-dimensional',format=fmt,real_preimage=real,
        status='FEASIBLE' if feasible else 'EMPTY',witness=candidate if feasible else None,
        interval=dict(lower=str(lower),upper=str(upper),lower_closed=lower_closed,upper_closed=upper_closed,
                      lower_origin=lower_owner,upper_origin=upper_owner,constant_contradictions=contradictions),
        search=search,original_native_numerical_membership_proved=True,
        whole_source_applicability='separate exact affine precursor/one-store premises; no opaque kernel admission',
        signed_zero_bit_preservation=False,actual_future_guarantee=False)
    result['id']='native-original-preimage-'+A.digest(result);return result


def verify_native(record):
    A.need(type(record)is dict and record.get('law')==LAW+'/native-one-dimensional','Complete scalar native preimage required')
    A.need(record==_native_from_real(record['real_preimage'],record['format']),
           'Changed native original carrier, inverse interval, rank proof or witness')
    return True
