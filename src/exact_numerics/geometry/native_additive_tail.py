"""Exact fixed-addition tail preimages via owned RNE cells, without native calls."""
from fractions import Fraction as Q
from . import exact_rounding_preimage as R, producer_native_rows as P

LAW='exact-native-fixed-addition-tail-preimage/v1'


def greatest(format, upper, strict=False):
    proof=R.least_native(format,-Q(upper),strict=strict);candidate=proof['candidate']
    if candidate is None:return None
    f=R.format_spec(format);m=((2**f['exponent_bits']-1)<<f['fraction_bits'])-1
    return R.finite_rank(format,2*m-candidate['rank'])


def rank_of(format,bits):
    d=R.decoded(format,bits);f=d['format'];m=((2**f['exponent_bits']-1)<<f['fraction_bits'])-1
    return m-d['magnitude_bits'] if d['sign'] else m+d['magnitude_bits']


def inward(format,lower,upper,lower_closed,upper_closed):
    lo=R.least_native(format,lower,strict=not lower_closed)['candidate']
    hi=greatest(format,upper,strict=not upper_closed)
    if lo is None or hi is None or lo['rank']>hi['rank']:return None
    return dict(first=lo,last=hi,native_numerical_count=hi['rank']-lo['rank']+1)


def derive(format,constant_bits,target_bits):
    fmt=R.format_spec(format);constants=[R.decoded(fmt,b) for b in constant_bits]
    target=R.decoded(fmt,target_bits);rank=rank_of(fmt,target_bits)
    current=dict(first=R.finite_rank(fmt,rank),last=R.finite_rank(fmt,rank),native_numerical_count=1)
    steps=[]
    for index in reversed(range(len(constants))):
        lower=R.cell(fmt,current['first']['bits']);upper=R.cell(fmt,current['last']['bits'])
        c=constants[index]['value'];lo=Q(lower['lower'])-c;hi=Q(upper['upper'])-c
        preimage=inward(fmt,lo,hi,lower['lower_closed'],upper['upper_closed'])
        steps.append(dict(index=index,constant_bits=constant_bits[index],output_interval=current,
            exact_real_preimage=dict(lower=str(lo),upper=str(hi),lower_closed=lower['lower_closed'],upper_closed=upper['upper_closed']),
            input_interval=preimage))
        current=preimage
        if current is None:break
    return dict(law=LAW,format=fmt,constants=list(constant_bits),target_bits=target_bits,
        target_value=str(target['value']),inverse=current,steps=steps,
        scope='maximal finite numerical input fiber of the complete fixed ordered-addition tail',
        source_input_preimage_proved=False,source_or_native_queries=0,zero_sign_merged=True)


def verify(record):
    P.need(record.get('law')==LAW,'An exact native-tail record is required')
    fmt=record['format'];expected=derive(fmt,record['constants'],record['target_bits'])
    P.need(record==expected,'Changed tail, source order, target, parity or preimage')
    # Independent immediate-neighbor minimal/maximal checks at every inverse step.
    f=R.format_spec(fmt);m=((2**f['exponent_bits']-1)<<f['fraction_bits'])-1
    def admitted(value,cell):
        lo,hi=Q(cell['lower']),Q(cell['upper'])
        return (value>lo or value==lo and cell['lower_closed']) and (value<hi or value==hi and cell['upper_closed'])
    for step in record['steps']:
        cell=step['exact_real_preimage'];inv=step['input_interval']
        if inv is None:continue
        first,last=inv['first'],inv['last']
        P.need(admitted(Q(first['value']),cell) and admitted(Q(last['value']),cell),'Inverse endpoints fail exact guard')
        if first['rank']>0:P.need(not admitted(Q(R.finite_rank(fmt,first['rank']-1)['value']),cell),'Missing lower extremum')
        if last['rank']<2*m:P.need(not admitted(Q(R.finite_rank(fmt,last['rank']+1)['value']),cell),'Missing upper extremum')
    return dict(verified=True,maximal_input_interval=True,source_or_native_queries=0)
