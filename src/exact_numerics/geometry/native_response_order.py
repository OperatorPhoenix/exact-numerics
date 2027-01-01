"""Pinned complete-carrier native order evidence and uniform response bounds.

This is an interval inclusion contract, not an ideal-exp accuracy claim. Its
positive-bin displacement is established by complete finite execution. Source
relationships between different arguments remain the caller's obligation.
"""
import ctypes, hashlib, json
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from . import exact_rounding_preimage as R
from . import exact_affine_feasibility as A

LAW='native-binary32-exp-order/v1'
CORRESPONDENCE='a4548296978452d829d299a4696e167aafa960915baf28888e23c0498f129245'
ORDER='760a691066377c507b291efc76878d14ed471a6a1bf7a37a0c30288a52c4d96e'
TOTAL=2*0x7f800000
CHUNK=1<<22

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def evidence(correspondence,order):
    """Authenticate accepted exhaustive receipts; does not rerun 4B inputs.

    The two anchors refer to accepted recorded executions. A changed scalar
    implementation requires new complete correspondence/order evidence. Receipt
    verification and independent full computational replay are distinct.
    """
    correspondence,order=Path(correspondence),Path(order)
    A.need(sha(correspondence/'RESULT.json')==CORRESPONDENCE,'Unaccepted native correspondence')
    A.need(sha(order/'RESULT.json')==ORDER,'Unaccepted complete native order result')
    c,o=read(correspondence/'RESULT.json'),read(order/'RESULT.json')
    A.need(sha(correspondence/'CHUNKS.jsonl')==c['chunk_receipts_sha256'],'Changed correspondence coverage')
    A.need(sha(order/'CHUNKS.jsonl')==o['chunk_receipts_sha256'],'Changed order coverage')
    cc=[json.loads(s) for s in (correspondence/'CHUNKS.jsonl').read_text().splitlines()]
    oo=[json.loads(s) for s in (order/'CHUNKS.jsonl').read_text().splitlines()]
    A.need(len(cc)==len(oo)==TOTAL//CHUNK,'Incomplete native carrier')
    carry=0;delta=0;nonmonotone=0;stream=hashlib.sha256()
    for i,(a,b) in enumerate(zip(cc,oo)):
        for row in [a,b]:
            A.need(row['chunk']==i and row['start']==i*CHUNK and row['stop']==(i+1)*CHUNK
                   and row['elements']==CHUNK,'Noncontiguous finite carrier')
            A.need(row['mxcsr']&0xe040==0,'Unadmitted arithmetic control')
        A.need(a['mismatches']==0 and a['native_sha256']==a['constructed_sha256']==b['output_sha256'],
               'Native correspondence/order stream differs')
        A.need(b['carry_in']==carry and b['carry_out']>=carry,'Broken prefix maximum')
        carry=b['carry_out'];delta=max(delta,b['maximum_displacement']);nonmonotone+=b['nonmonotone_elements']
        stream.update(bytes.fromhex(a['native_sha256']))
    A.need(stream.hexdigest()==c['native_stream_hash']==o['native_stream_hash'],'Changed complete output stream')
    A.need(delta==o['displacement'] and nonmonotone==o['nonmonotone_elements'],'Changed order displacement')
    context=c['context']
    A.need(sha(correspondence/'native_exp32.dll')==context['dll_sha256'],'Changed native context helper')
    result=dict(law=LAW,correspondence_sha256=CORRESPONDENCE,order_sha256=ORDER,
        finite_input_patterns=TOTAL,displacement=delta,nonmonotone_elements=nonmonotone,
        numpy_sha256=context['numpy_sha256'],dll_sha256=context['dll_sha256'],
        kernel_sha256=context['kernel_sha256'],native_stream_hash=stream.hexdigest(),
        input='all finite binary32 values including both zeros',output='nonnegative binary32 including positive infinity',
        observation='numerical inclusion; neither signed intermediate bits nor exception flags',
        ideal_exp_accuracy_claim=False,decision_guarantee=False,future_guarantee=False,
        verification='authenticated complete finite execution receipts; full computation separately replayable')
    result['id']='native-response-order-'+A.digest(result);return result

class Reader:
    def __init__(self,correspondence,order):
        self.contract=evidence(correspondence,order)
        self.lib=ctypes.CDLL(str((Path(correspondence)/'native_exp32.dll').resolve()))
        self.lib.native_exp32_mxcsr.restype=ctypes.c_uint
        import numpy._core._multiarray_umath as binary
        A.need(np.__version__=='2.4.0' and sha(binary.__file__)==self.contract['numpy_sha256'],
               'Installed NumPy differs from complete native correspondence')
        features=binary.__cpu_features__
        A.need(features.get('AVX2') and features.get('FMA3'),'Unadmitted CPU ISA')
        A.need(np.lib.introspect.opt_func_info(func_name='exp',signature='f')['exp']['ff']['current']=='X86_V3',
               'Unadmitted exponential dispatch')
        self.context()

    def context(self):
        A.need(int(self.lib.native_exp32_mxcsr())&0xe040==0,'Requires RNE with FTZ=DAZ=0')

    def exp_array(self,lower,upper):
        self.context();lower=np.asarray(lower);upper=np.asarray(upper)
        A.need(lower.dtype==upper.dtype==np.dtype('f4') and lower.shape==upper.shape,'Matching native binary32 endpoints required')
        A.need(np.isfinite(lower).all() and np.isfinite(upper).all() and (lower<=upper).all(),
               'Ordered finite input endpoints required')
        with np.errstate(all='ignore'):
            lo=np.exp(lower);hi=np.exp(upper)
        # Unsigned output bits are numerical order on the admitted positive carrier.
        # int64 avoids wraparound at +0. Both endpoint arrays are native evaluations.
        d=self.contract['displacement']
        blo=np.maximum(0,lo.view('u4').astype('i8')-d).astype('u4')
        bhi=np.minimum(0x7f800000,hi.view('u4').astype('i8')+d).astype('u4')
        fixed=lower==upper
        blo=np.where(fixed,lo.view('u4'),blo).astype('u4')
        bhi=np.where(fixed,hi.view('u4'),bhi).astype('u4')
        return blo.view('f4'),bhi.view('f4')

    def sigmoid_array(self,lower,upper):
        elo,ehi=self.exp_array(np.negative(upper),np.negative(lower))
        one=np.float32(1)
        # Same separate native operations as spatial_program. IEEE correctly
        # rounded positive addition is monotone and reciprocal is antitone.
        with np.errstate(all='ignore'):
            lo=np.divide(one,np.add(one,ehi,dtype='f4'),dtype='f4')
            hi=np.divide(one,np.add(one,elo,dtype='f4'),dtype='f4')
        A.need(np.isfinite(lo).all() and np.isfinite(hi).all() and (lo<=hi).all(),'Invalid composed sigmoid interval')
        return lo,hi

    def interval(self,lower,upper,*,function='exp',observation='native-numerical-inclusion'):
        A.need(observation=='native-numerical-inclusion','No decision or future claim from a scalar bound')
        A.need(function in ('exp','sigmoid'),'Unsupported native response')
        lower,upper=A.number(lower),A.number(upper);A.need(lower<=upper,'Reversed input interval')
        left=R.least_native('binary32',lower)['candidate']
        minus_right=R.least_native('binary32',-upper)['candidate']
        base=dict(law=LAW,function=function,contract=self.contract['id'],requested=[str(lower),str(upper)],
            observation=observation,zero_sign_merged=True,attained_extrema_claim=False,
            original_source_membership=False,decision_guarantee=False,future_guarantee=False)
        if left is None or minus_right is None or Q(left['value'])>-Q(minus_right['value']):
            result=dict(base,status='EMPTY',native_inputs=None,output=None)
        else:
            lo=np.array([left['bits']],dtype='u4').view('f4')
            # Numerical zero sign does not change either admitted response.
            right=minus_right['bits']^0x80000000
            hi=np.array([right],dtype='u4').view('f4')
            a,b=(self.exp_array if function=='exp' else self.sigmoid_array)(lo,hi)
            def value(bits):
                return '+infinity' if bits==0x7f800000 else str(R.decoded('binary32',bits)['value'])
            ab,bb=int(a.view('u4')[0]),int(b.view('u4')[0])
            result=dict(base,status='INCLUDED',native_inputs=[left['bits'],right],
                output=dict(lower_bits=ab,upper_bits=bb,lower=value(ab),upper=value(bb)),
                slack=dict(native_order_bins=0 if lo[0]==hi[0] else self.contract['displacement'],
                    scope='global output-order displacement, then exact native endpoint composition; not attained per-interval loss',
                    inter_argument_dependency='not represented by this scalar interval; caller must retain it'))
        result['id']='native-response-interval-'+A.digest(result);return result

    def verify(self,record):
        A.need(type(record)is dict and record.get('law')==LAW,'Complete native interval record required')
        expected=self.interval(*record['requested'],function=record['function'],observation=record['observation'])
        A.need(record==expected,'Changed native interval, endpoint, contract or scope')
        return True

    def affine_cover(self,lower,upper,*,parts=16):
        """Exact affine identity plus a uniform native-sigmoid remainder.

        Parts are a proof cover, not an altered response or fitted observations.
        The returned slope/intercept are exact rational constants. The argument
        is the actual finite native source argument, not an independent ideal
        replacement; any source-affine/native contact stays with that binding.
        """
        A.need(type(parts)is int and 1<=parts<=256,'Bounded explicit proof partition required')
        whole=self.interval(lower,upper,function='sigmoid')
        A.need(whole['status']=='INCLUDED','No admitted argument in requested interval')
        lb,ub=whole['native_inputs']
        lo=R.decoded('binary32',lb)['value'];hi=R.decoded('binary32',ub)['value']
        left=self.interval(str(lo),str(lo),function='sigmoid')
        right=self.interval(str(hi),str(hi),function='sigmoid')
        fl=Q(left['output']['lower']);fr=Q(right['output']['lower'])
        slope=(fr-fl)/(hi-lo) if lo!=hi else Q(0);intercept=fl-slope*lo
        segments=[];residual_lower=residual_upper=None
        for i in range(parts if lo!=hi else 1):
            a=lo+(hi-lo)*Q(i,parts);b=lo+(hi-lo)*Q(i+1,parts)
            if lo==hi:a=b=lo
            response=self.interval(str(a),str(b),function='sigmoid')
            if response['status']=='EMPTY':
                segments.append(dict(requested=[str(a),str(b)],response=response,residual=None));continue
            x,y=[R.decoded('binary32',v)['value'] for v in response['native_inputs']]
            affine_values=[slope*x+intercept,slope*y+intercept]
            low=Q(response['output']['lower'])-max(affine_values)
            high=Q(response['output']['upper'])-min(affine_values)
            residual_lower=low if residual_lower is None else min(residual_lower,low)
            residual_upper=high if residual_upper is None else max(residual_upper,high)
            segments.append(dict(requested=[str(a),str(b)],response=response,
                affine_range=list(map(str,[min(affine_values),max(affine_values)])),residual=list(map(str,[low,high]))))
        result=dict(law=LAW+'/affine-cover',contract=self.contract['id'],requested=whole['requested'],
            native_inputs=whole['native_inputs'],slope=str(slope),intercept=str(intercept),
            residual=[str(residual_lower),str(residual_upper)],parts=parts,segments=segments,
            identity='sigmoid_native(z) = slope*z + intercept + rho(z)',
            identity_residual='0 by definition of the retained actual response remainder',
            residual_is_zero=residual_lower==residual_upper==0,
            shared_argument_required=True,source_affine_or_rounding_contacts_removed=False,
            slack='per-piece response/affine interval dependence plus global one-bin native order enclosure; extrema not claimed attained',
            native_finite_arguments_only=True,decision_guarantee=False,future_guarantee=False)
        result['id']='native-response-affine-'+A.digest(result);return result

    def verify_affine(self,record):
        A.need(type(record)is dict and record.get('law')==LAW+'/affine-cover','Complete native affine response cover required')
        A.need(record==self.affine_cover(*record['requested'],parts=record['parts']),
               'Changed response cover, exact nominee, residual or source scope')
        return True
