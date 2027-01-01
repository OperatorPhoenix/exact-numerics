"""Pinned one-element native tanh inclusion by its32-regime FMA construction.

No native tanh evaluations, source queries, ideal tanh law or assumed native
monotonicity. Numerical boxes deliberately retain dependence loss. See N1-N7.
"""
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import ctypes as C
import hashlib,json,platform,sys
import numpy as np
from . import exact_rounding_preimage as R

LAW='native-tanh32-structural-inclusion/v1'
BINDING_SHA='26140dc8cc1ce4aab77975fcd14ff7ae97b56e56d2b6a7d44bfbb7cadc3c5d41'
MAX=0x7f7fffff
IDENTITY=Q(1,4096)
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def rational(x):
    need(type(x) is int or isinstance(x,(str,Q)),'Explicit exact rational required')
    return Q(x)
@lru_cache(maxsize=10000)
def val(bits):return R.decoded('binary32',bits)['value']

def rounded_bits(x):
    """One exact RNE numerical store; the owned cell checks the result.

    Zero sign is canonical here; operation-specific sign rules are N4.
    """
    x=Q(x);a=abs(x)
    if not a:return 0
    e=a.numerator.bit_length()-a.denominator.bit_length()
    if a<Q(2)**e:e-=1
    step=Q(2)**max(-149,e-23)
    q=a/step;n,r=divmod(q.numerator,q.denominator)
    n+=int(2*r>q.denominator or 2*r==q.denominator and n%2==1)
    result=n*step
    if result==0:bits=0
    elif result<Q(2)**-126:bits=int(result/Q(2)**-149)
    else:
        e=result.numerator.bit_length()-result.denominator.bit_length()
        if result<Q(2)**e:e-=1
        need(e<=127,'Rounding overflow outside structural proof')
        bits=((e+127)<<23)+int(result/(Q(2)**(e-23)))-(1<<23)
    if x<0:bits|=0x80000000
    cell=R.cell('binary32',bits)
    l,h=Q(cell['lower']),Q(cell['upper'])
    need((l<x or l==x and cell['lower_closed']) and
         (x<h or x==h and cell['upper_closed']),'RNE result escaped owned cell')
    return bits
def rn(x):return val(rounded_bits(x))

def bins():
    starts=[0]+[0x3d400000+(i<<21) for i in range(1,32)]+[MAX+1]
    return [(starts[i],starts[i+1]-1) for i in range(32)]

def subpieces(lo,hi,n=8):
    count=hi-lo+1
    return [(lo+count*j//n,lo+count*(j+1)//n-1) for j in range(n)
            if count*j//n<count*(j+1)//n]

class _Call(C.Structure):
    _fields_=[('loop',C.c_void_p),('context',C.c_void_p),('aux',C.c_void_p),
              ('api',C.c_ubyte),('nofp',C.c_ubyte)]
class _Aux(C.Structure):
    _fields_=[('free',C.c_void_p),('clone',C.c_void_p),('reserved',C.c_void_p*2),
              ('loop',C.c_void_p),('userdata',C.c_void_p),('check',C.c_int)]

class Reader:
    binding_sha = BINDING_SHA
    def __init__(self,binding_path,table_path,mxcsr_dll,*,shape=(1,),dtype='float32',strides=(4,)):
        need(shape==(1,) and dtype=='float32' and strides==(4,),
             'Requires exact contiguous source shape[1], binary32, stride4')
        data=Path(binding_path).read_bytes();need(sha(data)==self.binding_sha,'Native binding differs')
        self.binding=json.loads(data)
        tab=Path(table_path).read_bytes();need(sha(tab)==self.binding['table_sha256'],'Table differs')
        self.rows=json.loads(tab)['rows']
        core=Path(np._core._multiarray_umath.__file__)
        actual=dict(numpy=np.__version__,python=sys.version,platform=platform.platform(),
            core_sha256=sha(core.read_bytes()),
            cpu_features=sorted(k for k,v in np._core._multiarray_umath.__cpu_features__.items() if v),
            call_shape=[1],dtype='float32')
        need(actual==self.binding['source_runtime'],'Native binary/runtime/CPU identity differs')
        need({'AVX2','FMA3'}<=set(actual['cpu_features']),'Required ISA absent')
        self._resolve_dispatch(core)
        dll=Path(mxcsr_dll);need(sha(dll.read_bytes())==self.binding['mxcsr_dll_sha256'],'MXCSR reader differs')
        self.lib=C.CDLL(str(dll.resolve()));self.lib.native_exp32_mxcsr.restype=C.c_uint
        self.context()
        # Exact identity proof, not sampled comparison. Five FMAs precede final.
        identity=self._horner(0,0,0x39800000)
        need(identity['rounds'][-2]==['1','1'],'Near-zero identity premise did not close')
        self.identity_proof=identity

    def _resolve_dispatch(self,core):
        need(np.lib.introspect.opt_func_info('^tanh$')['tanh']['ff']['current']=='X86_V3',
             'Native tanh dispatch differs')
        _,cap=np.tanh._resolve_dtypes_and_context((np.dtype('f4'),np.dtype('f4')))
        np.tanh._get_strided_loop(cap,fixed_strides=(4,4))
        f=C.pythonapi.PyCapsule_GetPointer;f.restype=C.c_void_p;f.argtypes=[C.py_object,C.c_char_p]
        call=_Call.from_address(f(cap,b'numpy_1.24_ufunc_call_info'));aux=_Aux.from_address(call.aux)
        g=C.windll.kernel32.GetModuleHandleW;g.restype=C.c_void_p;g.argtypes=[C.c_wchar_p]
        base=g(str(core));need(base,'NumPy module not loaded')
        need(call.loop-base==self.binding['wrapper_rva'] and
             aux.loop-base==self.binding['native_rva'] and aux.userdata is None,
             'Selected loop/legacy binding differs')
        for s in self.binding['segments']:
            need(sha(C.string_at(base+s['rva'],s['size']))==s['sha256'],
                 'Loaded native code/table differs: '+s['name'])
        self._capsule=cap

    def context(self):
        x=int(self.lib.native_exp32_mxcsr())
        need(x&0xe040==0 and x&0x1f80==0x1f80,'Requires RNE, gradual underflow and masked hardware exceptions')
        need(np.lib.introspect.opt_func_info('^tanh$')['tanh']['ff']['current']=='X86_V3',
             'Native tanh dispatch changed')

    def _horner(self,index,lo,hi):
        b,*c=map(val,self.rows[index]);a,h=val(lo),val(hi)
        y=(rn(a-b),rn(h-b));z=(c[6],c[6]);steps=[]
        for ci in reversed(c[:6]):
            corners=[u*v+ci for u in z for v in y]
            z=(rn(min(corners)),rn(max(corners)))
            steps.append(list(map(str,z)))
        return dict(index=index,magnitude_bits=[lo,hi],center=str(b),
                    y=list(map(str,y)),rounds=steps,output=list(map(str,z)))

    def point_bits(self,bits):
        """Exact expression interpreter for controls; no native tanh call."""
        need(type(bits)is int and 0<=bits<=0xffffffff and bits&0x7fffffff<=MAX,'Finite binary32 input required')
        a=bits&0x7fffffff
        if a>=0x41200000:return (bits&0x80000000)|0x3f800000
        i=max(0,min(0x3e00000,(a&0x7fe00000)-0x3d400000))>>21
        p=self._horner(i,a,a);z=Q(p['output'][0])
        return rounded_bits(z)|(bits&0x80000000)

    def interval(self,lower,upper):
        self.context();lo,hi=map(rational,(lower,upper))
        need(-val(MAX)<=lo<=hi<=val(MAX),'Ordered finite-carrier raw interval required')
        left=R.least_native('binary32',lo)['candidate']
        right=R.least_native('binary32',-hi)['candidate']
        need(left is not None and right is not None,'Finite endpoints unavailable')
        l,h=Q(left['value']),-Q(right['value'])
        base=dict(law=LAW,requested=list(map(str,(lo,hi))),
            native_primitive_calls=0,source_image_proved=False,attained_extrema=False,
            zero_signs_retained=lo<=0<=hi,observation='native-numerical-inclusion',
            arithmetic_binding=self.binding_sha)
        if l>h:return dict(base,status='EMPTY',pieces=[],output=None,native_bit_patterns=0)
        # Both zero bit patterns exist for a numerical raw interval containing0.
        count=R.least_native('binary32',h)['candidate']['rank']-left['rank']+1+int(l<=0<=h)
        pieces=[];outs=[]
        for neg in (False,True):
            al,ah=(max(Q(0),-h),-l) if neg else (max(Q(0),l),h)
            if ah<0 or al>ah:continue
            lb=R.least_native('binary32',al)['candidate']['bits']&0x7fffffff
            hb=R.least_native('binary32',-ah)['candidate']['bits']&0x7fffffff
            for i,(bl,bh) in enumerate(bins()):
                for sl,sh in ([(bl,bh)] if i==31 else subpieces(bl,bh)):
                    a,b=max(lb,sl),min(hb,sh)
                    if a>b:continue
                    if i==31:
                        p=dict(index=i,magnitude_bits=[a,b],output=['1','1'],rule='constant-row-and-huge-select')
                    elif b<=0x39800000:
                        p=dict(index=i,magnitude_bits=[a,b],output=list(map(str,(val(a),val(b)))),rule='exact-identity')
                    else:p=self._horner(i,a,b)
                    u,v=map(Q,p['output'])
                    if neg:
                        # Sign-OR is -abs(r), including hypothetical negative r.
                        mn=0 if u<=0<=v else min(abs(u),abs(v))
                        u,v=-max(abs(u),abs(v)),-mn
                    p=dict(p,sign='negative' if neg else 'positive',signed_output=list(map(str,(u,v))))
                    pieces.append(p);outs.append((u,v))
        out=[str(min(v[0] for v in outs)),str(max(v[1] for v in outs))]
        return dict(base,status='INCLUDED',native_bit_patterns=count,output=out,pieces=pieces,
            slack='fixed8-piece per-regime interval products relax repeated-y dependence; every RN is retained',
            identity_bits_preserved=-IDENTITY<=l<=h<=IDENTITY,
            constant_output_bits=(0x3f800000 if l>=10 else 0xbf800000 if h<=-10 else None))

    def paired(self,left,right,*,raw_displacement=None):
        a=self.interval(*left);b=self.interval(*right)
        need(a['status']==b['status']=='INCLUDED','Nonempty paired raw ranges required')
        al,ah=map(Q,a['output']);bl,bh=map(Q,b['output'])
        lo,hi=bl-ah,bh-al;rule='independent-output-hulls'
        bit_equal=False
        if a['constant_output_bits'] is not None and a['constant_output_bits']==b['constant_output_bits']:
            lo=hi=Q(0);rule='same-signed-saturation';bit_equal=True
        if raw_displacement is not None:
            dl,dh=map(rational,raw_displacement);need(dl<=dh,'Ordered paired displacement required')
            # The displacement is a conditional premise, never proof by assertion.
            if a['identity_bits_preserved'] and b['identity_bits_preserved']:
                lo,hi=max(lo,dl),min(hi,dh);rule='identity-transfers-raw-displacement'
                need(lo<=hi,'Incompatible raw range/displacement premises')
        return dict(law=LAW+'/paired',left=a,right=b,delta_output=list(map(str,(lo,hi))),rule=rule,
            supplied_raw_displacement=None if raw_displacement is None else list(map(str,map(rational,raw_displacement))),
            conditional_bit_equality=bit_equal,numeric_zero_implies_zero_sign_equality=False,
            missing_premise='joint original-source raw ranges and any supplied paired displacement',
            original_family_proved=False,future_guarantee=False)
