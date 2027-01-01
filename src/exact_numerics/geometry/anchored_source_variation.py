"""One paid reference, its centered comparison, and one-sided source directions.

Pure proof computation. No source/native primitive execution. Path admission,
curvature, native difference and future guarantees remain separate obligations.
"""
from fractions import Fraction as Q
import numpy as np
from . import common_native_field as C
try:
    from ..construct import spatial_shared_pullback as B
except ImportError:
    B = None  # type: ignore[assignment]
try:
    from ..construct import topology_recovery_graph as G
except ImportError:
    G = None  # type: ignore[assignment]
try:
    from ..construct import topology_recovery_public as U
except ImportError:
    U = None  # type: ignore[assignment]
try:
    from ..construct import spatial_program as S
except ImportError:
    S = None  # type: ignore[assignment]

LAW='source-anchored-comparison-direction/v1'


def rationals(values,shape):
    a=np.asarray(values,dtype=object).reshape(shape)
    return (np.asarray([C.qlower(Q(x)) for x in a.flat]).reshape(shape),
            np.asarray([C.qupper(Q(x)) for x in a.flat]).reshape(shape))


def times(a,b):
    out=C.times(a,b)
    zero=((a[0]==0)&(a[1]==0))|((b[0]==0)&(b[1]==0))
    return tuple(np.where(zero,0,v) for v in out)


def forward_convolution(a,weights):
    count,ci,h,w=a[0].shape;co,ci2,k,k2=weights.shape
    G.need(ci==ci2 and k==k2 and k%2==1,'Complete source stencil required')
    pad=k//2;x=tuple(np.pad(v,((0,0),(0,0),(pad,pad),(pad,pad))) for v in a)
    out=B.zero((count,co,h,w))
    for r in range(k):
        for c in range(k):
            terms=B.scale(tuple(v[:,None,:,r:r+h,c:c+w] for v in x),weights[None,:,:,r,c,None,None])
            out=B.add(out,B.sum_axis(terms,2))
    return out


def response_direction(anchor,incoming):
    # The zero branch is the exact one-sided directional law, not a fixed mask.
    return tuple(np.where(anchor>0,v,np.where(anchor<0,0,np.maximum(v,0))) for v in incoming)


def curve(constants,z,native):
    z=Q(z);native=Q(native);c=constants
    G.need(-8<=z<=8,'Anchor outside the inherited rational chart')
    index_value=-c['a']*z;low=index_value.numerator//index_value.denominator
    fraction=index_value-low
    G.need(fraction!=Q(1,2),'Anchor range tie needs a directional branch contract')
    k=low+int(fraction>Q(1,2));G.need(-12<=k<=12,'Unsupported range index')
    r=-z+k*(c['c1']+c['c2'])
    def horner(names):
        v,d,dd=c[names[0]],Q(0),Q(0)
        for name in names[1:]:v,d,dd=v*r+c[name],d*r-v,dd*r-2*d
        return v,d,dd
    pv,pd,pdd=horner(['p5','p4','p3','p2','p1','p0'])
    n,nd,ndd=horner(['q2','q1','q0']);s=Q(2)**k
    den,den_d,den_dd=n+s*pv,nd+s*pd,ndd+s*pdd
    G.need(n>0 and den>0,'Anchor rational denominator positivity missing')
    u=nd*den-n*den_d
    f=n/den;first=u/den**2
    second=((ndd*den-n*den_dd)*den-2*u*den_d)/den**3
    return dict(argument=str(z),native_value=str(native),range_index=k,
                strict_index_distance=str(Q(1,2)-abs(index_value-k)),
                denominator=str(den),rational_value=str(f),anchor_offset=str(native-f),
                first=str(first),second=str(second),native_derivative=False)


class Prepared:
    def __init__(self,graph,reference,calibration,curves,*,root):
        self.source=G.Source(graph);S.validate(graph)
        G.need(reference['source']==calibration['source']==curves['source']==self.source.identity,
               'Source/reference/calibration/rational binding differs')
        G.need(set(reference['trace'])==set(self.source.by)|set(self.source.inputs),
               'Complete authenticated reference required')
        self.ref={w:U.unpack(v) for w,v in reference['trace'].items()}
        G.need(all(np.isfinite(v).all() for v in self.ref.values()),'Finite reference required')
        G.need(root in self.source.by,'An actual source comparison boundary is required')
        self.required=set(self.source.cone([root]))
        self.nodes=[n for n in graph['nodes'] if n['id'] in self.required]
        self.parameters={k:S.array(v).reshape(v['shape']).astype('d') for k,v in graph['parameters'].items()}
        self.calibration={r['wire']:r['controls'] for r in calibration['local_accounts'] if r['kind']=='eval_batch_norm'}
        self.constants={r['name']:Q(r['value']) for r in curves['kernel_constants']}
        self.gains={};self.calibrations={};records=[]
        for n in self.nodes:
            w=n['id'];k=n['kind'];record=dict(wire=w,kind=k,operands=n['inputs'],parameters=n['parameters'],
                reference_output=reference['trace'][w]['sha256'],
                reference_operands={v:reference['trace'][v]['sha256'] for v in n['inputs']},
                law='y0+f(a)-f(a0)',native_difference='f(a_native)-f(a_R)+e_native-e0')
            if k=='eval_batch_norm':
                G.need(w in self.calibration,'Missing paid calibration divisor')
                c=n['attrs']['channels'];div=list(map(Q,self.calibration[w]['native_divisors']))
                G.need(len(div)==c and all(x>0 for x in div),'Complete positive paid divisors required')
                gain=self.parameters[n['parameters'][2]].reshape(-1)
                mul=[Q(float(g))/d for g,d in zip(gain,div)]
                old=[Q(x) for x in np.asarray(self.calibration[w]['multiplier'],object).flat]
                G.need(mul==old,'Paid native calibration multiplier differs')
                self.calibrations[w]=rationals(mul,(1,c,1,1))
                record.update(divisors=list(map(str,div)),multipliers=list(map(str,mul)),
                              affine_contact='y0-[gain/divisor*(a0-mean)+offset]')
            elif k=='sigmoid':
                rows=[curve(self.constants,Q(float(z)),Q(float(g))) for z,g in zip(self.ref[n['inputs'][0]].flat,self.ref[w].flat)]
                self.gains[w]=rows;record['curve_rows']=rows;record['law']='g0+F_k(z)-F_k0(z0)'
            elif k=='relu':
                a0=self.ref[n['inputs'][0]]
                G.need(np.array_equal(self.ref[w],np.maximum(a0,0)),'Reference positive-part identity differs')
                record['argument_signs']=dict(positive=int((a0>0).sum()),negative=int((a0<0).sum()),zero=int((a0==0).sum()))
            elif k=='broadcast_multiply':record['law']='Y0+g0*dP+P0*dg+dg*dP'
            records.append(record)
        self.comparison=dict(law=LAW,source=self.source.identity,root=root,nodes=records,
            reference_trace_digest=G.digest(reference['trace']),calibration_account=calibration['id'],
            rational_law=curves['law'],anchor_identity='exact by centered source-operation induction',
            comparison_execution_is_native=False,path_applicability_proved=False,
            native_difference_bound_proved=False,future_guarantee=False)

    def directions(self,inputs,*,progress=None):
        G.need(set(inputs)==set(self.source.inputs),'Every original port direction required')
        counts={v.shape[0] for v in inputs.values()};G.need(len(counts)==1,'Shared direction roster differs')
        count=counts.pop();fields={w:C.point(v) for w,v in inputs.items()};accounts=[]
        for w,v in inputs.items():G.need(v.shape[1:]==self.ref[w].shape and np.isfinite(v).all(),'Original direction geometry differs')
        for n in self.nodes:
            w=n['id'];kind=n['kind'];attrs=n['attrs'];args=[fields[x] for x in n['inputs']]
            p=[self.parameters[x] for x in n['parameters']];a=args[0];detail={}
            if kind=='conv2d':
                co,ci,k=[attrs[x] for x in ('out_channels','in_channels','kernel')]
                value=forward_convolution(a,p[0].reshape(co,ci,k,k))
            elif kind=='linear':
                r,c,o=[attrs[x] for x in ('rows','cols','out')]
                terms=B.scale(tuple(v.reshape(count,r,1,c) for v in a),p[0].reshape(1,1,o,c))
                value=B.sum_axis(terms,3)
            elif kind=='eval_batch_norm':value=times(a,self.calibrations[w])
            elif kind=='spatial_mean':value=times(B.sum_axis(B.reshape(a,(count,attrs['channels'],-1)),2),rationals([Q(1,attrs['rows']*attrs['cols'])],(1,1)))
            elif kind=='relu':
                anchor=self.ref[n['inputs'][0]][None];value=response_direction(anchor,a)
                mask=anchor==0
                detail=dict(anchor_zero=int(mask.sum()),directional_positive=((a[0]>0)&mask).reshape(count,-1).sum(1).tolist(),
                    directional_negative=((a[1]<0)&mask).reshape(count,-1).sum(1).tolist(),
                    zero_or_unresolved=((a[0]<=0)&(a[1]>=0)&mask).reshape(count,-1).sum(1).tolist())
            elif kind=='sigmoid':value=times(a,rationals([r['first'] for r in self.gains[w]],(1,-1)))
            elif kind=='broadcast_multiply':
                g0=self.ref[n['inputs'][1]].astype('d').reshape(1,-1,1,1)
                p0=self.ref[n['inputs'][0]].astype('d')[None]
                value=B.add(B.scale(a,g0),B.scale(B.reshape(args[1],(count,-1,1,1)),p0))
            elif kind=='broadcast_add':value=B.add(a,B.reshape(args[1],(count,-1,1,1)))
            elif kind=='add':value=B.add(a,args[1])
            elif kind=='slice':value=tuple(v.reshape(count,-1)[:,attrs['start']:attrs['start']+attrs['length']] for v in a)
            else:raise G.Refusal('Unadmitted anchored direction primitive '+kind)
            value=B.reshape(value,(count,)+tuple(n['shape']))
            G.need(all(np.isfinite(x).all() for x in value) and (value[0]<=value[1]).all(),'Unresolved directional proof arithmetic')
            fields[w]=value
            row=dict(wire=w,kind=kind,maximum_proof_width=float(np.max(value[1]-value[0])),**detail);accounts.append(row)
            if progress:progress(row)
        return fields,accounts
