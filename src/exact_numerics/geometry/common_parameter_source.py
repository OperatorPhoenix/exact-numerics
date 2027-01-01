"""PB/JG: versioned complete source support with common-parameter corrections.

The accepted JG module is unchanged. This companion mechanically retains its
contract body except response collection and the final common support. Native,
affine, gain/content and inlet rules are reused; unchanged branches are checked
structurally before any source assessment. No source/native executor is called.
"""
from fractions import Fraction as Q
import numpy as np
from . import joint_gate_source as J, continuous_source_carrier as F
from . import source_affine_block as A, producer_native_rows as R
try:
    from ..construct import spatial_shared_pullback as P
except ImportError:
    P = None  # type: ignore[assignment]
from .common_parameter_field import Bank
from .joint_gate_source import sum_last, spatial_contract

LAW = 'joint-source-common-parameter-correction-support/v1'
PARENT_MODULE_SHA256 = '40192284c6a40ceb11894afebe2d138a84c364c8faaf3551689868b7d59056c6'
PARENT_CONTRACT_AST_SHA256 = '18a1b94b7b2c6d1bf404a0254aaea32e6372da22b9441c3155f5dfbc1b30eb86'


class Joint(J.Joint):
    def __init__(self,*args,max_roots=100000,**kwargs):
        super().__init__(*args,**kwargs)
        self.max_roots=max_roots

    def contract(self,requests):
        pending={};count=None
        for wire,value in requests.items():
            R.need(wire in self.fields,'Missing source supplier')
            desc=self.b.source.by.get(wire,getattr(self.b,'proof_nodes',{}).get(wire))
            R.need(desc is not None and desc['kind']!='sigmoid',
                   'Direct gain observation requires a joined external-recipient account')
            value=tuple(np.asarray(v,float) for v in value)
            R.need(len(value)==2 and value[0].shape==value[1].shape and value[0].shape[1:]==self.fields[wire].shape
                   and np.isfinite(value[0]).all() and np.isfinite(value[1]).all() and (value[0]<=value[1]).all(),
                   'Complete finite signed source consumer required')
            if count is None:count=len(value[0])
            R.need(count==len(value[0]) and count>0,'Inconsistent consumer batch')
            R.need(self.fields[wire].domain==self.domain,'Mismatched original assignment')
            pending[wire]=value
        R.need(count is not None,'Empty complete source consumer')
        bank=Bank(self.b.source.identity,self.domain,count,max_roots=self.max_roots)
        bias=F.point(np.zeros(count));extra=F.constant(np.zeros(count),self.domain)
        native=F.point(np.zeros(count));cut=None;accounts=[]
        def join(wire,value):pending[wire]=P.add(pending[wire],value) if wire in pending else value
        def contact(wire,lam,kind='native'):
            nonlocal native
            e=self.contacts[wire];R.need(e is not None,'Missing named contact '+wire)
            price=P.dot(lam,tuple(v[None] for v in e));native=P.add(native,price)
            accounts.append(dict(wire=wire,kind=kind,lower=price[0].tolist(),upper=price[1].tolist()))
        def extra_field(wire,field,kind):
            nonlocal extra
            extra=F.plus(extra,field);l,h=field.bounds()
            accounts.append(dict(wire=wire,kind=kind,lower=l.tolist(),upper=h.tolist(),
                                 remainder_width=(field.remainder[1]-field.remainder[0]).tolist()))
        for wire in reversed(self.order):
            if wire not in pending:continue
            lam=pending.pop(wire);field=self.fields[wire]
            R.need(field.domain==self.domain,'Changed source domain in joined account')
            if wire in self.b.source.by:
                fixed=~field.dependent
                literal=tuple(np.where(fixed[None],v,0.0) for v in lam)
                bias=P.add(bias,P.dot(literal,F.point(self.b.native_left[wire][None])))
                lam=tuple(np.where(fixed[None],0.0,v) for v in lam)
            if wire=='s0063':cut=lam;continue
            if not np.any(lam[0]) and not np.any(lam[1]):continue
            n=self.b.source.by.get(wire,getattr(self.b,'proof_nodes',{}).get(wire));kind=n['kind'];parents=n['inputs'];first=parents[0] if parents else None
            rule=self.rules[wire]
            if kind=='proof_value':
                value=F.linear(field.reshape((-1,)),tuple(v.reshape(count,-1) for v in lam))
                extra_field(wire,value,'proof-coordinate-or-literal')
            elif kind=='proof_add':
                join(first,lam);join(parents[1],lam)
            elif kind=='proof_scale':join(first,F.mul(lam,tuple(v[None] for v in rule['weight'])))
            elif kind=='proof_linear':join(first,A.dense_pull(lam,rule['weight']))
            elif kind=='proof_reshape':join(first,tuple(v.reshape((count,)+self.fields[first].shape) for v in lam))
            elif kind=='proof_broadcast':
                value=P.sum_axis(tuple(v.reshape(count,-1) for v in lam),-1)
                join(first,tuple(v.reshape((count,)+self.fields[first].shape) for v in value))
            elif kind=='proof_maximum':
                bias=P.add(bias,P.dot(lam,tuple(v[None] for v in rule['bias'])))
                join(first,F.mul(lam,tuple(v[None] for v in rule['slope'])))
                join(parents[1],F.mul(lam,tuple(v[None] for v in F.sub(F.point(1),rule['slope']))))
                bank.add(wire,F.minus(self.fields[first],self.fields[parents[1]]),rule,lam,
                         origin=dict(kind=kind,parents=parents,argument='left-minus-right'))
            elif kind=='proof_select':
                shape=self.fields[first].shape;out=[np.zeros((count,int(np.prod(shape)))) for _ in (0,1)]
                for j,index in enumerate(rule['indices']):
                    val=P.add(tuple(v[:,index] for v in out),tuple(v.reshape(count,-1)[:,j] for v in lam))
                    for k in (0,1):out[k][:,index]=val[k]
                join(first,tuple(v.reshape((count,)+shape) for v in out))
            elif wire=='s0055' and self.controller is not None:
                c=self.controller
                bias=P.add(bias,P.dot(lam,tuple(v[None] for v in c['k'])))
                join('s0082',A.dense_pull(lam,c['K']))
                contact('s0037',A.dense_pull(lam,c['J']));contact(wire,lam)
            elif kind=='conv2d':
                w=self.b.parameters[n['parameters'][0]]
                if len(n['parameters'])>1:
                    b=self.b.parameters[n['parameters'][1]].reshape(-1,1,1)
                    bias=P.add(bias,P.dot(lam,F.point(np.broadcast_to(b,field.shape)[None])))
                join(first,P.convolution_adjoint(lam,w,self.fields[first].shape));contact(wire,lam)
            elif kind=='linear':
                w=self.b.parameters[n['parameters'][0]]
                if len(n['parameters'])>1:
                    b=self.b.parameters[n['parameters'][1]];bias=P.add(bias,P.dot(lam,F.point(b[None])))
                join(first,A.dense_pull(lam,F.point(w)));contact(wire,lam)
            elif kind=='eval_batch_norm':
                mu,_,g,b=[self.b.parameters[k] for k in n['parameters']];dims=(len(mu),)+(1,)*(len(field.shape)-1)
                s=[Q(float(v))/d for v,d in zip(g,self.b.divisors[wire])]
                shift=[Q(float(v))-a*Q(float(m)) for v,a,m in zip(b,s,mu)]
                s=tuple(v.reshape(dims) for v in A.rational_array(s));shift=tuple(v.reshape(dims) for v in A.rational_array(shift))
                bias=P.add(bias,P.dot(lam,tuple(np.broadcast_to(v,field.shape)[None] for v in shift)))
                join(first,F.mul(lam,tuple(v[None] for v in s)));contact(wire,lam)
            elif kind=='spatial_mean':
                shape=self.fields[first].shape;extent=int(np.prod(shape[1:]));R.need(extent==64,'Unadmitted mean extent')
                value=F.mul(tuple(v[:,:,None,None] for v in lam),F.rational(Q(1,extent)))
                join(first,tuple(np.broadcast_to(v,(count,)+shape) for v in value));contact(wire,lam)
            elif kind=='relu':
                bias=P.add(bias,P.dot(lam,tuple(v[None] for v in rule['bias'])))
                join(first,F.mul(lam,tuple(v[None] for v in rule['slope'])))
                bank.add(wire,self.fields[first],rule,lam,
                         origin=dict(kind=kind,parents=parents,argument=first))
            elif kind=='sigmoid':
                # Source incidence excludes this as a direct recipient of a
                # fused delivery. It remains supported for an explicit query.
                bias=P.add(bias,P.dot(lam,tuple(v[None] for v in rule['bias'])))
                join(first,F.mul(lam,tuple(v[None] for v in rule['slope'])))
                extra_field(wire,F.interval(P.dot(lam,tuple(v[None] for v in rule['remainder'])),self.domain),'native-gain-remainder')
            elif kind=='broadcast_multiply':
                gain=self.b.source.by[parents[1]];R.need(gain['kind']=='sigmoid','Unadmitted unfused product')
                Cwire=gain['inputs'][0];profile=self.rules[gain['id']]
                s,b=profile['slope'],profile['bias'];C0,P0=rule['C0'],rule['P0']
                g0=F.add(F.mul(s,F.point(C0)),b)
                join(first,F.mul(lam,tuple(v[None,:,None,None] for v in g0)))
                weighted=P.sum_axis(tuple(v.reshape(count,len(C0),-1)
                                         for v in F.mul(lam,F.point(P0[None]))),-1)
                join(Cwire,F.mul(weighted,tuple(v[None] for v in s)))
                bias=F.sub(bias,P.sum_axis(F.mul(weighted,tuple(v[None] for v in F.mul(s,F.point(C0)))),-1))
                proposal=self.fields[first];C=self.fields[Cwire]
                D=spatial_contract(lam,proposal)
                deltaP=F.minus(proposal,F.constant(P0,self.domain));deltaD=spatial_contract(lam,deltaP)
                deltaC=F.minus(C,F.constant(C0,self.domain)).reshape((1,len(C0))).broadcast((count,len(C0)))
                quad,tail=F.product(deltaC,deltaD)
                quad=F.scale(quad,tuple(v[None] for v in s));extra_field(wire,sum_last(quad),'joint-quadratic-correction')
                rg=F.interval(tuple(np.broadcast_to(v[None],(count,len(C0))) for v in profile['remainder']),self.domain)
                remainder,_=F.product(rg,D);extra_field(wire,sum_last(remainder),'native-gain-times-content')
                contact(wire,lam)
            elif kind in ('add','broadcast_add'):
                join(first,lam)
                if kind=='add':join(parents[1],lam)
                else:join(parents[1],P.sum_axis(tuple(v.reshape(count,len(v[0]),-1) for v in lam),-1))
                contact(wire,lam)
            elif kind=='reshape':join(first,tuple(v.reshape((count,)+self.fields[first].shape) for v in lam))
            elif kind in ('slice','gather'):
                shape=self.fields[first].shape;size=int(np.prod(shape));out=[np.zeros((count,size)) for _ in (0,1)]
                a=n['attrs'];indices=list(range(a['start'],a['start']+a['length'])) if kind=='slice' else a['indices']
                for j,index in enumerate(indices):
                    val=P.add(tuple(v[:,index] for v in out),tuple(v.reshape(count,-1)[:,j] for v in lam))
                    for k in (0,1):out[k][:,index]=val[k]
                join(first,tuple(v.reshape((count,)+shape) for v in out))
            else:raise ValueError('Unsupported joint source operation '+kind)
        R.need(not pending,'Unresolved source suppliers '+str(list(pending)))
        if cut is None:cut=F.point(np.zeros((count,32,8,8)))
        result,inlet=A.Block.inlet(self,cut,bias)
        result=F.plus(F.with_remainder(result,native),extra)
        result,common_parameter=bank.finish(result)
        for wire,price in requests.items():
            dependent=self.fields[wire].dependent.reshape(1,-1)
            present=(np.asarray(price[0]).reshape(count,-1)!=0)|(np.asarray(price[1]).reshape(count,-1)!=0)
            result.dependent |= (present & dependent).any(axis=1)
        return result,dict(law=LAW,parent_law=J.LAW,complete_signed_source=True,
            corrections=accounts,inlet=inlet,common_parameter=common_parameter,
            source_native_executions=0,attained_support_claim=False,zero_relaxation_gap=False)
