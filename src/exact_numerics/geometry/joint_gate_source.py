"""JG: complete shared affine/native/nonlinear source-recipient support.

Pure outward proof arithmetic. Native gain and its spatial delivery are fused
as one exact account; their complete signed corrections keep a common source.
"""
from fractions import Fraction as Q
import numpy as np
from . import continuous_source_carrier as F, source_affine_block as A
from . import producer_native_rows as R
try:
    from ..construct import spatial_shared_pullback as P
except ImportError:
    P = None  # type: ignore[assignment]

LAW = 'joint-native-gain-content-source-support/v1'


def rational_field(value, shape, domain):
    pair=tuple(np.broadcast_to(v,shape) for v in value)
    return F.Field(tuple(np.stack([v,np.zeros_like(v),np.zeros_like(v)]) for v in pair),
                   F.point(np.zeros(shape)),domain,np.zeros(shape,bool))


def sum_last(field):
    return F.Field(P.sum_axis(field.coefficients,-1),P.sum_axis(field.remainder,-1),
                   field.domain,field.dependent.any(axis=-1))


def spatial_contract(lam, field):
    """Complete signed spatial contraction, retaining channel and original."""
    count,channels=lam[0].shape[:2];width=int(np.prod(field.shape[1:]))
    weights=tuple(v.reshape(count,channels,width) for v in lam)
    coefficients=tuple(v.reshape(3,channels,width) for v in field.coefficients)
    cp=P.sum_axis(F.mul(tuple(v[:,None] for v in coefficients),tuple(v[None] for v in weights)),-1)
    rem=P.sum_axis(F.mul(tuple(v.reshape(1,channels,width) for v in field.remainder),weights),-1)
    dep=((weights[0]!=0)|(weights[1]!=0))&field.dependent.reshape(1,channels,width)
    return F.Field(cp,rem,field.domain,dep.any(axis=-1))


def response_parts(x):
    y,r=F.positive(x);lo,hi=x.bounds();cross=(lo<0)&(hi>0)
    slope=np.divide(hi,hi-lo,out=np.zeros_like(hi),where=cross)
    slope=np.where(lo>=0,1.0,slope);bias=np.where(cross,-slope*lo,0.0)
    # The inherited generic enclosure spends storage width on identities.
    # Fixed source signs instead prove an exactly zero correction.
    r=tuple(np.where(cross,v,0.0) for v in r)
    exact=F.plus(F.scale(x,F.point(slope)),F.constant(bias,x.domain))
    y=F.with_remainder(exact,r,clip=(np.maximum(lo,0),np.maximum(hi,0)))
    y.dependent=x.dependent.copy()
    return y,dict(slope=F.point(slope),bias=F.point(bias),remainder=r,crossing=int(cross.sum()))


def gain_parts(x, reader):
    """Reuse NR's complete rational range cover; expose its affine account."""
    lo,hi=x.bounds();R.need((lo>=-8).all() and (hi<=8).all(),'Actual native gain argument chart not proved')
    slopes=[];biases=[];lower=[];upper=[];covers=[]
    for l,h in zip(lo.flat,hi.flat):
        l,h=Q(float(l)),Q(float(h))
        slope=(F._curve(reader,h)-F._curve(reader,l))/(h-l) if l!=h else Q(0)
        intercept=F._curve(reader,l)-slope*l;pieces=[];a=reader.constants['a']
        for k in range(-12,13):
            xl=max(-h,(Q(k)-Q(1,2))/a);xu=min(-l,(Q(k)+Q(1,2))/a)
            if xl<=xu:pieces.append(reader.cell(xl,xu,k,slope,intercept))
        cover=sorted((Q(p['x'][0]),Q(p['x'][1])) for p in pieces)
        R.need(cover and cover[0][0]==-h and cover[-1][1]==-l and
               all(a[1]>=b[0] for a,b in zip(cover,cover[1:])),'Incomplete native range-index cover')
        low=min(Q(p['remainder'][0]) for p in pieces);high=max(Q(p['remainder'][1]) for p in pieces)
        shift=(low+high)/2;intercept+=shift;low-=shift;high-=shift
        slopes.append(slope);biases.append(intercept);lower.append(F.rational(low)[0]);upper.append(F.rational(high)[1])
        covers.append(dict(argument=[str(l),str(h)],slope=str(slope),intercept=str(intercept),
                           residual=[str(low),str(high)],center_shift=str(shift),cells=pieces))
    s=tuple(v.reshape(x.shape) for v in A.rational_array(slopes))
    b=tuple(v.reshape(x.shape) for v in A.rational_array(biases))
    rem=np.asarray(lower).reshape(x.shape),np.asarray(upper).reshape(x.shape)
    y=F.with_remainder(F.plus(F.scale(x,s),rational_field(b,x.shape,x.domain)),rem,
                       clip=(np.zeros(x.shape),np.ones(x.shape)))
    return y,dict(slope=s,bias=b,remainder=rem,covers=covers,
                   range_cells=sum(len(v['cells']) for v in covers),native_range_meet=[0,1])


class Joint:
    """Lazy complete affine account and source-bound nonlinear corrections."""
    def __init__(self,binding,fields,rules,contacts,*,domain,controller=None):
        self.b,self.fields,self.rules,self.contacts=binding,fields,rules,contacts
        self.domain,self.controller=domain,controller
        self.order=[n['id'] for n in binding.graph['nodes']]+list(getattr(binding,'proof_nodes',{}))
        for node in binding.graph['nodes']:
            if node['kind']=='sigmoid':
                users=[n for n in binding.graph['nodes'] if node['id'] in n['inputs']]
                R.need(len(users)==1 and users[0]['kind']=='broadcast_multiply'
                       and users[0]['inputs'][1]==node['id'],'Unjoined native gain recipient')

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
                rem=P.dot(lam,tuple(v[None] for v in rule['remainder']))
                extra_field(wire,F.interval(rem,self.domain),'proof-witness-positive-response')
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
                rem=P.dot(lam,tuple(v[None] for v in rule['remainder']))
                extra_field(wire,F.interval(rem,self.domain),'positive-response')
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
        return result,dict(law=LAW,complete_signed_source=True,corrections=accounts,inlet=inlet,
            source_native_executions=0,attained_support_claim=False,zero_relaxation_gap=False)
