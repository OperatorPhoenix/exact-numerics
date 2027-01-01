"""Incremental evidence storage for unchanged PB source proof arithmetic.

The two parent modules remain byte-unchanged. Copied method bodies differ only
at bank construction and evidence emission; constructed readback checks restore
the complete original accounts. A sink failure cannot return a certificate.
"""
from dataclasses import asdict
from fractions import Fraction as Q
import numpy as np
from . import common_parameter_correction as C, continuous_source_carrier as F
from . import common_parameter_field as B, common_parameter_source as S
from .common_parameter_field import field_bands, product_range, rational, record
from . import joint_gate_source as J, source_affine_block as A, producer_native_rows as R
try:
    from ..construct import spatial_shared_pullback as P
except ImportError:
    P = None  # type: ignore[assignment]
from .joint_gate_source import sum_last, spatial_contract

LAW = S.LAW
FIELD_LAW = B.LAW
FIELD_PARENT_SHA256 = 'df8914ae53833f0a072a492d37cc09fd5d9dbf5be8c2ebbfc407073ad219d139'
SOURCE_PARENT_SHA256 = 'fa0ad0472129fef30af6ce64ac24dadd2ae55b8ab1db0d97b57f12a8352abbfa'


class StoredBank(B.Bank):
    def __init__(self,*args,sink,support_resolver=None,**kwargs):
        super().__init__(*args,**kwargs)
        C.need(callable(sink),'Complete evidence sink required')
        self.sink=sink
        self.support_resolver=C.support if support_resolver is None else support_resolver
        C.need(callable(self.support_resolver),'Complete support resolver required')

    def finish(self, base):
        C.need(base.domain==self.domain and base.shape==(self.count,),
               'Complete common-polynomial recipient field required')
        expressions={};arrangements={};bank_records=[]
        for half in (-1,1):
            polynomials=[];labels=[];mapping={}
            for i,t in enumerate(self.terms):
                if t['guarded_zero']:continue
                lo,hi=field_bands(t['coefficients'],t['remainder'],half)
                C.need(C.extremes(C.add(hi,C.scale(lo,-1)),min(half,0),max(half,0))[0]>=0,
                       'Source lower/upper relation not proved on parameter half')
                alternatives=C.band_hinges(lo,hi,t['slope'])
                for direction,(p,hinges) in enumerate(alternatives):
                    mapping[i,direction]=(p,tuple((w,len(polynomials)+k) for k,(w,h) in enumerate(hinges)))
                    for k,(w,h) in enumerate(hinges):
                        labels.append(t['label']+'/'+str(direction)+'/'+str(k));polynomials.append(h)
            arrangement=C.prepare(polynomials,source_binding=self.source_binding,
                parameter_domain=self.domain,interval=(min(half,0),max(half,0)),
                labels=labels,max_roots=self.max_roots)
            expressions[half]=mapping;arrangements[half]=arrangement
            bank_records.append(record(asdict(arrangement)))
        prepared=self.sink(dict(kind='prepared-common-parameter-bank',law=FIELD_LAW,
            source_binding=self.source_binding,parameter_domain=self.domain,
            source_terms=record(self.terms),arrangements=bank_records,
            base=dict(coefficients=[v.tolist() for v in base.coefficients],
                remainder=[v.tolist() for v in base.remainder],dependent=base.dependent.tolist(),
                clip=None if base.clip is None else [v.tolist() for v in base.clip])))
        full_lower=[];full_upper=[];tail_lower=[];tail_upper=[];requests=[];price_contacts=[]
        old_lower=[];old_upper=[]
        for row in range(self.count):
            old_l=old_h=Q(0);delta_l=delta_h=Q(0);midpoints=[]
            for t in self.terms:
                qlo,qhi=t['prices'][row];q0=(qlo+qhi)/2;midpoints.append(q0)
                if t['guarded_zero']:continue
                l,h=product_range((qlo,qhi),t['old_correction']);old_l+=l;old_h+=h
                dl,dh=product_range((qlo-q0,qhi-q0),t['old_correction']);delta_l+=dl;delta_h+=dh
            price_contacts.append(dict(row=row,lower=str(delta_l),upper=str(delta_h)))
            rem=tuple(rational(v[row]) for v in base.remainder)
            co=tuple(tuple(rational(v[k,row]) for v in base.coefficients) for k in range(3))
            old_lower.append(old_l+rem[0]);old_upper.append(old_h+rem[1])
            bounds={'full':[], 'tail':[]}
            for half in (-1,1):
                arrangement=arrangements[half];mapping=expressions[half]
                for direction in (0,1):
                    correction=(delta_l+rem[0],Q(0),Q(0)) if direction==0 else (delta_h+rem[1],Q(0),Q(0))
                    weights=[Q(0)]*len(arrangement.polynomials)
                    for i,(t,q0) in enumerate(zip(self.terms,midpoints)):
                        if t['guarded_zero']:continue
                        which=direction if q0>=0 else 1-direction
                        p,terms=mapping[i,which]
                        correction=C.add(correction,C.scale(p,q0))
                        correction=C.add(correction,(-q0*t['bias'],Q(0),Q(0)))
                        for w,index in terms:weights[index]+=q0*w
                    polynomial=field_bands(co,(Q(0),Q(0)),half)[direction]
                    for kind in ('full','tail'):
                        p=C.add(polynomial,correction) if kind=='full' else correction
                        answer=self.support_resolver(arrangement,p,weights,source_binding=self.source_binding,parameter_domain=self.domain)
                        detail=dict(row=row,half=half,direction=('lower','upper')[direction],kind=kind,answer=answer)
                        reference=self.sink(dict(kind='complete-common-parameter-support',prepared=prepared,detail=detail))
                        requests.append(dict(row=row,half=half,direction=('lower','upper')[direction],kind=kind,
                            answer_reference=reference,lower=answer['lower'],upper=answer['upper']))
                        bounds[kind].append((direction,Q(answer[('lower','upper')[direction]])))
            fl=min(v for d,v in bounds['full'] if d==0);fu=max(v for d,v in bounds['full'] if d==1)
            tl=min(v for d,v in bounds['tail'] if d==0);tu=max(v for d,v in bounds['tail'] if d==1)
            tail_lower.append(max(tl,old_l+rem[0]));tail_upper.append(min(tu,old_h+rem[1]))
            full_lower.append(fl);full_upper.append(fu)
        def endpoints(low,high):
            pairs=[(F.rational(l)[0],F.rational(h)[1]) for l,h in zip(low,high)]
            return tuple(np.asarray([v[k] for v in pairs],np.float64) for k in (0,1))
        old=F.Field(base.coefficients,endpoints(old_lower,old_upper),base.domain,base.dependent)
        old_bounds=old.bounds()
        # Preserve the old complete bound as an independently derived meet.
        for i in range(self.count):
            full_lower[i]=max(full_lower[i],rational(old_bounds[0][i]))
            full_upper[i]=min(full_upper[i],rational(old_bounds[1][i]))
            C.need(full_lower[i]<=full_upper[i] and tail_lower[i]<=tail_upper[i],
                   'Inconsistent complete source enclosures')
        dependent=base.dependent.copy()
        for t in self.terms:
            if t['original_dependent']:
                # A guard valid in this cell does not erase original ancestry.
                dependent |= np.asarray([a!=0 or b!=0 for a,b in t['prices']],bool)
        result=F.Field(base.coefficients,endpoints(tail_lower,tail_upper),base.domain,
                       dependent,endpoints(full_lower,full_upper))
        result.bounds()
        return result,dict(law=FIELD_LAW,source_binding=self.source_binding,parameter_domain=self.domain,
            normalized_parameter_interval=['-1','1'],prepared_reference=prepared,
            requests=requests,price_discrepancies=price_contacts,
            old_tail_bounds=record(list(zip(old_lower,old_upper))),
            full_bounds=record(list(zip(full_lower,full_upper))),
            tail_bounds=record(list(zip(tail_lower,tail_upper))),
            complete_source_response_coordinates=len(self.terms),
            exact_guarded_zeros=sum(t['guarded_zero'] for t in self.terms),
            signed_root_support_requests=len(requests),reverse_source_traversals=1,
            source_authentication='enclosing source compiler duty',
            unhandled_correlation='source errors, gain remainders and coefficient widths remain declared',
            learned_source_or_native_execution=False,actual_future_guarantee=False,
            attained_support_claim=False,zero_relaxation_gap=False)


class Joint(S.Joint):
    def __init__(self,*args,support_sink,support_resolver=None,**kwargs):
        super().__init__(*args,**kwargs)
        C.need(callable(support_sink),'Complete evidence sink required')
        self.support_sink=support_sink
        self.support_resolver=support_resolver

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
        bank=StoredBank(self.b.source.identity,self.domain,count,max_roots=self.max_roots,sink=self.support_sink,support_resolver=self.support_resolver)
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
