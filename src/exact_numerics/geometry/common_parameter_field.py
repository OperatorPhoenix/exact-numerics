"""PB: bind admitted continuous fields to complete common-parameter support.

This pure proof adapter does not authenticate caller source bytes. The enclosing
source compiler supplies those bindings and complete affine/native transport.
All support uses the field's full normalized parameter interval [-1,1].
"""
from dataclasses import asdict
from fractions import Fraction as Q
import numpy as np
from . import common_parameter_correction as C, continuous_source_carrier as F

LAW = 'source-field-common-parameter-correction/v1'


def rational(value):
    C.need(np.isfinite(value), 'Finite stored source operand required')
    return Q(float(value))


def record(value):
    if isinstance(value,Q):return str(value)
    if isinstance(value,dict):return {k:record(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [record(v) for v in value]
    return value


def field_bands(coefficients, remainder, half):
    """Exact PB-2; coefficients are three complete rational intervals."""
    C.need(half in (-1,1),'Parameter coefficient-sign half required')
    C.need(len(coefficients)==3 and all(len(v)==2 and v[0]<=v[1] for v in coefficients)
           and len(remainder)==2 and remainder[0]<=remainder[1], 'Complete ordered field operands required')
    lo=[];hi=[]
    for k,pair in enumerate(coefficients):
        a,b=pair if k!=1 or half>0 else pair[::-1]
        lo.append(a);hi.append(b)
    lo[0]+=remainder[0];hi[0]+=remainder[1]
    return tuple(lo),tuple(hi)


def product_range(a,b):
    values=[x*y for x in a for y in b]
    return min(values),max(values)


class Bank:
    """One admitted source/parameter assignment with complete signed requests."""
    def __init__(self, source_binding, parameter_domain, count, *, max_roots=100000):
        C.need(isinstance(source_binding,str) and source_binding,'Source binding required')
        C.need(isinstance(parameter_domain,str) and parameter_domain,'Parameter binding required')
        C.need(type(count) is int and count>0,'Positive complete recipient count required')
        C.need(type(max_roots) is int and max_roots>=0,'Nonnegative root budget required')
        self.source_binding=source_binding;self.domain=parameter_domain
        self.count=count;self.max_roots=max_roots;self.terms=[];self.wires=set()

    def add(self, wire, argument, rule, prices, *, origin):
        C.need(wire not in self.wires,'Duplicate joined source response')
        C.need(argument.domain==self.domain,'Changed original assignment')
        C.need(isinstance(origin,dict) and origin,'Complete source argument origin required')
        shape=argument.shape;size=argument.dependent.size
        prices=tuple(np.asarray(v,np.float64) for v in prices)
        C.need(len(prices)==2 and prices[0].shape==prices[1].shape==(self.count,)+shape
               and all(np.isfinite(v).all() for v in prices) and (prices[0]<=prices[1]).all(),
               'Complete finite signed source prices required')
        pairs={k:tuple(np.broadcast_to(np.asarray(v,np.float64),shape) for v in rule[k])
               for k in ('slope','bias','remainder')}
        C.need(all(len(v)==2 and all(np.isfinite(x).all() for x in v)
                   and (v[0]<=v[1]).all() for v in pairs.values()),'Invalid response operands')
        C.need(np.array_equal(*pairs['slope']) and np.array_equal(*pairs['bias']),
               'Non-point slope/intercept needs its own discrepancy contract')
        lower,upper=argument.bounds()
        C.need(np.isfinite(lower).all() and np.isfinite(upper).all(),'Finite argument range required')
        co=[v.reshape(3,size) for v in argument.coefficients]
        rem=[v.reshape(-1) for v in argument.remainder]
        prices=[v.reshape(self.count,size) for v in prices]
        flat={k:[v.reshape(-1) for v in pair] for k,pair in pairs.items()}
        for i in range(size):
            slope,bias=rational(flat['slope'][0][i]),rational(flat['bias'][0][i])
            C.need(0<=slope<=1,'Rectification slope outside its contract')
            old=tuple(rational(v[i]) for v in flat['remainder'])
            l,h=rational(lower.flat[i]),rational(upper.flat[i])
            samples=[l,h,min(h,max(l,Q(0)))];rho=[max(Q(0),x)-slope*x-bias for x in samples]
            C.need(old[0]<=min(rho) and max(rho)<=old[1],
                   'Old correction enclosure does not cover its complete source range')
            zero=((l>=0 and slope==1) or (h<=0 and slope==0)) and bias==0
            if zero:C.need(old[0]<=0<=old[1],'Missing guarded zero correction')
            self.terms.append(dict(label=wire+'/'+str(i),wire=wire,coordinate=i,origin=origin,
                coefficients=tuple(tuple(rational(v[k,i]) for v in co) for k in range(3)),
                remainder=tuple(rational(v[i]) for v in rem),slope=slope,bias=bias,
                source_range=(l,h),old_correction=old,guarded_zero=zero,
                original_dependent=bool(argument.dependent.flat[i]),
                clip_retained_as_source_range=argument.clip is not None,
                prices=tuple(tuple(rational(v[j,i]) for v in prices) for j in range(self.count))))
        self.wires.add(wire)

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
                        answer=C.support(arrangement,p,weights,source_binding=self.source_binding,parameter_domain=self.domain)
                        requests.append(dict(row=row,half=half,direction=('lower','upper')[direction],kind=kind,answer=answer))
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
        return result,dict(law=LAW,source_binding=self.source_binding,parameter_domain=self.domain,
            normalized_parameter_interval=['-1','1'],source_terms=record(self.terms),
            arrangements=bank_records,requests=requests,price_discrepancies=price_contacts,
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
