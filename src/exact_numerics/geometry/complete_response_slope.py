"""Complete signed hinge minimum and constructive one-direction selection law.

Exact proof arithmetic. A continuous argument segment is not a source path.
All negative writes remain; no native operation or optimizer is executed.
"""
from fractions import Fraction as Q
from .signed_hinge_allocation import Function,need

LAW='complete-response-common-direction-slope-balance/v1'


def positive(v):return max(Q(0),v)


def linear_strip(costs,weights,capacities,lower,upper):
    """Exact box/one-resource minimum, via the affine allocation specialization."""
    costs,weights,capacities=[tuple(map(Q,v)) for v in (costs,weights,capacities)]
    need(len(costs)==len(weights)==len(capacities) and all(n>=0 for n in capacities),'Complete resource box required')
    offset=sum((f*n for f,n in zip(weights,capacities) if f<0),Q(0))
    capacity=sum((abs(f)*n for f,n in zip(weights,capacities)),Q(0))
    lo=max(Q(0),Q(lower)-offset);hi=min(capacity,Q(upper)-offset)
    need(lo<=hi,'Empty selection strip')
    base=sum((w*n for w,f,n in zip(costs,weights,capacities) if f<0),Q(0))
    base+=sum((min(Q(0),w*n) for w,f,n in zip(costs,weights,capacities) if f==0),Q(0))
    items=sorted((w/f,abs(f)*n,j) for j,(w,f,n) in enumerate(zip(costs,weights,capacities)) if f and n)
    segments=[];at=Q(0);value=base
    for rate,cap,j in items:
        segments.append((at,at+cap,rate,value-rate*at));at+=cap;value+=rate*cap
    function=Function(tuple(segments) if segments else ((Q(0),Q(0),Q(0),base),))
    knots={lo,hi}|{v for s in function.segments for v in s[:2] if lo<=v<=hi}
    total=min(knots,key=lambda v:(function.value(v),v));minimum=function.value(total)
    x=[Q(0)]*len(costs);remaining=total
    for rate,cap,j in items:x[j]=min(cap,remaining);remaining-=x[j]
    need(remaining==0,'Resource allocation incomplete')
    beta=[xj/f if f>0 else n-xj/(-f) if f<0 else n if w<0 else Q(0)
          for xj,w,f,n in zip(x,costs,weights,capacities)]
    need(all(0<=b<=n for b,n in zip(beta,capacities)),'Selection capacity violated')
    resource=sum((f*b for f,b in zip(weights,beta)),Q(0))
    need(Q(lower)<=resource<=Q(upper),'Selection witness left its strip')
    need(sum((w*b for w,b in zip(costs,beta)),Q(0))==minimum,'Exact attainment mismatch')
    return dict(minimum=minimum,beta=beta,resource=resource,resource_function=function,
                transformed_offset=offset,zero_resource_terms=sum(f==0 for f in weights),
                source_attainment_claim=False)


def prepare(coefficients,left,right,bias=0,contact_left=0,contact_right=0):
    c,a,z=[tuple(map(Q,v)) for v in (coefficients,left,right)]
    need(len(c)==len(a)==len(z) and c,'Complete shared argument vectors required')
    bias,e0,eend=map(Q,(bias,contact_left,contact_right));e1=eend-e0
    d=tuple(y-x for x,y in zip(a,z));pi=[i for i,w in enumerate(c) if w>0];ni=[i for i,w in enumerate(c) if w<0]
    p=[c[i] for i in pi];n=[-c[i] for i in ni];f=[d[i] for i in ni]
    roots=sorted({-a[i]/d[i] for i in pi if d[i] and 0<-a[i]/d[i]<1})
    allroots=sorted({-a[i]/d[i] for i in range(len(c)) if c[i] and d[i] and 0<-a[i]/d[i]<1})
    def value(t):return bias+e0+t*e1+sum((w*positive(x+t*y) for w,x,y in zip(c,a,d)),Q(0))
    candidates=[(t,value(t)) for t in [Q(0),*roots,Q(1)]]
    gamma=min(v for _,v in candidates)
    need(gamma==min(value(t) for t in [Q(0),*allroots,Q(1)]),'Positive-root minimum differs from complete partition')
    qlo=sum((min(Q(0),fj*nj) for fj,nj in zip(f,n)),Q(0));qhi=sum((max(Q(0),fj*nj) for fj,nj in zip(f,n)),Q(0))
    def at(t,side):
        return [w if a[i]+t*d[i]>0 or a[i]+t*d[i]==0 and side*d[i]>0 else Q(0) for i,w in zip(pi,p)]
    initial=at(Q(0),1);slope=sum((v*d[i] for i,v in zip(pi,initial)),Q(0));strips=[]
    def emit(lo,hi,aa,vv,anchor,side,jump=Q(0)):
        lo,hi=max(qlo,lo),min(qhi,hi)
        if lo>hi:return
        for aa_i,v_i,cap in zip(aa,vv,p):
            need(0<=min(aa_i+v_i*lo,aa_i+v_i*hi) and max(aa_i+v_i*lo,aa_i+v_i*hi)<=cap,'Strip capacity identity failed')
        s0=e1+sum((v*d[i] for i,v in zip(pi,aa)),Q(0));s1=sum((v*d[i] for i,v in zip(pi,vv)),Q(0))-1
        if side==0:need(s0==s1==0,'Interior slope did not balance')
        elif side==1:need(min(s0+s1*lo,s0+s1*hi)>=0,'Left endpoint support slope failed')
        else:need(max(s0+s1*lo,s0+s1*hi)<=0,'Right endpoint support slope failed')
        ts=[a[i]+anchor*d[i] for i in pi]
        need(sum((v*t for v,t in zip(vv,ts)),Q(0))==0,'Selection changes nonzero reference response')
        need(sum((v*t for v,t in zip(aa,ts)),Q(0))==sum((w*positive(t) for w,t in zip(p,ts)),Q(0)),'Selection is not maximizing at anchor')
        strips.append(dict(lower=lo,upper=hi,a=aa,v=vv,anchor=anchor,side=side,jump=jump,
                           capacity_and_slope_identities=True))
    emit(qlo,slope+e1,initial,[Q(0)]*len(p),Q(0),1)
    for root in roots:
        tied=[j for j,i in enumerate(pi) if a[i]+root*d[i]==0]
        jump=sum((p[j]*abs(d[pi[j]]) for j in tied),Q(0));need(jump>0,'Missing positive slope jump')
        aa=[];vv=[]
        for j,i in enumerate(pi):
            t=a[i]+root*d[i]
            if t:aa.append(p[j] if t>0 else Q(0));vv.append(Q(0))
            elif d[i]>0:vv.append(p[j]/jump);aa.append(-p[j]*(e1+slope)/jump)
            elif d[i]<0:vv.append(-p[j]/jump);aa.append(p[j]+p[j]*(e1+slope)/jump)
            else:aa.append(Q(0));vv.append(Q(0))
        emit(slope+e1,slope+jump+e1,aa,vv,root,0,jump);slope+=jump
    emit(slope+e1,qhi,at(Q(1),-1),[Q(0)]*len(p),Q(1),-1)
    need(strips and strips[0]['lower']==qlo and strips[-1]['upper']==qhi,'Incomplete selection range')
    need(all(x['upper']>=y['lower'] for x,y in zip(strips,strips[1:])),'Selection strip gap')
    return dict(law=LAW,coefficients=c,left=a,right=z,delta=d,bias=bias,contact_left=e0,contact_delta=e1,
                positive_indices=pi,negative_indices=ni,p=p,n=n,f=f,strips=strips,
                positive_roots=roots,all_roots=allroots,minimum=gamma,candidates=candidates,
                continuous_argument_family=True,original_family_membership_claim=False,
                exact_native_score_equality_claim=False,future_guarantee=False)


def lower(record,arguments,contact=0):
    """S-E on an arbitrary complete tuple; validity is not source membership."""
    need(record['law']==LAW,'Complete slope transport required')
    t=list(map(Q,arguments));contact=Q(contact)
    need(len(t)==len(record['coefficients']),'Missing response arguments')
    positive_args=[t[i] for i in record['positive_indices']]
    negative_args=[t[i] for i in record['negative_indices']];bounds=[]
    for strip in record['strips']:
        base=record['bias']+contact+sum((a*x for a,x in zip(strip['a'],positive_args)),Q(0))
        factor=sum((v*x for v,x in zip(strip['v'],positive_args)),Q(0))
        costs=[f*factor-u for f,u in zip(record['f'],negative_args)]
        allocation=linear_strip(costs,record['f'],record['n'],strip['lower'],strip['upper'])
        bounds.append(base+allocation['minimum'])
    bound=min(bounds)
    complete=record['bias']+contact+sum((c*positive(x) for c,x in zip(record['coefficients'],t)),Q(0))
    need(bound<=complete,'Transport lower exceeds complete signed response')
    return dict(lower=bound,complete=complete,strip_bounds=bounds)


def ordered_region(record):
    """S6: explicit sufficient rows on one declared negative-priority cell."""
    need(record['law']==LAW,'Complete slope transport required')
    pi,ni=record['positive_indices'],record['negative_indices']
    f,n=record['f'],record['n'];u=[record['left'][i] for i in ni]
    order=sorted((j for j,x in enumerate(f) if x),key=lambda j:(-u[j]/f[j],j))
    guards=[]
    for j,k in zip(order,order[1:]):
        guards.append(dict(coefficients={ni[j]:1/f[j],ni[k]:-1/f[k]},bias=Q(0),
                           reason='same negative-response priority order',strict=False))
    zero_beta={}
    for j,x in enumerate(f):
        if x:continue
        zero_beta[j]=n[j] if u[j]>0 else Q(0)
        guards.append(dict(coefficients={ni[j]:Q(1) if u[j]>0 else Q(-1)},bias=Q(0),
                           reason='zero-resource response sign',strict=False))
    qmin=sum((x*y for x,y in zip(f,n) if x<0),Q(0));qmax=qmin+sum((abs(x)*y for x,y in zip(f,n)),Q(0))
    knots={qmin,qmax};at=qmin
    for j in order:at+=abs(f[j])*n[j];knots.add(at)
    for strip in record['strips']:knots.update((strip['lower'],strip['upper']))
    rows=[]
    for q in sorted(knots):
        matches=[s for s in record['strips'] if s['lower']<=q<=s['upper']]
        need(matches,'Resource breakpoint has no selection strip')
        alpha=[a+q*v for a,v in zip(matches[0]['a'],matches[0]['v'])]
        need(all(alpha==[a+q*v for a,v in zip(s['a'],s['v'])] for s in matches),'Discontinuous source-selection map')
        beta=[Q(0)]*len(n);remaining=q-qmin
        for j in order:
            x=min(abs(f[j])*n[j],remaining);remaining-=x
            beta[j]=x/f[j] if f[j]>0 else n[j]-x/(-f[j])
        for j,value in zero_beta.items():beta[j]=value
        need(remaining==0 and sum((x*y for x,y in zip(f,beta)),Q(0))==q,'Priority allocation lost its total')
        need(all(0<=x<=y for x,y in zip(alpha,record['p'])) and all(0<=x<=y for x,y in zip(beta,n)),'Selection capacity lost')
        coefficients={i:a for i,a in zip(pi,alpha) if a}
        coefficients.update({i:-b for i,b in zip(ni,beta) if b})
        rows.append(dict(coefficients=coefficients,bias=record['bias'],contact_coefficient=Q(1),
                         resource=q,alpha=alpha,beta=beta))
    # Every priority/sign guard is constant along the whole defining segment.
    for g in guards:
        need(sum((v*record['delta'][i] for i,v in g['coefficients'].items()),Q(0))==0,'Reference priority changed along its segment')
        need(sum((v*record['left'][i] for i,v in g['coefficients'].items()),Q(0))>=0,'Reference violates its own priority guard')
    return dict(law=LAW+'/ordered-source-region',guards=guards,rows=rows,
                negative_priority=order,source_original_applicability_proved=False,
                exact_conditional_head_lower=True,source_state_quotient=False,future_guarantee=False)


def region_lower(record,region,arguments,contact=0):
    need(region['law']==LAW+'/ordered-source-region','Complete priority region required')
    t=list(map(Q,arguments));contact=Q(contact)
    need(len(t)==len(record['coefficients']),'Missing complete arguments')
    for g in region['guards']:
        need(g['bias']+sum((v*t[i] for i,v in g['coefficients'].items()),Q(0))>=0,
             'Supplied tuple leaves the negative-priority/sign guard')
    values=[r['bias']+contact+sum((v*t[i] for i,v in r['coefficients'].items()),Q(0)) for r in region['rows']]
    return dict(lower=min(values),row_values=values)
