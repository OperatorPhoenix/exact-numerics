"""Exact signed hinge allocation with one retained total, R1-R7.

The minimum is over a continuous box-and-sum SURROGATE, not the source image.
Every proposal coordinate remains, including zero-cost mass suppliers. No
native evaluator, optimizer or convexification is used. Complexity refusal is
explicit and supplies no partial optimum.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from . import collective_revision_guard as Guard

LAW='complete-signed-hinge-common-total/v1'


def need(ok,message):
    if not ok:raise ValueError(message)


@dataclass(frozen=True)
class Function:
    # Complete contiguous closed intervals with affine slopes and offsets.
    segments:tuple

    def __post_init__(self):
        need(bool(self.segments),'Empty allocation function')
        previous=None
        for row in self.segments:
            need(len(row)==4 and all(isinstance(v,Q) for v in row),'Exact rational segment required')
            lo,hi,m,b=row;need(lo<=hi,'Reversed segment')
            if previous is not None:
                pl,pu,pm,pb=previous
                need(lo==pu and pm*lo+pb==m*lo+b and hi>lo,'Discontinuous or overlapping allocation segments')
            previous=row
        need(len(self.segments)==1 or all(row[0]<row[1] for row in self.segments),'Isolated point inside interval')

    @property
    def lower(self):return self.segments[0][0]
    @property
    def upper(self):return self.segments[-1][1]

    def value(self,total):
        total=Q(total);need(self.lower<=total<=self.upper,'Requested total outside complete proposal sum domain')
        return next(m*total+b for lo,hi,m,b in self.segments if lo<=total<=hi)


def hinge(coefficient,intercept,gain,lower,upper):
    c,k,g,lo,hi=map(Q,(coefficient,intercept,gain,lower,upper));need(lo<=hi,'Reversed proposal interval')
    if lo==hi:return Function(((lo,hi,Q(0),c*max(Q(0),k+g*lo)),))
    cuts=[lo,hi]
    if g and lo<-k/g<hi:cuts.append(-k/g)
    cuts=sorted(cuts);rows=[]
    for a,b in zip(cuts,cuts[1:]):
        m,o=(c*g,c*k) if k+g*(a+b)/2>0 else (Q(0),Q(0))
        rows.append((a,b,m,o))
    return Function(tuple(rows))


def _merge(rows):
    out=[]
    for row in rows:
        if out and out[-1][1]==row[0] and out[-1][2:]==row[2:]:out[-1]=(out[-1][0],row[1],*row[2:])
        else:out.append(row)
    return Function(tuple(out))


def _envelope(candidates,*,budget):
    need(len(candidates)<=budget,'Exact allocation candidate budget exhausted; no complete minimum returned')
    knots={v for row in candidates for v in row[:2]}
    for i,(a,b,m,c) in enumerate(candidates):
        for d,e,n,f in candidates[i+1:]:
            lo,hi=max(a,d),min(b,e)
            if m!=n and lo<hi:
                t=(f-c)/(m-n)
                if lo<t<hi:knots.add(t)
    need(len(knots)<=budget*budget,'Exact intersection budget exhausted')
    knots=sorted(knots);rows=[]
    for lo,hi in zip(knots,knots[1:]):
        mid=(lo+hi)/2;available=[r for r in candidates if r[0]<=mid<=r[1]]
        need(bool(available),'Gap in complete allocation domain')
        chosen=min(available,key=lambda r:(r[2]*mid+r[3],r))
        m,b=chosen[2:]
        for point in (lo,hi):
            endpoint=min(r[2]*point+r[3] for r in candidates if r[0]<=point<=r[1])
            need(m*point+b==endpoint,'Lower-envelope boundary mismatch')
        rows.append((lo,hi,m,b))
    need(bool(rows),'Nonpoint convolution unexpectedly empty')
    return _merge(rows)


def convolve(left,right,*,budget=512):
    need(isinstance(budget,int) and budget>0,'Positive exact-allocation budget required')
    if left.lower==left.upper:
        shift=left.lower;offset=left.value(shift)
        return Function(tuple((a+shift,b+shift,m,c+offset-m*shift) for a,b,m,c in right.segments))
    if right.lower==right.upper:return convolve(right,left,budget=budget)
    need(2*len(left.segments)*len(right.segments)<=budget,'Exact segment-pair budget exhausted; no complete minimum returned')
    candidates=[]
    for a,b,alpha,beta in left.segments:
        for c,d,gamma,delta in right.segments:
            lower,upper=a+c,b+d
            pivot=a+d if alpha>=gamma else b+c
            if alpha>=gamma:
                pair=[(lower,pivot,gamma,beta+delta+(alpha-gamma)*a),
                      (pivot,upper,alpha,beta+delta-(alpha-gamma)*d)]
            else:
                pair=[(lower,pivot,alpha,beta+delta-(alpha-gamma)*c),
                      (pivot,upper,gamma,beta+delta+(alpha-gamma)*b)]
            candidates.extend(row for row in pair if row[0]<row[1])
    return _envelope(candidates,budget=budget)


def build(functions,*,budget=512):
    functions=tuple(functions);need(bool(functions),'Complete proposal-coordinate list required')
    layers=[Function(((Q(0),Q(0),Q(0),Q(0)),))]
    for function in functions:layers.append(convolve(layers[-1],function,budget=budget))
    return layers


def attain(functions,layers,total):
    need(len(layers)==len(functions)+1,'Complete allocation recursion required')
    total=Q(total);minimum=layers[-1].value(total);remaining=total;values=[]
    for j in reversed(range(len(functions))):
        target=layers[j+1].value(remaining);selected=None
        for a,b,alpha,beta in layers[j].segments:
            for c,d,gamma,delta in functions[j].segments:
                lo,hi=max(a,remaining-d),min(b,remaining-c)
                if lo>hi:continue
                x=lo if alpha>=gamma else hi;y=remaining-x
                if alpha*x+beta+gamma*y+delta==target:selected=(x,y);break
            if selected is not None:break
        need(selected is not None,'No exact attaining segment pair')
        remaining,y=selected;values.append(y)
    values.reverse();need(remaining==0 and sum(values,Q(0))==total,'Attainment lost common total')
    actual=sum((f.value(x) for f,x in zip(functions,values)),Q(0))
    need(actual==minimum,'Complete signed attainment differs')
    return dict(minimum=minimum,proposals=values,source_attainment_claim=False)


def allocate(coefficients,intercepts,gain,lower,upper,total,*,budget=512):
    vectors=[tuple(map(Q,v)) for v in (coefficients,intercepts,lower,upper)]
    need(len({len(v) for v in vectors})==1 and bool(vectors[0]),'Every proposal role and zero-consumer supplier required')
    functions=[hinge(c,k,gain,l,u) for c,k,l,u in zip(*vectors)]
    layers=build(functions,budget=budget);witness=attain(functions,layers,total)
    return dict(law=LAW,function=layers[-1],layer_sizes=[len(f.segments) for f in layers],
                coordinates=len(functions),**witness)


def from_component(error,consumer,skips,shift,hidden,gain,lower,upper,total,*,budget=512):
    q,x=tuple(map(Q,consumer)),tuple(map(Q,skips));need(len(q)==len(x),'Complete residual/consumer binding required')
    c=[];k=[]
    for weight,skip in zip(q,x):
        row=Guard.interval(error,skip,0,shift,hidden);sign=1 if weight>=0 else -1
        c.append(weight/(1+sign*error['absolute_joined']));k.append(skip+Q(shift)-sign*row['budget'])
    out=allocate(c,k,gain,lower,upper,total,budget=budget)
    out.update(component_implication='complete qY is at least the returned minimum under B9 and the same-source total',
               coefficients=c,intercepts=k,native_or_original_admission_granted=False)
    return out
