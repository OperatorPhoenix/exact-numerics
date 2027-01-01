"""PF: exact common-parameter profile composition, reusing owned segments.

This is rational comparison algebra, not a native numerical replacement.
The source adapter must retain its native correspondence and source scope.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from .signed_hinge_allocation import Function,hinge,_merge,need

LAW='complete-shared-source-response-profile/v1'


def combine(functions,weights,bias=0):
    """Transport complete signed coefficients through one shared event bank."""
    need(bool(functions) and len(functions)==len(weights),'Complete nonempty profile recipient required')
    lo,hi=functions[0].lower,functions[0].upper
    need(all((f.lower,f.upper)==(lo,hi) for f in functions),'Changed parameter interval')
    a=Q(0);b=Q(bias);events={}
    for f,w in zip(functions,map(Q,weights)):
        if not w:continue
        a+=w*f.segments[0][2];b+=w*f.segments[0][3]
        for left,right in zip(f.segments,f.segments[1:]):
            t=right[0];dm=w*(right[2]-left[2])
            need(right[3]-left[3]==-t*(right[2]-left[2]),'Nonzero continuity identity residual')
            events[t]=events.get(t,Q(0))+dm
    rows=[];previous=lo
    for t,d in sorted(events.items()):
        if not d:continue
        rows.append((previous,t,a,b));a+=d;b-=t*d;previous=t
    rows.append((previous,hi,a,b))
    return _merge(rows)


def rectify(function):
    rows=[]
    for lo,hi,a,b in function.segments:rows.extend(hinge(1,b,a,lo,hi).segments)
    return _merge(rows)


@dataclass(frozen=True)
class Bank:
    source:str
    parameter:str
    functions:tuple

    def __post_init__(self):
        need(isinstance(self.source,str) and bool(self.source),'Authenticated source identity required')
        need(isinstance(self.parameter,str) and bool(self.parameter),'Shared original parameter required')
        need(bool(self.functions) and all(isinstance(f,Function) for f in self.functions),'Complete function bank required')
        bounds=(self.functions[0].lower,self.functions[0].upper)
        need(all((f.lower,f.upper)==bounds for f in self.functions),'Different original domains in one bank')

    def check(self,source,parameter):
        need((source,parameter)==(self.source,self.parameter),'Changed source or shared assignment')

    def project(self,weights,*,source,parameter,bias=0):
        self.check(source,parameter)
        need(len(weights)==len(self.functions),'Complete signed projection required')
        return combine(self.functions,weights,bias)

    def affine(self,rows,biases,*,source,parameter):
        """Sparse complete rows; source order/extents stay with the adapter."""
        self.check(source,parameter);rows=list(rows);biases=list(biases)
        need(bool(rows) and len(rows)==len(biases),'Complete affine recipient bank required')
        result=[];lo,hi=self.functions[0].lower,self.functions[0].upper
        for row,b in zip(rows,biases):
            terms={}
            for j,w in row:
                need(type(j)is int and 0<=j<len(self.functions),'Unbound source profile coordinate')
                terms[j]=terms.get(j,Q(0))+Q(w)
            terms={j:w for j,w in terms.items() if w}
            if terms:
                result.append(combine([self.functions[j] for j in terms],list(terms.values()),Q(b)))
            else:result.append(Function(((lo,hi,Q(0),Q(b)),)))
        return Bank(self.source,self.parameter,tuple(result))

    def positive(self,*,source,parameter):
        self.check(source,parameter)
        return Bank(self.source,self.parameter,tuple(rectify(f) for f in self.functions))

    def bounds(self):
        return tuple((min(a*t+b for lo,hi,a,b in f.segments for t in (lo,hi)),
                      max(a*t+b for lo,hi,a,b in f.segments for t in (lo,hi))) for f in self.functions)

    def record(self):
        return dict(law=LAW,source=self.source,parameter=self.parameter,
            profiles=[[[str(v) for v in row] for row in f.segments] for f in self.functions],
            coordinates=len(self.functions),segments=sum(len(f.segments) for f in self.functions),
            arithmetic='exact rational comparison; source native deviations required',native_execution=False)


def restore(record):
    need(record['law']==LAW,'Different profile law')
    bank=Bank(record['source'],record['parameter'],tuple(Function(tuple(tuple(map(Q,row)) for row in f))
              for f in record['profiles']))
    need(record['coordinates']==len(bank.functions) and record['segments']==sum(len(f.segments) for f in bank.functions),
         'Incomplete profile record')
    return bank
