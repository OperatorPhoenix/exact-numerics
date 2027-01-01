"""Common one-hot source forms with explicit native/proof residual inclusion.

Vector adaptation of the owned complete affine-response remainder law. The
domain is EXACTLY one common categorical choice, not independent coordinates.
This is an enclosure; contacts and nonlinear residual dependence may be loose.
All coefficient arithmetic is outward-enclosed. No ideal unary premise.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
import numpy as np
from .exact_affine_feasibility import need

LAW='common-one-hot-native-affine-field/v1'
F=np.float64
N=np.float32
U32=2.0**-24
ETA32=2.0**-149
OUTER32=2.0**128-2.0**103

def down(x):return np.nextafter(np.asarray(x,F),-np.inf)
def up(x):return np.nextafter(np.asarray(x,F),np.inf)
def point(x):x=np.asarray(x,F);return x,x
def plus(x,y):
    lo=x[0]+y[0];hi=x[1]+y[1]
    return down(lo),up(hi)
def negative(x):return -x[1],-x[0]
def minus(x,y):return plus(x,negative(y))
def times(x,y):
    a=np.stack([x[i]*y[j] for i in (0,1) for j in (0,1)])
    return down(a.min(axis=0)),up(a.max(axis=0))
def divide(x,d):
    d=np.asarray(d,F);need(np.all(d>0),'Positive fixed native divisor required')
    return down(x[0]/d),up(x[1]/d)
def nom_add(a,b):
    c=a+b;exact=(a==0)|(b==0)|(a==-b)
    return c,np.where(exact,0,down(c)-c),np.where(exact,0,up(c)-c)
def nom_mul(a,b):
    c=a*b;exact=(a==0)|(b==0)|(a==1)|(a==-1)|(b==1)|(b==-1)
    return c,np.where(exact,0,down(c)-c),np.where(exact,0,up(c)-c)
def coefficient_error(dc,da):
    # A common unit one-hot tuple selects one coefficient, not their sum.
    return plus(dc,(da[0].min(axis=0),da[1].max(axis=0)))
def qlower(q):
    v=float(q)
    return np.nextafter(v,-np.inf) if Q(v)>q else v
def qupper(q):
    v=float(q)
    return np.nextafter(v,np.inf) if Q(v)<q else v

@dataclass
class Field:
    c:np.ndarray
    a:np.ndarray
    lo:np.ndarray
    hi:np.ndarray
    clip:tuple|None=None
    basis:str|None=None

    def __post_init__(self):
        self.c=np.asarray(self.c,F);self.a=np.asarray(self.a,F)
        self.lo=np.asarray(self.lo,F);self.hi=np.asarray(self.hi,F)
        need(type(self.basis)is str and self.basis,'Explicit shared assignment identity required')
        need(self.a.shape[1:]==self.c.shape==self.lo.shape==self.hi.shape,'Common field shape mismatch')
        need(self.a.shape[0]>0 and np.isfinite(self.c).all() and np.isfinite(self.a).all()
             and np.isfinite(self.lo).all() and np.isfinite(self.hi).all() and (self.lo<=self.hi).all(),
             'Unresolved nonfinite/coefficient residual enclosure')

    @property
    def choices(self):return self.a.shape[0]
    def fixed(self):return (self.a==0).all(axis=0)&(self.lo==0)&(self.hi==0)
    def nominal_range(self):return down(self.c+self.a.min(axis=0)),up(self.c+self.a.max(axis=0))
    def bounds(self):
        lo,hi=plus(self.nominal_range(),(self.lo,self.hi));fixed=self.fixed()
        lo=np.where(fixed,self.c,lo);hi=np.where(fixed,self.c,hi)
        if self.clip is not None:lo=np.maximum(lo,self.clip[0]);hi=np.minimum(hi,self.clip[1])
        need((lo<=hi).all(),'Inconsistent common source inclusions')
        return lo,hi
    def reshape(self,shape):
        clip=None if self.clip is None else tuple(x.reshape(shape) for x in self.clip)
        return Field(self.c.reshape(shape),self.a.reshape((self.choices,)+tuple(shape)),
                     self.lo.reshape(shape),self.hi.reshape(shape),clip,self.basis)
    def select(self,key):
        if not isinstance(key,tuple):key=(key,)
        clip=None if self.clip is None else tuple(x[key] for x in self.clip)
        return Field(self.c[key],self.a[(slice(None),)+key],self.lo[key],self.hi[key],clip,self.basis)
    def broadcast(self,shape):
        clip=None if self.clip is None else tuple(np.broadcast_to(x,shape) for x in self.clip)
        return Field(np.broadcast_to(self.c,shape),np.broadcast_to(self.a,(self.choices,)+tuple(shape)),
                     np.broadcast_to(self.lo,shape),np.broadcast_to(self.hi,shape),clip,self.basis)
    def transpose(self):
        need(self.c.ndim==2,'Matrix transpose required')
        clip=None if self.clip is None else tuple(x.T for x in self.clip)
        return Field(self.c.T,self.a.transpose(0,2,1),self.lo.T,self.hi.T,clip,self.basis)
    def pad(self,padding):
        clip=None if self.clip is None else tuple(np.pad(x,padding) for x in self.clip)
        return Field(np.pad(self.c,padding),np.pad(self.a,((0,0),)+tuple(padding)),
                     np.pad(self.lo,padding),np.pad(self.hi,padding),clip,self.basis)

def constant(x,choices,*,basis):
    x=np.asarray(x,N);need(np.isfinite(x).all(),'Finite native constant required')
    c=x.astype(F);z=np.zeros_like(c)
    return Field(c,np.zeros((choices,)+c.shape,F),z,z,(c,c),basis)

def from_choices(values,*,basis):
    v=np.asarray(values);need(v.dtype==np.dtype('f4') and v.ndim>=2 and np.isfinite(v).all(),
                            'Complete finite original native choices required')
    c=v[0].astype(F);a=v.astype(F)-c
    # Subtraction of arbitrary f32 numbers need not fit binary64 if their
    # exponents are far apart. Account for that coefficient nomination too.
    exact=(v==v[0])|(v==0)|(v[0]==0)
    da_lo=np.where(exact,0,down(a)-a);da_hi=np.where(exact,0,up(a)-a)
    lo=da_lo.min(axis=0);hi=da_hi.max(axis=0)
    return Field(c,a,lo,hi,(v.min(axis=0).astype(F),v.max(axis=0).astype(F)),basis)

def restore(result,mask,source):
    need(result.basis==source.basis and result.choices==source.choices,'Replacement uses a different common assignment')
    result.c=np.where(mask,source.c,result.c);result.a=np.where(mask[None],source.a,result.a)
    result.lo=np.where(mask,source.lo,result.lo);result.hi=np.where(mask,source.hi,result.hi)
    if result.clip is not None:
        b=source.bounds();result.clip=tuple(np.where(mask,b[i],result.clip[i]) for i in (0,1))
    return result

def native(result,fixed,values,*,exact_round=None):
    lo,hi=result.bounds()
    need(np.isfinite(lo).all() and np.isfinite(hi).all() and np.maximum(abs(lo),abs(hi)).max()<OUTER32,
         'Native finite-operation premise not established on this enclosure')
    e=up(up(U32*np.maximum(abs(lo),abs(hi)))+ETA32)
    if exact_round is not None:e=np.where(exact_round,0,e)
    a,b=plus((result.lo,result.hi),(-e,e));result.lo=a;result.hi=b
    result.clip=(lo.astype(N).astype(F),hi.astype(N).astype(F))
    values=np.asarray(values,N).astype(F)
    result.c=np.where(fixed,values,result.c);result.a=np.where(fixed[None],0,result.a)
    result.lo=np.where(fixed,0,result.lo);result.hi=np.where(fixed,0,result.hi)
    result.clip=tuple(np.where(fixed,values,x) for x in result.clip)
    return result

def add(x,y):
    need(x.basis==y.basis and x.choices==y.choices and x.c.shape==y.c.shape,'Shared complete addition shape required')
    c,cl,ch=nom_add(x.c,y.c);a,al,ah=nom_add(x.a,y.a)
    e=plus(plus((x.lo,x.hi),(y.lo,y.hi)),coefficient_error((cl,ch),(al,ah)))
    result=Field(c,a,*e,basis=x.basis);fixed=x.fixed()&y.fixed()
    values=np.add(np.where(fixed,x.c,0).astype(N),np.where(fixed,y.c,0).astype(N),dtype=N)
    result=native(result,fixed,values)
    result=restore(result,x.fixed()&(x.c==0),y)
    return restore(result,y.fixed()&(y.c==0),x)

def scale(x,w):
    w=np.broadcast_to(np.asarray(w,N),x.c.shape).astype(F)
    c,cl,ch=nom_mul(x.c,w);a,al,ah=nom_mul(x.a,w)
    e=plus(times((x.lo,x.hi),point(w)),coefficient_error((cl,ch),(al,ah)))
    result=Field(c,a,*e,basis=x.basis);fixed=x.fixed()|(w==0)
    values=np.multiply(np.where(fixed,x.c,0).astype(N),w.astype(N),dtype=N)
    result=native(result,fixed,values,exact_round=(w==0)|(abs(w)==1))
    return restore(result,w==1,x)

def divide_fixed(x,d):
    d=np.broadcast_to(np.asarray(d,N),x.c.shape).astype(F);need((d>0).all(),'Positive fixed source divisor required')
    c=x.c/d;a=x.a/d
    dc=(down(c)-c,up(c)-c);da=(down(a)-a,up(a)-a)
    e=plus(divide((x.lo,x.hi),d),coefficient_error(dc,da))
    result=Field(c,a,*e,basis=x.basis);fixed=x.fixed()
    values=np.divide(np.where(fixed,x.c,0).astype(N),d.astype(N),dtype=N)
    result=native(result,fixed,values,exact_round=d==1)
    return restore(result,d==1,x)

def real_affine(x,s,b):
    s,b=np.broadcast_arrays(np.asarray(s,F),np.asarray(b,F))
    c=x.c*s+b;a=x.a*s
    ci=plus(times(point(x.c),point(s)),point(b));ai=times(point(x.a),point(s))
    e=plus(times((x.lo,x.hi),point(s)),coefficient_error(minus(ci,point(c)),minus(ai,point(a))))
    return Field(c,a,*e,basis=x.basis)

def multiply(x,y):
    need(x.basis==y.basis and x.choices==y.choices and x.c.shape==y.c.shape,'Same categorical assignment required')
    c=x.c*y.c;a=x.c*y.a+y.c*x.a+x.a*y.a
    ci=times(point(x.c),point(y.c))
    ai=plus(plus(times(point(x.c),point(y.a)),times(point(y.c),point(x.a))),times(point(x.a),point(y.a)))
    e=coefficient_error(minus(ci,point(c)),minus(ai,point(a)))
    for term in [times((x.lo,x.hi),y.nominal_range()),times((y.lo,y.hi),x.nominal_range()),times((x.lo,x.hi),(y.lo,y.hi))]:e=plus(e,term)
    result=Field(c,a,*e,basis=x.basis);fixed=x.fixed()&y.fixed()
    values=np.multiply(np.where(fixed,x.c,0).astype(N),np.where(fixed,y.c,0).astype(N),dtype=N)
    return native(result,fixed,values)

def relu(x):
    l,u=x.bounds();cross=(l<0)&(u>0)
    s=np.divide(u,u-l,out=np.zeros_like(u),where=cross);b=-s*l
    result=real_affine(x,s,b)
    # For any chosen slope/intercept the remainder is piecewise affine;
    # its extrema occur at l,0,u. Outward operations enclose those exact values.
    residual=[]
    for t in [l,np.zeros_like(l),u]:
        residual.append(minus(point(np.maximum(t,0)),plus(times(point(s),point(t)),point(b))))
    rho=(np.minimum.reduce([p[0] for p in residual]),np.maximum.reduce([p[1] for p in residual]))
    result.lo,result.hi=plus((result.lo,result.hi),rho)
    result.clip=(np.maximum(l,0),np.maximum(u,0))
    result=restore(result,l>=0,x)
    return restore(result,u<=0,constant(np.zeros_like(x.c,N),x.choices,basis=x.basis))

def categorical_relu(x):
    """Bind each threshold to the same admitted original categorical choice.

    This transforms affine coefficients; it does not call the source at any
    original. A crossing of the global hull is not an unresolved sign for each
    original. Residual uncertainty and genuinely undecided signs remain.
    """
    l,u=x.bounds();n,nl,nh=nom_add(x.c,x.a)
    incoming=plus((x.lo,x.hi),(nl,nh))
    local=plus(point(n),incoming)
    local=(np.maximum(local[0],l),np.minimum(local[1],u))
    need((local[0]<=local[1]).all(),'Inconsistent categorical source support')
    positive=local[0]>=0;negative=local[1]<=0;decided=positive|negative
    nominees=np.maximum(n,0)
    remainder=minus((np.maximum(local[0],0),np.maximum(local[1],0)),point(nominees))
    remainder=tuple(np.where(positive,incoming[i],np.where(negative,0,remainder[i])) for i in (0,1))
    c=nominees[0];a,al,ah=nom_add(nominees,-c)
    residual=plus(remainder,(al,ah))
    result=Field(c,a,residual[0].min(axis=0),residual[1].max(axis=0),
                 (np.maximum(l,0),np.maximum(u,0)),x.basis)
    result=restore(result,l>=0,x)
    result=restore(result,u<=0,constant(np.zeros_like(x.c,N),x.choices,basis=x.basis))
    account=dict(law='shared-categorical-threshold-substitution/v1',choices=x.choices,
        coordinates=int(x.c.size),global_crossings=int(((l<0)&(u>0)).sum()),
        all_original_signs_proved=int(decided.all(axis=0).sum()),
        original_coordinate_signs_unresolved=int((~decided).sum()),
        varying_proved_signs=int((decided.all(axis=0)&positive.any(axis=0)&negative.any(axis=0)).sum()),
        positive=positive,negative=negative,shared_assignment=x.basis,
        direct_source_point_evaluations=0,source_label_use=False,
        conditional_residuals_collapsed_by_union=True,native_or_proof_residual_zero_claim=False)
    return result,account

def sigmoid(x,reader,*,parts=16):
    l,u=x.bounds();maximum=float(np.finfo(N).max)
    l=np.maximum(l,-maximum);u=np.minimum(u,maximum)
    lf=l.astype(N);uf=u.astype(N)
    lf=np.where(lf.astype(F)>l,np.nextafter(lf,N(-np.inf)),lf)
    uf=np.where(uf.astype(F)<u,np.nextafter(uf,N(np.inf)),uf)
    need(np.isfinite(lf).all() and np.isfinite(uf).all(),'Unadmitted scalar range')
    s=np.empty_like(l);b=np.empty_like(l);rl=np.empty_like(l);rh=np.empty_like(l);records=[]
    for index in np.ndindex(l.shape):
        cover=reader.affine_cover(str(Q(float(lf[index]))),str(Q(float(uf[index]))),parts=parts)
        qs,qb=Q(cover['slope']),Q(cover['intercept']);sn,bn=float(qs),float(qb)
        s[index],b[index]=sn,bn
        # Price rational-to-dyadic nomination; the native cover is unchanged.
        ds,db=qs-Q(sn),qb-Q(bn)
        correction=[ds*Q(float(v))+db for v in (lf[index],uf[index])]
        rl[index]=qlower(Q(cover['residual'][0])+min(correction))
        rh[index]=qupper(Q(cover['residual'][1])+max(correction))
        records.append(dict(index=list(index),cover=cover,dyadic_slope=sn,dyadic_intercept=bn,
                            nomination_correction=list(map(str,[min(correction),max(correction)]))))
    result=real_affine(x,s,b);result.lo,result.hi=plus((result.lo,result.hi),(rl,rh))
    result.clip=tuple(v.astype(F) for v in reader.sigmoid_array(lf,uf))
    fixed=x.fixed()
    value=reader.sigmoid_array(np.where(fixed,x.c,0).astype(N),np.where(fixed,x.c,0).astype(N))[0]
    return restore(result,fixed,constant(value,x.choices,basis=x.basis)),records
