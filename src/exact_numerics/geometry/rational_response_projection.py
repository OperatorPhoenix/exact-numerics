"""RF-H/I: complete signed recipients of an admitted rational response field.

Uses owned outward proof arithmetic. Exact functions/native contacts stay with
the parent field; interval remainder sums are explicitly sufficient bounds.
"""
from fractions import Fraction as Q
import numpy as np
from . import rational_response_field as R,continuous_source_carrier as S,common_native_field as C
from .producer_native_rows import need

LAW='complete-shared-rational-response-projection/v1'


def scalars(values,shape=None):
    values=list(map(Q,values))
    out=tuple(np.asarray([fn(v) for v in values],np.float64) for fn in (C.qlower,C.qupper))
    return tuple(a.reshape(shape) for a in out) if shape is not None else out


def intervals(values,shape=None):
    values=list(values)
    out=(np.asarray([C.qlower(v.lower) for v in values]),np.asarray([C.qupper(v.upper) for v in values]))
    return tuple(a.reshape(shape) for a in out) if shape is not None else out


def record(pair):return [v.tolist() for v in pair]
def sym(radius):return -radius,radius


def nominate(n,d):
    """Prospective degree-two nominee, never an omitted remainder."""
    mid=lambda p,i:(p[i].lower+p[i].upper)/2 if i<len(p) else Q(0)
    d0=mid(d,0);need(d0>0,'Positive nomination denominator required')
    q=[]
    for i in range(3):
        v=(mid(n,i)-sum((mid(d,k)*q[i-k] for k in range(1,i+1)),Q(0)))/d0
        q.append(R.E.floor_grid(v))
    qp=tuple(R.I.point(v) for v in q)
    rem=R.B.poly_add(n,R.B.poly_product(d,qp),-1)
    return tuple(q),rem


class Rows:
    """Complete fixed signed coefficient maps, grouped by shared source channel.

    The caller authenticates incidence and native contacts. These are proof
    coordinates, not permission to reassociate a native source computation.
    """
    def __init__(self,rows,*,size,channels,source,parameter):
        need(type(size)is int and type(channels)is int and size>0 and channels>0 and size%channels==0,
             'Complete shared channel extent required')
        need(isinstance(source,str) and source and isinstance(parameter,str) and parameter,'Source assignment required')
        self.source,self.parameter=source,parameter;self.size,self.channels=size,channels
        self.extent=size//channels;rows=list(rows);need(rows,'Complete nonempty recipient bank required')
        self.count=len(rows);groups=[];biases=[];self.exact=[];width=1
        for terms,b in rows:
            merged={}
            for i,w in terms:
                need(type(i)is int and 0<=i<size,'Unbound source response coordinate')
                merged[i]=merged.get(i,Q(0))+Q(w)
            merged={i:w for i,w in merged.items() if w};self.exact.append((merged,Q(b)));biases.append(Q(b))
            g=[[] for _ in range(channels)]
            for i,w in sorted(merged.items()):g[i//self.extent].append((i,w))
            width=max(width,max(map(len,g)));groups.append(g)
        shape=(self.count,channels,width);self.indices=np.zeros(shape,np.int64)
        low=np.zeros(shape);high=low.copy()
        for o,group in enumerate(groups):
            for c,terms in enumerate(group):
                for k,(i,w) in enumerate(terms):self.indices[o,c,k]=i;low[o,c,k]=C.qlower(w);high[o,c,k]=C.qupper(w)
        self.weights=(low,high);self.absolute=S.point(S.magnitude(self.weights));self.bias=scalars(biases)
        self.coefficients=sum(len(r[0]) for r in self.exact)

    def check(self,source,parameter):
        need((source,parameter)==(self.source,self.parameter),'Changed source or common assignment')

    def channels_project(self,values,*,absolute=False):
        need(len(values)==2 and values[0].shape==values[1].shape and values[0].ndim==2
             and values[0].shape[1]==self.size,'Complete source coefficient field required')
        need(np.isfinite(values[0]).all() and np.isfinite(values[1]).all() and (values[0]<=values[1]).all(),
             'Unadmitted source coefficient enclosure')
        weight=self.absolute if absolute else self.weights
        gathered=tuple(v[:,self.indices] for v in values)
        return S.sum_interval(S.mul(gathered,tuple(v[None] for v in weight)))

    def project(self,values,*,absolute=False):
        return S.sum_interval(self.channels_project(values,absolute=absolute))

    def point(self,values,*,source,parameter,contacts):
        self.check(source,parameter);values=list(map(Q,values));contacts=list(map(Q,contacts))
        need(len(values)==self.size and len(contacts)==self.count,'Complete source values and native contacts required')
        return [b+sum((w*values[i] for i,w in terms.items()),Q(0))+e
                for (terms,b),e in zip(self.exact,contacts)]


class Prepared:
    def __init__(self,field,certificate):
        f=field;f.check(certificate['source'],certificate['parameter']);self.field=f
        need(certificate['law']==R.LAW and certificate['uniform_source_guard'] is True,'Admitted source response guard required')
        need(len(certificate['guards'])==f.size and [g['index'] for g in certificate['guards']]==list(range(f.size)),
             'Complete ordered response guard field required')
        need(len(certificate['channels'])==f.channels and [g['channel'] for g in certificate['channels']]==list(range(f.channels)),
             'Complete shared denominator bank required')
        self.lo,self.hi=map(Q,certificate['original']);need((self.lo,self.hi) in tuple(zip(f.knots,f.knots[1:])),
             'One inherited source interval required')
        kinds=[g['kind'] for g in certificate['guards']]
        need(all(k in ('linear','zero','unresolved') for k in kinds),'Unknown source guard')
        self.active=np.asarray([k=='linear' for k in kinds]);self.unknown=np.asarray([k=='unresolved' for k in kinds])
        self.profiles={}
        for key,bank in [('skip',f.skip),('proposal',f.proposal),('control',f.control)]:
            pair=[f.coefficients(v,self.lo,self.hi) for v in bank.functions]
            self.profiles[key]=tuple(v.T for v in scalars([q for row in pair for q in row],(len(pair),2)))
        nom=[];remainders=[];denoms=[];self.curves=[]
        for j,row in enumerate(f.rows):
            cell=row['cell'];zl,zh=map(Q,cell['z']);c0,c1=f.coefficients(f.control.functions[j],self.lo,self.hi)
            a=(R.I.outward((2*c0-zl-zh)/(zh-zl),(2*c0-zl-zh)/(zh-zl)),R.I.outward(2*c1/(zh-zl),2*c1/(zh-zl)))
            n=R.compose(R.polynomial(cell['curve_numerator']),a);d=R.compose(R.polynomial(cell['curve_denominator']),a)
            db,proof=R.B.poly_range(d);need(db.lower>0,'Unproved positive source denominator')
            q,rem=nominate(n,d);nom.append(q);remainders.append(rem);denoms.append(db)
            self.curves.append(dict(channel=j,nominee=list(map(str,q)),remainder=[v.record() for v in rem],
                denominator=proof,low_degree_remainder_not_erased=True))
        self.nominee=tuple(v.T for v in scalars([q for row in nom for q in row],(f.channels,3)))
        degree=max(map(len,remainders));padded=[list(p)+[R.ZERO]*(degree-len(p)) for p in remainders]
        self.remainders=tuple(v.T for v in intervals([q for row in padded for q in row],(f.channels,degree)))
        self.denominator=intervals(denoms)
        unknown_upper=[]
        for i,g in enumerate(certificate['guards']):
            upper=max(Q(0),Q(g['upper_numerator'])/denoms[i//f.extent].lower) if self.unknown[i] else Q(0)
            unknown_upper.append(C.qupper(upper))
        self.unknown_value=(np.zeros(f.size),np.asarray(unknown_upper))
        # Polynomial part of each active source argument; unknown responses are
        # retained separately, rather than silently evaluated at this nominee.
        pp=self.profiles['proposal'];xx=self.profiles['skip'];bb=tuple(np.repeat(v[:,f.channels:],f.extent,axis=1) for v in self.profiles['control'])
        qq=tuple(np.repeat(v,f.extent,axis=1) for v in self.nominee)
        poly=[S.point(np.zeros(f.size)) for _ in range(4)]
        for i in range(2):
            poly[i]=S.add((xx[0][i],xx[1][i]),(bb[0][i],bb[1][i]))
        for i in range(2):
            for j in range(3):poly[i+j]=S.add(poly[i+j],S.mul((pp[0][i],pp[1][i]),(qq[0][j],qq[1][j])))
        self.polynomial=tuple(np.stack([p[k] for p in poly])*self.active for k in (0,1))
        self.original=certificate['original'];self.parent_certificate=certificate

    def project(self,rows,next_contacts,*,source,parameter):
        f=self.field;f.check(source,parameter);rows.check(source,parameter)
        need(rows.size==f.size and rows.channels==f.channels,'Different complete recipient extent')
        contact=tuple(np.asarray(v,np.float64) for v in next_contacts)
        need(len(contact)==2 and contact[0].shape==contact[1].shape==(rows.count,)
             and np.isfinite(contact[0]).all() and np.isfinite(contact[1]).all() and (contact[0]<=contact[1]).all(),
             'Complete next-operation contact inclusion required')
        poly=rows.project(self.polynomial)
        p0=S.add((poly[0][0],poly[1][0]),rows.bias)
        poly=tuple(np.concatenate((p0[k][None],poly[k][1:]),axis=0) for k in (0,1))
        polynomial=S.polynomial_range(poly)
        payload=rows.channels_project(tuple(v*self.active for v in self.profiles['proposal']))
        factors=rows.channels_project(S.point(self.active.astype(np.float64)[None]))
        nr=self.remainders[0].shape[0];product=[S.point(np.zeros((rows.count,f.channels))) for _ in range(nr+1)]
        for i in range(nr):
            r=tuple(v[i][None,:] for v in self.remainders)
            for j in range(2):product[i+j]=S.add(product[i+j],S.mul(r,tuple(v[j] for v in payload)))
        numerator=S.polynomial_range(tuple(np.stack([p[k] for p in product]) for k in (0,1)))
        inverse=(C.down(1/self.denominator[1]),C.up(1/self.denominator[0]))
        rational=S.sum_interval(S.mul(numerator,tuple(v[None,:] for v in inverse)))
        unknown=tuple(v[0] for v in rows.project(tuple(v[None,:] for v in self.unknown_value)))
        local=[f.radii['skip'][i]+f.gain_max[i//f.extent]*f.radii['proposal'][i] for i in range(f.size)]
        arithmetic=[sum(f.contacts[k][i] for k in ('product','offset_add','skip_add')) for i in range(f.size)]
        def absolute(v):return rows.project(tuple(a[None,:]*self.active for a in scalars(v)),absolute=True)[1][0]
        local_error=absolute(local);update_error=absolute(arithmetic)
        offset=S.sum_interval(S.mul(S.point(S.magnitude(tuple(v[0] for v in factors))),
            tuple(v[None,:] for v in scalars(f.radii['control'][f.channels:]))))[1]
        payload_range=S.polynomial_range(payload)
        gain=S.sum_interval(S.mul(S.point(S.magnitude(payload_range)),
            tuple(v[None,:] for v in scalars(f.gain_error))))[1]
        native=S.add(S.add(sym(local_error),sym(update_error)),S.add(sym(offset),sym(gain)))
        categories=dict(polynomial=polynomial,rational_remainder=rational,
            unresolved_shared_response=unknown,source_native_correspondence=native,next_native_contact=contact)
        bounds=S.point(np.zeros(rows.count))
        for value in categories.values():bounds=S.add(bounds,value)
        need(np.isfinite(bounds[0]).all() and np.isfinite(bounds[1]).all() and (bounds[0]<=bounds[1]).all(),
             'Unresolved nonfinite or reversed complete-recipient bound')
        return dict(law=LAW,source=source,parameter=parameter,original=self.original,
            coefficient_polynomial=record(poly),categories={k:record(v) for k,v in categories.items()},
            native_categories=dict(source_boundary=local_error.tolist(),ordered_update=update_error.tolist(),
                shared_offset=offset.tolist(),shared_gain=gain.tolist()),bounds=record(bounds),
            signs=['linear' if lo>=0 else 'zero' if hi<=0 else 'unresolved' for lo,hi in zip(*bounds)],
            unresolved_source_functions=np.flatnonzero(self.unknown).tolist(),
            recipient_coefficient_count=rows.coefficients,comparison_degree=3,
            native_response_graph_differentiated=False,zero_relaxation=False,
            source_realization_required=True,complete_decision=False,actual_future=False)
