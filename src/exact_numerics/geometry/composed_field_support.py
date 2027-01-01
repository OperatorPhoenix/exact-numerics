"""RF32-RF35 support of the exact coupled field; no affine-control premise.

All supports remain conditional on the named source functions. Remainder
intervals and native chart alternatives are not independent source choices.
"""
from copy import copy
from fractions import Fraction as Q
import numpy as np
from . import rational_response_projection as V,shared_response_pullback as T
S=V.S;R=V.R
LAW='complete-non-affine-field-consumer-support/v1'


def total(values,shape):
    out=S.point(np.zeros(shape))
    for value in values:out=S.add(out,value)
    return out


class Envelope:
    """Enclosure of a fixed source polynomial and its actual source remainder."""
    def __init__(self,poly,remainder,*,source,parameter,original,function):
        self.poly=tuple(np.asarray(v,np.float64) for v in poly)
        self.remainder=T.checked(remainder,(self.poly[0].shape[1],))
        T.checked(self.poly,self.poly[0].shape)
        self.source,self.parameter,self.original,self.function=source,parameter,original,function

    @classmethod
    def from_record(cls,record,function):
        base=record.get('first_projection',record);poly=tuple(np.asarray(v) for v in base['coefficient_polynomial'])
        categories={k:tuple(np.asarray(v) for v in pair) for k,pair in record['categories'].items() if k!='polynomial'}
        if 'source_constant' in categories:
            constant=categories.pop('source_constant');p0=S.add(tuple(v[0] for v in poly),constant)
            poly=tuple(np.concatenate([p0[k][None],poly[k][1:]],axis=0) for k in (0,1))
        return cls(poly,total(categories.values(),(poly[0].shape[1],)),source=record['source'],
            parameter=record['parameter'],original=record['original'],function=function)

    def bounds(self):return S.add(S.polynomial_range(self.poly),self.remainder)

    def positive(self,record,function):
        T.need((record['source'],record['parameter'],record['original'])==(self.source,self.parameter,self.original),'Changed source response guard')
        active,unknown,value=T.partition(record['bounds'],record['signs'])
        return Envelope(tuple(v*active for v in self.poly),S.add(tuple(v*active for v in self.remainder),value),
            source=self.source,parameter=self.parameter,original=self.original,function=function)

    def affine(self,rows,contact,function):
        rows.check(self.source,self.parameter)
        p=rows.project(self.poly);p0=S.add(tuple(v[0] for v in p),rows.bias)
        p=tuple(np.concatenate([p0[k][None],p[k][1:]],axis=0) for k in (0,1))
        r=tuple(v[0] for v in rows.project(tuple(v[None,:] for v in self.remainder)))
        return Envelope(p,S.add(r,contact),source=self.source,parameter=self.parameter,original=self.original,function=function)


def masked(rows,mask):
    T.need(mask.shape==(rows.size,) and mask.dtype==bool,'Complete source-proved response mask required')
    out=copy(rows);out.weights=tuple(v*mask[rows.indices] for v in rows.weights)
    out.absolute=S.point(S.magnitude(out.weights));out.bias=S.point(np.zeros(rows.count))
    # Original exact incidence plus the retained mask defines this proof map.
    # Do not use the parent's point reader with the unmodified exact-row list.
    out.exact=None
    return out


def native_ranges(field,control_bounds):
    lo,hi=T.checked(control_bounds,(2*field.channels,));ranges=[];proof=[]
    for c,row in enumerate(field.covers):
        l,u=Q(float(lo[c])),Q(float(hi[c]));parts=[]
        T.need(Q(row['source_range'][0])<=l<=u<=Q(row['source_range'][1]),'Unadmitted source control support')
        for cell in row['cells']:
            zl,zu=map(Q,cell['z']);left,right=max(l,zl),min(u,zu)
            if left>right:continue
            mid=(left+right)/2;radius=(right-left)/2
            arg=(R.I.outward((2*mid-zl-zu)/(zu-zl),(2*mid-zl-zu)/(zu-zl)),
                 R.I.outward(2*radius/(zu-zl),2*radius/(zu-zl)))
            nb,npf=R.B.poly_range(R.compose(R.polynomial(cell['curve_numerator']),arg))
            db,dpf=R.B.poly_range(R.compose(R.polynomial(cell['curve_denominator']),arg));T.need(db.lower>0,'Unproved denominator')
            e=Q(cell['native_curve_discrepancy']);bound=nb/db+R.I(-e,e)
            parts.append(dict(k=cell['k'],argument=list(map(str,(left,right))),gain=bound.record(),denominator=dpf,numerator=npf))
        T.need(parts,'Missing source-selected native chart')
        ranges.append(R.I(min(Q(p['gain'][0]) for p in parts),max(Q(p['gain'][1]) for p in parts)))
        proof.append(dict(channel=c,parts=parts,source_selected_chart_required=True))
    return V.intervals(ranges),proof


class Update:
    def __init__(self,prepared,skip,proposal,control,gain,reference,contacts):
        self.prepared=prepared;self.skip=skip;self.proposal=proposal;self.control=control
        f=prepared.field;self.size,self.channels,self.extent=f.size,f.channels,f.extent
        for env in (skip,proposal,control):
            T.need((env.source,env.parameter,env.original)==(f.source,f.parameter,prepared.original),'One common source/original required')
        T.need(skip.poly[0].shape[1]==proposal.poly[0].shape[1]==f.size and control.poly[0].shape[1]==2*f.channels,'Complete coupled fields required')
        self.gain=T.checked(gain,(f.channels,));self.reference=V.scalars(reference)
        T.need(self.reference[0].shape==(f.channels,) and set(contacts)=={'product','offset_add','skip_add'},'Complete reference/contact roster required')
        self.contacts={k:T.checked(v,(f.size,)) for k,v in contacts.items()}
        self.change=S.sub(self.gain,self.reference)
        self.offset_poly=tuple(v[:,f.channels:] for v in control.poly)
        self.offset_remainder=tuple(v[f.channels:] for v in control.remainder)
        repeat=lambda pair:tuple(np.repeat(v,f.extent,axis=-1) for v in pair)
        poly=S.add(S.add(skip.poly,S.mul(proposal.poly,repeat(self.reference))),repeat(self.offset_poly))
        cats=dict(skip=skip.remainder,reference_payload=S.mul(proposal.remainder,repeat(self.reference)),
            shared_gain_change=S.mul(proposal.bounds(),repeat(self.change)),offset=repeat(self.offset_remainder),**self.contacts)
        remainder=total(cats.values(),(f.size,));self.argument=S.add(S.polynomial_range(poly),remainder)
        self.signs=['linear' if l>=0 else 'zero' if u<=0 else 'unresolved' for l,u in zip(*self.argument)]
        self.active,self.unknown,self.unknown_value=T.partition(self.argument,self.signs)
        self.argument_polynomial=poly;self.argument_categories=cats

    def project(self,rows,next_contact):
        f=self.prepared.field;rows.check(f.source,f.parameter)
        read=masked(rows,self.active)
        earlier=self.prepared.project(read,S.point(np.zeros(rows.count)),source=f.source,parameter=f.parameter)
        ep=tuple(np.asarray(v) for v in earlier['coefficient_polynomial'])
        payload=read.channels_project(self.proposal.poly)
        payload_remainder=tuple(v[0] for v in read.channels_project(tuple(v[None,:] for v in self.proposal.remainder)))
        factors=tuple(v[0] for v in read.channels_project(S.point(np.ones((1,f.size)))))
        delivered=S.sum_interval(S.mul(payload,tuple(v[None,None,:] for v in self.reference)))
        offset=S.sum_interval(S.mul(tuple(v[:,None,:] for v in self.offset_poly),tuple(v[None,:,:] for v in factors)))
        poly=S.add(S.add(ep,delivered),offset);p0=S.add(tuple(v[0] for v in poly),rows.bias)
        poly=tuple(np.concatenate([p0[k][None],poly[k][1:]],axis=0) for k in (0,1))
        payload_bound=S.add(S.polynomial_range(payload),payload_remainder)
        categories={k:tuple(np.asarray(v) for v in pair) for k,pair in earlier['categories'].items() if k not in ('polynomial','next_native_contact')}
        categories.update(polynomial=S.polynomial_range(poly),
            reference_payload_remainder=S.sum_interval(S.mul(payload_remainder,tuple(v[None,:] for v in self.reference))),
            shared_gain_change=S.sum_interval(S.mul(payload_bound,tuple(v[None,:] for v in self.change))),
            shared_offset_remainder=S.sum_interval(S.mul(factors,tuple(v[None,:] for v in self.offset_remainder))),
            unresolved_updated_response=tuple(v[0] for v in rows.project(tuple(v[None,:] for v in self.unknown_value))),
            next_native_contact=T.checked(next_contact,(rows.count,)))
        for name,contact in self.contacts.items():
            categories['update_'+name]=tuple(v[0] for v in read.project(tuple(v[None,:] for v in contact)))
        bounds=total(categories.values(),(rows.count,))
        return dict(law=LAW,source=f.source,parameter=f.parameter,original=self.prepared.original,
            coefficient_polynomial=V.record(poly),categories={k:V.record(v) for k,v in categories.items()},bounds=V.record(bounds),
            signs=['linear' if l>=0 else 'zero' if u<=0 else 'unresolved' for l,u in zip(*bounds)],
            shared_payload_before_gain=True,non_affine_control=True,source_realizability_required=True,
            zero_relaxation=False,native_execution=0,complete_decision=False,actual_future=False)
