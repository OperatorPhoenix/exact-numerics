"""RF-J/K: compose a complete consumer through partially resolved responses.

Conditional proof reader. Source binding and native contact provenance are
caller obligations; arbitrary intermediate packets do not establish admission.
"""
from fractions import Fraction as Q
import numpy as np
from . import rational_response_projection as V
from .producer_native_rows import need

LAW='complete-shared-partial-response-pullback/v1'
S=V.S


def checked(pair,shape):
    need(len(pair)==2,'Complete interval endpoints required')
    pair=tuple(np.asarray(v,np.float64) for v in pair)
    need(pair[0].shape==pair[1].shape==tuple(shape) and
         np.isfinite(pair[0]).all() and np.isfinite(pair[1]).all() and
         (pair[0]<=pair[1]).all(),'Complete finite ordered coefficient/contact inclusion required')
    return pair


def partition(bounds,signs):
    bounds=checked(bounds,(len(signs),))
    expected=['linear' if l>=0 else 'zero' if h<=0 else 'unresolved' for l,h in zip(*bounds)]
    need(signs==expected,'Response identities disagree with admitted source bounds')
    active=np.asarray([v=='linear' for v in signs]);unknown=np.asarray([v=='unresolved' for v in signs])
    return active,unknown,(np.maximum(bounds[0],0)*unknown,np.maximum(bounds[1],0)*unknown)


def positive_upper(prepared):
    f=prepared.field;denominator=prepared.denominator[0]
    return np.asarray([V.C.qupper(max(Q(0),Q(g['upper_numerator'])/
        Q(float(denominator[i//f.extent])))) for i,g in enumerate(prepared.parent_certificate['guards'])])


def lower_storage(coefficients,upper):
    upper=np.asarray(upper,np.float64)
    need(upper.ndim==1 and np.isfinite(upper).all() and (upper>=0).all(),
         'Complete nonnegative source-response upper bound required')
    pair=checked(coefficients,(np.shape(coefficients[0])[0],len(upper)))
    difference=S.sub(pair,S.point(pair[0]))
    width=np.where(pair[0]==pair[1],0,difference[1])
    need((width>=0).all(),'Nonnegative coefficient-storage allowance required')
    allowance=S.sum_interval(S.mul(S.point(width),S.point(upper[None,:])))[1]
    return pair[0],(np.zeros(len(allowance)),allowance)


def read(prepared,coefficients,constant,unresolved,contacts,*,source,parameter):
    prepared.field.check(source,parameter)
    count=np.shape(coefficients[0])[0]
    coefficients=checked(coefficients,(count,prepared.field.size))
    constant=checked(constant,(count,));unresolved=checked(unresolved,(count,))
    need(isinstance(contacts,dict) and contacts,'Named complete native contacts required')
    contacts={name:checked(value,(count,)) for name,value in contacts.items()}
    nominal,storage=lower_storage(coefficients,positive_upper(prepared))
    rows=V.Rows([([(i,Q(float(w))) for i,w in enumerate(row) if w],0) for row in nominal],
        size=prepared.field.size,channels=prepared.field.channels,source=source,parameter=parameter)
    projection=prepared.project(rows,(np.zeros(count),np.zeros(count)),source=source,parameter=parameter)
    categories={name:tuple(np.asarray(v) for v in value) for name,value in projection['categories'].items()
                if name!='next_native_contact'}
    categories.update(source_constant=constant,coefficient_storage=storage,
                      second_unresolved_response=unresolved,**contacts)
    total=S.point(np.zeros(count))
    for value in categories.values():total=S.add(total,value)
    checked(total,(count,))
    return dict(law=LAW,source=source,parameter=parameter,original=prepared.original,
        first_projection=projection,coefficient_binding=V.record(coefficients),
        categories={k:V.record(v) for k,v in categories.items()},bounds=V.record(total),
        signs=['linear' if l>=0 else 'zero' if h<=0 else 'unresolved' for l,h in zip(*total)],
        source_factorization_required=True,one_sided_storage=True,zero_relaxation=False,
        native_reassociation=False,complete_decision=False,actual_future=False)
