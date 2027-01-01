"""Complete dense proof-row storage for the owned rational-field reader.

Coefficient intervals enclose a source-bound map; they are not source admission.
In RF-K use, point coefficients are exact stored dyadics, with the separate
one-sided storage allowance retained by the caller. No source point evaluator.
"""
import numpy as np
from . import rational_response_projection as V,shared_response_pullback as T


class Rows(V.Rows):
    def __init__(self,coefficients,*,channels,source,parameter,bias=None):
        shape=np.shape(coefficients[0]);T.need(len(shape)==2 and shape[0]>0 and shape[1]>0,'Complete nonempty dense row map required')
        self.weights=T.checked(coefficients,shape);self.count,self.size=shape
        T.need(type(channels)is int and channels>0 and self.size%channels==0,'Complete channel extent required')
        T.need(isinstance(source,str) and source and isinstance(parameter,str) and parameter,'Source and common assignment required')
        self.channels,self.extent,self.source,self.parameter=channels,self.size//channels,source,parameter
        self.absolute=V.S.point(V.S.magnitude(self.weights))
        self.bias=V.S.point(np.zeros(self.count)) if bias is None else T.checked(bias,(self.count,))
        self.coefficients=int(((self.weights[0]!=0)|(self.weights[1]!=0)).sum());self.exact=None

    def channels_project(self,values,*,absolute=False):
        T.need(len(values)==2 and np.ndim(values[0])==2,'Complete coefficient field required')
        values=T.checked(values,np.shape(values[0]));T.need(values[0].shape[1]==self.size,'Source extent differs')
        v=tuple(x.reshape(x.shape[0],1,self.channels,self.extent) for x in values)
        weight=self.absolute if absolute else self.weights
        w=tuple(x.reshape(1,self.count,self.channels,self.extent) for x in weight)
        return V.S.sum_interval(V.S.mul(v,w))

    def point(self,*args,**kwargs):
        raise ValueError('Dense proof storage does not authenticate an exact source point map; use the source factorization')


def read(prepared,coefficients,constant,categories,*,source,parameter):
    """RF-J/K unchanged mathematics with dense exact-dyadic nominee storage."""
    prepared.field.check(source,parameter);count=np.shape(coefficients[0])[0]
    nominal,storage=T.lower_storage(coefficients,T.positive_upper(prepared))
    rows=Rows(V.S.point(nominal),channels=prepared.field.channels,source=source,parameter=parameter)
    projection=prepared.project(rows,V.S.point(np.zeros(count)),source=source,parameter=parameter)
    parts={k:tuple(np.asarray(v) for v in pair) for k,pair in projection['categories'].items() if k!='next_native_contact'}
    T.need(not set(parts)&set(categories),'Source category would be overwritten')
    parts.update(source_constant=T.checked(constant,(count,)),coefficient_storage=storage,
                 **{k:T.checked(v,(count,)) for k,v in categories.items()})
    total=V.S.point(np.zeros(count))
    for v in parts.values():total=V.S.add(total,v)
    return dict(law='complete-joined-refinement-consumer/v1',source=source,parameter=parameter,original=prepared.original,
        first_projection=projection,categories={k:V.record(v) for k,v in parts.items()},bounds=V.record(total),
        signs=['linear' if l>=0 else 'zero' if h<=0 else 'unresolved' for l,h in zip(*total)],
        source_factorization_required=True,one_sided_coefficient_storage=True,zero_relaxation=False,
        native_execution=0,complete_decision=False,actual_future=False)
