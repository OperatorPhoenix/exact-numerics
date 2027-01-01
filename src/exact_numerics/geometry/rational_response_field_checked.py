"""Complete-boundary admission for the immutable RF proof implementation.

All admitted mathematics is inherited unchanged. This companion rejects
truncated/malformed reuse packets and undeclared native contact channels.
"""
from fractions import Fraction as Q
from . import rational_response_field as F
from .signed_hinge_allocation import need

LAW=F.LAW
CONTACTS={'product','offset_add','skip_add'}


class Field(F.Field):
    def __init__(self,skip,proposal,control,kernels,radii,contacts):
        need(set(contacts)==CONTACTS,'Exactly the admitted ordered update contacts are required')
        need(set(radii)=={'skip','proposal','control'},'Exactly the admitted source boundary radii are required')
        super().__init__(skip,proposal,control,kernels,radii,contacts)

    def expand_conditioned(self,original,skip,proposal,control,gain_discrepancy,contacts,*,source,parameter):
        need(set(contacts)==CONTACTS,'Changed or missing ordered contact channel')
        return super().expand_conditioned(original,skip,proposal,control,gain_discrepancy,contacts,
                                         source=source,parameter=parameter)

    def contract_conditioned(self,terms,bias,expansion,certificate,*,source,parameter,contact=0):
        need(len(expansion['numerators'])==self.size and len(expansion['denominators'])==self.channels,
             'Complete numerator field and shared denominator bank required')
        need(all(Q(d)>0 for d in expansion['denominators']),'Every shared denominator must be positive')
        need(len(certificate['guards'])==self.size and
             [g['index'] for g in certificate['guards']]==list(range(self.size)),
             'Complete ordered source response guard cover required')
        need(len(certificate['original'])==2,'Complete original interval required')
        lo,hi=map(Q,certificate['original'])
        need(self.knots[0]<=lo<hi<=self.knots[-1],'Consumer interval exceeds the admitted original family')
        return super().contract_conditioned(terms,bias,expansion,certificate,source=source,
                                           parameter=parameter,contact=contact)
