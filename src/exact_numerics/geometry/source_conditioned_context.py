"""C3 exact response consolidation under admitted common-original supports.

The caller owns source admission and bounds. One count-one original assignment
is shared by every call. Unresolved responses remain actual source functions;
this is not a native execution replacement or independent branch admission.
"""
from fractions import Fraction as Q
try:
    from ..construct import function_identity as P
except ImportError:
    P = None  # type: ignore[assignment]
from . import collective_context as C, source_context_preimage as G

LAW='common-original-partial-response-consolidation/v1'


def indicator(indices, atoms):
    atoms=tuple(atoms);chosen=set(indices)
    if not atoms or len(set(atoms))!=len(atoms) or not chosen<=set(range(len(atoms))):
        raise ValueError('Complete distinct count-one original coordinates required')
    complement=set(range(len(atoms)))-chosen
    selected,sign,answer=(complement,-1,P.constant(1)) if len(complement)<len(chosen) else (chosen,1,{})
    for j in sorted(selected):answer=P.add(answer,C.atom(atoms[j]),sign)
    return answer


def response(test, actual_response, bounds, original_atoms):
    atoms=tuple(original_atoms);bounds=tuple(tuple(map(Q,p)) for p in bounds)
    if len(bounds)!=len(atoms) or any(len(p)!=2 or p[0]>p[1] for p in bounds):
        raise ValueError('Complete consistent original-conditioned test supports required')
    groups=dict(zero=[],linear=[],unresolved=[])
    for j,(lo,hi) in enumerate(bounds):
        groups['zero' if hi<=0 else 'linear' if lo>=0 else 'unresolved'].append(j)
    linear=indicator(groups['linear'],atoms);unresolved=indicator(groups['unresolved'],atoms)
    value=P.add(P.multiply(linear,test),P.multiply(unresolved,actual_response))
    strict=G.partition([p[0] for p in bounds],[p[1] for p in bounds])
    return dict(law=LAW,expression=value,linear_selector=linear,unresolved_selector=unresolved,
        functional_partition=groups,strict_partition=strict,
        actual_response_retained=bool(groups['unresolved']),source_admission_granted=False,
        native_reassociation_permitted=False)
