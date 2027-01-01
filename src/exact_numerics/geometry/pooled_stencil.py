"""Exact boundary-aware aggregation of a complete zero-padded convolution.

This is a real coefficient identity. Native use additionally needs the complete
calibration/convolution/mean contact of the same source, not just class totals.
"""
from fractions import Fraction as Q
from .permutation_source import shift

LAW='complete-pooled-stencil-class-total/v1'


def classes(rows, cols, kernel):
    if type(kernel) is not int or kernel<1 or kernel%2!=1:
        raise ValueError('Complete odd stencil required')
    offsets=[(r,c) for r in range(-(kernel//2),kernel//2+1)
                   for c in range(-(kernel//2),kernel//2+1)]
    profiles=[shift(rows,cols,*o).sum(axis=0).tolist() for o in offsets]
    groups={}
    for site in range(rows*cols):
        profile=tuple(p[site] for p in profiles)
        groups.setdefault(profile,[]).append(site)
    return [dict(profile=list(p),sites=s) for p,s in groups.items()]


def coefficient_classes(weights, rows, cols, kernel):
    """weights[o][d][kernel-row-major] are exact supplied learned constants."""
    if not weights or not weights[0]:raise ValueError('Complete channel bindings required')
    d=len(weights[0]);extent=kernel*kernel
    if any(len(w)!=d or any(len(v)!=extent for v in w) for w in weights):
        raise ValueError('Complete channel and ordered kernel extent required')
    groups=classes(rows,cols,kernel);result=[]
    for g in groups:
        matrix=[[sum((Q(x)*bit for x,bit in zip(v,g['profile'])),Q(0)) for v in w] for w in weights]
        result.append(dict(**g,weights=matrix))
    return result


def ideal_sum(groups, totals, sites):
    """Public mathematical observation; does not claim native correspondence."""
    if len(groups)!=len(totals) or type(sites) is not int or sites<1:
        raise ValueError('One total per complete spatial class required')
    out=[Q(0)]*len(groups[0]['weights'])
    for g,z in zip(groups,totals):
        for i,row in enumerate(g['weights']):
            if len(row)!=len(z):raise ValueError('Complete input channels required')
            out[i]+=sum((w*Q(x) for w,x in zip(row,z)),Q(0))/sites
    return out
