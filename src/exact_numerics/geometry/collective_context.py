"""Exact collective controller composition under admitted test-sign bounds.

This proves coefficient identities with shared native contacts. It neither
authenticates a source family nor reassociates a native numerical execution.
The source-bound caller must establish the supplied test enclosures.
"""
from fractions import Fraction as Q
try:
    from ..construct import function_identity as P
except ImportError:
    P = None  # type: ignore[assignment]

LAW='shared-context-affine-hinge-composition/v1'


def partition(bounds):
    zero=[];positive=[];hinges=[]
    for j,pair in enumerate(bounds):
        if len(pair)!=2:raise ValueError('Complete ordered test bounds required')
        lo,hi=map(Q,pair)
        if lo>hi:raise ValueError('Reversed source test enclosure')
        if hi<=0:zero.append(j)
        elif lo>=0:positive.append(j)
        else:hinges.append(j)
    return dict(zero=zero,positive=positive,hinges=hinges)


def verify_partition(bounds,claimed):
    if partition(bounds)!=claimed:raise ValueError('Required test-sign premises are not established')
    return claimed


def compose(first,bias,second,offset,bounds):
    a=tuple(tuple(map(Q,row)) for row in first);b=tuple(map(Q,bias))
    w=tuple(tuple(map(Q,row)) for row in second);o=tuple(map(Q,offset))
    if not a or not a[0] or len(a)!=len(b) or len(bounds)!=len(a):
        raise ValueError('Complete first projection and admitted tests required')
    if any(len(row)!=len(a[0]) for row in a) or not w or len(w)!=len(o) or any(len(row)!=len(a) for row in w):
        raise ValueError('Complete common controller projection extents required')
    roles=partition(bounds);active=roles['positive'];hinges=roles['hinges']
    return dict(law=LAW,first_extent=len(a[0]),second_extent=len(a),outputs=len(w),partition=roles,
                linear=[[sum((row[j]*a[j][k] for j in active),Q(0)) for k in range(len(a[0]))] for row in w],
                bias=[v+sum((row[j]*b[j] for j in active),Q(0)) for row,v in zip(w,o)],
                hinge_rows=[dict(index=j,coefficients=list(a[j]),bias=b[j],contact=f'test-contact:{j}') for j in hinges],
                hinge_weights=[[row[j] for j in hinges] for row in w],
                test_contact_weights=[[row[j] for j in active] for row in w],
                joint_contacts=[f'joint-contact:{j}' for j in range(len(w))],
                native_extents_preserved=True,source_admission_granted=False,native_reassociation_permitted=False)


def atom(name):return {(name,):Q(1)}


def affine(coefficients,values,bias=0):
    if len(coefficients)!=len(values):raise ValueError('Complete shared affine arguments required')
    out=P.constant(Q(bias))
    for c,v in zip(coefficients,values):out=P.add(out,P.multiply(P.constant(Q(c)),v))
    return out


def expression(composition,index,mean):
    """Exact lifted expression; each hinge retains its source argument law."""
    if not 0<=index<composition['outputs'] or len(mean)!=composition['first_extent']:
        raise ValueError('Common mean or controller output extent differs')
    out=affine(composition['linear'][index],mean,composition['bias'][index])
    out=P.add(out,affine(composition['hinge_weights'][index],
                        [atom('hinge:'+str(j)) for j in composition['partition']['hinges']]))
    out=P.add(out,affine(composition['test_contact_weights'][index],
                        [atom('test-contact:'+str(j)) for j in composition['partition']['positive']]))
    return P.add(out,atom(composition['joint_contacts'][index]))
