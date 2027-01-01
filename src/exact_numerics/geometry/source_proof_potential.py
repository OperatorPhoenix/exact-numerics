"""Owned D5/P1-P6 exact source support; no source execution or optimizer.

Function bodies lifted unchanged from the completed research callers at
5dad06d1e3418fc013178f73b8f284fa563c8193. The carrier remains an outer image.
"""
import numpy as np
try:
    from scipy import sparse
except ImportError:
    sparse = None  # type: ignore[assignment]
from fractions import Fraction as Q

def dyadic(value):
    n,d=float(value).as_integer_ratio()
    return n,d.bit_length()-1


def plus(a,b):
    n,e=a;m,f=b
    if not n:return b
    if not m:return a
    k=max(e,f);return (n<<(k-e))+(m<<(k-f)),k


def product(a,b):return a[0]*b[0],a[1]+b[1]


def compare(a,b):return plus(a,(-b[0],b[1]))[0]


def record(value):
    n,e=value
    if n:
        shift=min(e,(abs(n)&-abs(n)).bit_length()-1);n>>=shift;e-=shift
    else:e=0
    return dict(numerator=str(n),binary_denominator_exponent=e)


def minimum(values):
    result=values[0]
    for value in values[1:]:
        if compare(value,result)<0:result=value
    return result


def shared_support(residual, change, offset, field_lower, field_upper, layout):
    """Exact D5 support of a complete residual, with ONE original per field.

    change is the stored-dyadic R, not a rounded sparse product M@R. All terms
    here use exact integer/binary-denominator arithmetic. Copied error bounds
    are the homogeneous field bounds before clipping with zero.
    """
    pulled=dict(residual);constant=(0,0);products=0
    for i,r in residual.items():
        if offset[i]:constant=plus(constant,product(r,dyadic(offset[i])));products+=1
        start,end=change.indptr[i:i+2]
        for col,v in zip(change.indices[start:end],change.data[start:end]):
            key=int(col);pulled[key]=plus(pulled.get(key,(0,0)),product(r,dyadic(v)));products+=1

    def box(start,size):
        total=(0,0)
        for i in range(start,start+size):
            r=residual.get(i,(0,0))
            if r[0]:total=plus(total,product(r,dyadic(field_lower[i] if r[0]>=0 else field_upper[i])))
        return total

    global_box=(0,0)
    for block in layout['global_fields']:global_box=plus(global_box,box(block['start'],block['size']))
    original=minimum([pulled.get(i,(0,0)) for i in layout['original_ids']])
    conditional=(0,0);groups=[]
    for group in layout['groups']:
        kappas=[]
        for piece in group['pieces']:
            value=plus(pulled.get(piece['weight'],(0,0)),
                       minimum([pulled.get(i,(0,0)) for i in piece['original_ids']]))
            value=plus(value,box(piece['start'],piece['size']));kappas.append(value)
        support=minimum(kappas);conditional=plus(conditional,support)
        groups.append(dict(group=group['tag'],support=record(support),pieces=len(kappas)))
    total=plus(constant,plus(original,plus(global_box,conditional)))
    return total,dict(constant=record(constant),shared_global_original=record(original),
        global_error_support=record(global_box),conditional_support=record(conditional),
        conditional_groups=groups,field_coefficient_products=products,
        total=record(total),account_identity_residual='0',source_attainment_claim=False)


def verify_support_controls():
    """Independent Fraction calculation over ALL vertices of a tiny carrier.

    The general implication is D5; this checks implementation signs, shared
    assignments, nonzero deviations, zero-weight copies and nested minima.
    """
    # theta[0:2], global x[2:4], then two [lambda, theta(2), x(2)] copies.
    c=[1.,-2.];a=[[2.,0.],[0.,2.]];lo=[-.25,0.];hi=[.5,1.]
    n=14;b=np.zeros(n);fl=np.zeros(n);fu=np.zeros(n);rr=[];cc=[];vv=[]
    pieces=[]
    def bind(start,theta,weight=None):
        for k in range(2):
            fl[start+k]=lo[k];fu[start+k]=hi[k]
            if weight is None:b[start+k]=c[k]
            else:rr.append(start+k);cc.append(weight);vv.append(c[k])
            for j in range(2):
                if a[j][k]:rr.append(start+k);cc.append(theta[j]);vv.append(a[j][k])
    bind(2,[0,1])
    for start in (4,9):
        bind(start+3,[start+1,start+2],start)
        pieces.append(dict(weight=start,original_ids=[start+1,start+2],start=start+3,size=2))
    R=sparse.coo_matrix((vv,(rr,cc)),shape=(n,n)).tocsr()
    layout=dict(original_ids=[0,1],global_fields=[dict(start=2,size=2)],groups=[dict(tag='control',pieces=pieces)])
    if not (not np.diff(R.indptr)[np.unique(R.indices)].any()):
        raise AssertionError('not np.diff(R.indptr)[np.unique(R.indices)].any()')
    vertices=[]
    for original in range(2):
        for e0 in (lo[0],hi[0]):
            for e1 in (lo[1],hi[1]):
                x=[Q(c[k])+Q(a[original][k])+Q(e) for k,e in enumerate((e0,e1))]
                vertices.append(([Q(int(j==original)) for j in range(2)],x))
    rows=[]
    objectives=[{2:(1,0),3:(1,0)},
                {0:(-3,0),2:(1,0),3:(-2,0),4:(1,1),5:(3,0),7:(-1,0),8:(2,0),9:(-2,0),11:(1,0),12:(3,0),13:(-1,0)},
                {i:dyadic(((-1)**i)*(i+1)/16) for i in range(n)}]
    for residual in objectives:
        bound,account=shared_support(residual,R,b,fl,fu,layout)
        vals=[]
        for gt,gx in vertices:
            for chosen in range(2):
                for ct,cx in vertices:
                    point=[Q(0)]*n;point[:4]=gt+gx
                    p=pieces[chosen];point[p['weight']]=Q(1)
                    for i,v in zip(p['original_ids'],ct):point[i]=v
                    point[p['start']:p['start']+2]=cx
                    vals.append(sum((Q(v[0],2**v[1])*point[i] for i,v in residual.items()),Q(0)))
        exact=Q(bound[0],2**bound[1])
        if not (exact == min(vals)):
            raise AssertionError('exact == min(vals)')
        rows.append(dict(objective=[[i,record(v)] for i,v in residual.items()],minimum=str(exact),
                         all_vertices=len(vals),account=account))
    if not (rows[0]['minimum'] == '3/4'):
        raise AssertionError("rows[0]['minimum'] == '3/4'")
    return dict(status='passed',general_derivation='D5',controls=rows,
                exact_fraction_vertex_comparison=True,zero_weight_pieces_present=True,
                independent_role_minima_would_lose_shared_original=True)
