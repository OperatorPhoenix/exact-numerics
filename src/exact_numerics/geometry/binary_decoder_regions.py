"""Whole-region pullback under an explicitly supplied uniform decoder law.

The geometry owner proves the finite disjunction/obstructions. Its caller must
authenticate the source bands, necessary boundary counts and exact terminal
procedure. A feasible continuous relaxation is never a source witness.
"""
from fractions import Fraction as Q
from . import exact_affine_feasibility as A

LAW='uniform-binary-decoder-region-pullback/v1'


def admitted(region,dimension):
    A.need(type(region)is dict and set(region)=={'coordinates','bounds','rows'},'Complete typed decoder region required')
    axes=region['coordinates'];bounds=region['bounds']
    A.need(type(axes)is list and axes and all(type(j)is int and 0<=j<dimension for j in axes)
           and axes==sorted(set(axes)),'Ordered distinct decoder coordinates required')
    A.need(type(bounds)is list and len(bounds)==len(axes),'Every declared coordinate requires an explicit closed box')
    clean=[]
    for interval in bounds:
        A.need(type(interval)is list and len(interval)==2,'Two exact closed bounds required')
        lo,hi=map(A.number,interval);A.need(lo<=hi,'Reversed decoder interval')
        clean.append([str(lo),str(hi)])
    return dict(coordinates=axes.copy(),bounds=clean,rows=A.admitted(region['rows'],len(axes)))


def contains(region,point):
    xs=[A.number(point[j]) for j in region['coordinates']]
    if any(not Q(lo)<=x<=Q(hi) for x,(lo,hi) in zip(xs,region['bounds'])):return False
    for row in region['rows']:
        v=Q(row['bias'])+sum(Q(w)*x for w,x in zip(row['coefficients'],xs))
        if not (v>0 if row['strict'] else v>=0):return False
    return True


def cover(errors,region,counts,terminal,*,node_budget=256,row_budget=20000,pair_budget=200000):
    eta=list(map(A.number,errors));n=len(eta)
    A.need(n>0 and all(0<=e<Q(1,2) for e in eta),'Uniform disjoint decoder bands required')
    region=admitted(region,n)
    A.need(type(node_budget)is int and node_budget>0,'Positive finite proof-tree budget required')
    A.need(type(row_budget)is int and row_budget>0 and type(pair_budget)is int and pair_budget>=0,
           'Explicit exact-affine work budgets required')
    A.need(callable(terminal),'An authenticated exact native/encoder terminal procedure is required')
    for c in counts:
        A.need(type(c)is dict and set(c)=={'coordinates','lower','upper','origin'},'Typed original boundary count required')
        js=c['coordinates'];lo,hi=c['lower'],c['upper']
        A.need(type(js)is list and js and js==sorted(set(js)) and all(type(j)is int and 0<=j<n for j in js),
               'Count must retain distinct SAME original bits')
        A.need(type(lo)is int and type(hi)is int and 0<=lo<=hi<=len(js) and type(c['origin'])is str,
               'Exact original count bounds required')
    boxes=[(-e,1+e) for e in eta]
    for j,(lo,hi) in zip(region['coordinates'],region['bounds']):boxes[j]=(Q(lo),Q(hi))
    work=dict(nodes=0,splits=0,band_forcings=0,count_forcings=0,affine_calls=0,terminal_calls=0)
    members=[];nodes=[]

    def visit(inherited):
        if work['nodes']>=node_budget:
            return dict(status='OPEN',reason='proof-tree node budget',assignment=''.join('?' if v is None else str(v) for v in inherited))
        work['nodes']+=1;number=len(nodes);record=dict(node=number,steps=[]);nodes.append(record)
        bits=inherited.copy()
        def finish(status,**kw):
            record.update(status=status,assignment=''.join('?' if v is None else str(v) for v in bits),**kw)
            return dict(node=number,status=status)
        changed=True
        while changed:
            changed=False
            for j,(lo,hi) in enumerate(boxes):
                options=[v for v in (0,1) if (bits[j] is None or bits[j]==v)
                         and max(lo,v-eta[j])<=min(hi,v+eta[j])]
                if not options:return finish('EMPTY',reason='disjoint-source-bands',coordinate=j)
                if bits[j] is None and len(options)==1:
                    bits[j]=options[0];changed=True;work['band_forcings']+=1
                    record['steps'].append(dict(band=j,value=bits[j]))
            for ci,c in enumerate(counts):
                ones=sum(bits[j]==1 for j in c['coordinates']);unknown=[j for j in c['coordinates'] if bits[j] is None]
                if ones>c['upper'] or ones+len(unknown)<c['lower']:
                    return finish('EMPTY',reason='same-original-count',count=ci,ones=ones,unknown=unknown)
                force=0 if ones==c['upper'] else 1 if ones+len(unknown)==c['lower'] else None
                if unknown and force is not None:
                    for j in unknown:bits[j]=force
                    changed=True;work['count_forcings']+=len(unknown)
                    record['steps'].append(dict(count=ci,coordinates=unknown,value=force))
        if region['rows']:
            # Eliminate only coordinates occurring in the supplied rows. The
            # independent remaining boxes have already been checked above.
            positions=[i for i in range(len(region['coordinates'])) if any(Q(r['coefficients'][i]) for r in region['rows'])]
            selected=[region['coordinates'][i] for i in positions];dim=max(1,len(positions))
            rows=[dict(coefficients=[r['coefficients'][i] for i in positions] or ['0'],bias=r['bias'],strict=r['strict'],origin=r['origin']) for r in region['rows']]
            for i,j in enumerate(selected):
                lo,hi=boxes[j]
                if bits[j] is not None:lo=max(lo,bits[j]-eta[j]);hi=min(hi,bits[j]+eta[j])
                unit=['0']*dim;unit[i]='1'
                rows.append(dict(coefficients=unit,bias=str(-lo),strict=False,origin='source-band-lower:'+str(j)))
                unit=['0']*dim;unit[i]='-1'
                rows.append(dict(coefficients=unit,bias=str(hi),strict=False,origin='source-band-upper:'+str(j)))
            receipt=A.certify(rows,dim,row_budget=row_budget,pair_budget=pair_budget);work['affine_calls']+=1
            record['affine']=dict(coordinates=selected,receipt=receipt)
            if receipt['status']=='EMPTY':return finish('EMPTY',reason='same-decoder-affine-obstruction')
            if receipt['status']=='UNRESOLVED':return finish('OPEN',reason='exact-affine budget')
        if all(v is not None for v in bits):
            work['terminal_calls']+=1;answer=terminal(bits,region)
            A.need(type(answer)is dict and answer.get('status') in ('EMPTY','MEMBER'),'Exact terminal must return source witness or exclusion')
            record['terminal']=answer
            if answer['status']=='MEMBER':members.append(number)
            return finish(answer['status'],reason='complete-original-terminal')
        axis=next((j for j in region['coordinates'] if bits[j] is None),None)
        if axis is None:return finish('OPEN',reason='region leaves original coordinates unconditioned')
        work['splits']+=1;children=[]
        for value in (0,1):
            child=bits.copy();child[axis]=value;children.append(visit(child))
        return finish('OPEN' if any(c['status']=='OPEN' for c in children) else
                      'MEMBER' if any(c['status']=='MEMBER' for c in children) else 'EMPTY',
                      split=axis,children=children)

    root=visit([None]*n);complete=root['status']!='OPEN'
    answer=dict(law=LAW,region=region,uniform_error_bounds=list(map(str,eta)),original_counts=counts,
        status='EMPTY' if complete and not members else 'COMPLETE' if complete else 'INCOMPLETE',
        requested_region_covered=complete,has_source_witness=bool(members),root=root,nodes=nodes,member_nodes=members,
        work=work,budgets=dict(nodes=node_budget,rows=row_budget,pairs=pair_budget),
        premises='authenticated SAME-source decoder inequality, necessary original counts and exact terminal procedure',
        relaxations='closed decoder error bands and affine feasibility are necessary only; positive leaves use actual native execution',
        whole_model_domain_covered=False,actual_future_guarantee=False)
    answer['id']='binary-decoder-region-'+A.digest(answer);return answer
