"""Exact mixed strict/weak affine feasibility on one original rational space.

The owned polyhedral row normalizer preserves orientation. Elimination carries
nonnegative original-row combinations, including strictness. No floating solver
or independently relaxed internal variable supplies a witness. Budget exhaustion
is UNRESOLVED. Applicability to a native model remains the caller's obligation.
"""
from fractions import Fraction as Q
from hashlib import sha256
import json
from .exact_polyhedral import canonical_oriented_row_nd

LAW='exact-mixed-affine-source-feasibility/v1'


def need(ok,message):
    if not ok:raise ValueError(message)


def number(value):
    need(type(value)is int or isinstance(value,(str,Q)),'Explicit rational coefficient required; floating arithmetic is not admitted')
    return Q(value)


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def admitted(rows,dimension):
    need(type(dimension)is int and dimension>0,'Positive original-space dimension required')
    need(isinstance(rows,(list,tuple)),'Constraint roster required')
    result=[]
    for row in rows:
        need(isinstance(row,dict) and set(row)<={'coefficients','bias','strict','origin'}
             and {'coefficients','bias','strict'}<=set(row),'Complete typed affine row required')
        need(len(row['coefficients'])==dimension and type(row['strict'])is bool,'Shared original extent or strictness differs')
        need('origin' not in row or isinstance(row['origin'],str),'Origin is a label, not executable metadata')
        result.append(dict(coefficients=list(map(str,map(number,row['coefficients']))),bias=str(number(row['bias'])),
                           strict=row['strict'],origin=row.get('origin','')))
    return result


def source_id(rows,dimension):return 'affine-original-system-'+digest(dict(dimension=dimension,rows=rows))


def _normalize(body,strict,provenance):
    if any(body):
        normalized=canonical_oriented_row_nd(body,dimension=len(body))
        i=next(i for i,v in enumerate(body) if v);scale=normalized[i]/body[i]
        need(scale>0 and all(a*scale==b for a,b in zip(body,normalized)),'Owned normalization changed row orientation')
        body=normalized;provenance={i:q*scale for i,q in provenance.items() if q}
    return dict(body=tuple(body),strict=strict,provenance=provenance)


def _seal(value):
    value['id']='affine-feasibility-'+digest(value);return value


def certify(rows,dimension,*,row_budget=20000,pair_budget=200000):
    rows=admitted(rows,dimension)
    need(type(row_budget)is int and row_budget>0 and type(pair_budget)is int and pair_budget>=0,'Explicit finite work budgets required')
    work=dict(input_rows=len(rows),eliminated_variables=0,generated_pairs=0,peak_rows=0,duplicates_removed=0,tautologies_removed=0)
    base=dict(schema=LAW,source=source_id(rows,dimension),dimension=dimension,rows=rows,
              arithmetic='exact rational affine system; no native or nonlinear admission inferred',
              work=work,original_model_queries=0)
    def unresolved(reason):
        return _seal(dict(base,status='UNRESOLVED',reason=reason,certificate=None))
    def empty(row):
        answer=_seal(dict(base,status='EMPTY',certificate=dict(
            nonnegative_original_combination=[[i,str(w)] for i,w in sorted(row['provenance'].items()) if w],
            constant=str(row['body'][-1]),strict=row['strict'])))
        verify(rows,dimension,answer)
        return answer
    def compress(current):
        by={}
        for row in current:
            body=row['body']
            if not any(body[:-1]):
                if body[-1]<0 or (body[-1]==0 and row['strict']):return None,row
                work['tautologies_removed']+=1;continue
            if body in by:
                work['duplicates_removed']+=1
                if row['strict']:by[body]=row
            else:by[body]=row
        result=list(by.values());work['peak_rows']=max(work['peak_rows'],len(result))
        return result,None
    current=[_normalize(tuple(map(Q,r['coefficients']))+(Q(r['bias']),),r['strict'],{i:Q(1)}) for i,r in enumerate(rows)]
    current,conflict=compress(current)
    if conflict:return empty(conflict)
    if len(current)>row_budget:return unresolved('initial row budget')
    remaining=set(range(dimension));steps=[]
    while remaining:
        # Work ordering only. It supplies no sign, feasibility or source answer.
        def cost(axis):
            return (sum(r['body'][axis]>0 for r in current)*sum(r['body'][axis]<0 for r in current),axis)
        axis=min(remaining,key=cost);remaining.remove(axis);steps.append((axis,current))
        positive=[r for r in current if r['body'][axis]>0]
        negative=[r for r in current if r['body'][axis]<0]
        next_rows=[r for r in current if r['body'][axis]==0]
        for p in positive:
            for n in negative:
                if work['generated_pairs']>=pair_budget:return unresolved('elimination pair budget')
                a=-n['body'][axis];b=p['body'][axis]
                body=tuple(a*u+b*v for u,v in zip(p['body'],n['body']))
                provenance={i:a*p['provenance'].get(i,0)+b*n['provenance'].get(i,0)
                            for i in set(p['provenance'])|set(n['provenance'])}
                next_rows.append(_normalize(body,p['strict'] or n['strict'],provenance))
                work['generated_pairs']+=1
                if len(next_rows)>row_budget:
                    next_rows,conflict=compress(next_rows)
                    if conflict:return empty(conflict)
                    if len(next_rows)>row_budget:return unresolved('retained row budget')
        current,conflict=compress(next_rows);work['eliminated_variables']+=1
        if conflict:return empty(conflict)
    point=[Q(0)]*dimension
    for axis,current in reversed(steps):
        lower=[];upper=[]
        for row in current:
            a=row['body'][axis]
            if not a:continue
            rest=row['body'][-1]+sum(w*x for i,(w,x) in enumerate(zip(row['body'][:-1],point)) if i!=axis)
            (lower if a>0 else upper).append((-rest/a,row['strict']))
        lo=max((x for x,_ in lower),default=None);hi=min((x for x,_ in upper),default=None)
        if lo is None:point[axis]=hi-1 if hi is not None else Q(0)
        elif hi is None:point[axis]=lo+1
        elif lo<hi:point[axis]=(lo+hi)/2
        else:
            need(lo==hi and not any(strict and value==lo for value,strict in lower+upper),
                 'Elimination/back-substitution identity failed')
            point[axis]=lo
    answer=_seal(dict(base,status='FEASIBLE',certificate=dict(witness=list(map(str,point)))))
    verify(rows,dimension,answer)
    return answer


def verify(rows,dimension,receipt):
    rows=admitted(rows,dimension)
    need(receipt['schema']==LAW and receipt['source']==source_id(rows,dimension)
         and receipt['dimension']==dimension and receipt['rows']==rows,'Different original source system')
    need(receipt['id']=='affine-feasibility-'+digest({k:v for k,v in receipt.items() if k!='id'}),'Changed feasibility receipt')
    status=receipt['status'];certificate=receipt['certificate']
    if status=='FEASIBLE':
        need(set(certificate)=={'witness'} and len(certificate['witness'])==dimension,'Complete original witness required')
        point=list(map(number,certificate['witness']))
        for row in rows:
            value=Q(row['bias'])+sum(Q(w)*x for w,x in zip(row['coefficients'],point))
            need(value>0 if row['strict'] else value>=0,'Original witness violates a retained source/tie requirement')
    elif status=='EMPTY':
        need(set(certificate)=={'nonnegative_original_combination','constant','strict'},'Original-row obstruction required')
        total=[Q(0)]*(dimension+1);strict=False;seen=set()
        for i,weight in certificate['nonnegative_original_combination']:
            need(type(i)is int and 0<=i<len(rows) and i not in seen,'Invalid or repeated obstruction row')
            seen.add(i);w=number(weight);need(w>0,'Obstruction weights must be positive')
            row=rows[i];values=list(map(Q,row['coefficients']))+[Q(row['bias'])]
            total=[x+w*y for x,y in zip(total,values)];strict|=row['strict']
        need(bool(seen) and not any(total[:-1]),'Obstruction did not eliminate the SAME original variables')
        need(total[-1]==number(certificate['constant']) and strict==certificate['strict'],'Changed obstruction constant/strictness')
        need(total[-1]<0 or (total[-1]==0 and strict),'Combination is not contradictory')
    else:
        need(status=='UNRESOLVED' and certificate is None,'Unresolved search must not carry a feasibility verdict')
    return dict(status=status,proved=status!='UNRESOLVED',source=receipt['source'],original_model_queries=0)
