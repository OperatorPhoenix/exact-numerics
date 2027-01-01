"""Checked integer feasibility for the owned symbolic native-cell predicates.

Native ranks, half ranks and parity are integers, never real-valued stand-ins
for learned values. LP only nominates exact rational obstructions or splits.
Complete integer splits and independently replayed contractions justify an
exclusion. Source correspondence is supplied by the native cell binding.
"""
from fractions import Fraction as Q
from math import floor,gcd,lcm
from time import perf_counter
from . import native_linear_relaxation as L
try:
    from .topology_recovery_graph import digest,need
except ImportError:
    digest = None  # type: ignore[assignment]
    need = None  # type: ignore[assignment]

LAW='checked-native-integer-cell-search/v1'
CONDITION_LAW='source-native-rank-exclusion/v1'


def validate(system):
    ds=system['domains'];rows=system['rows']
    need(ds and isinstance(rows,list),'Complete integer domains and rows required')
    need(all(isinstance(n,str) and len(d)==2 and all(type(v)is int for v in d) and d[0]<=d[1] for n,d in ds.items()),'Finite ordered integer domains required')
    for r in rows:
        need(set(r)=={'coefficients','bias','strict'} and r['strict'] is False,'Clear integer strictness before search')
        need(type(r['bias'])is int and all(n in ds and type(c)is int for n,c in r['coefficients'].items()),'Exact integer source coefficients required')
    normalized=[]
    for r in rows:
        g=gcd(*r['coefficients'].values()) or 1
        normalized.append(dict(coefficients={n:c//g for n,c in r['coefficients'].items() if c},bias=r['bias']//g,strict=False))
    return {n:tuple(ds[n]) for n in sorted(ds)},normalized


def membership(system,a):
    ds,rows=validate(system)
    return (set(a)==set(ds) and all(type(a[n])is int and lo<=a[n]<=hi for n,(lo,hi) in ds.items()) and
        all(r['bias']+sum(c*a[n] for n,c in r['coefficients'].items())>=0 for r in rows))


def _equality_pairs(rows):
    """Reuse the nomination owner's exact opposite-row convention."""
    pairs=[];i=0
    while i+1<len(rows):
        a,b=rows[i:i+2]
        if a['bias']==-b['bias'] and a['coefficients']=={n:-c for n,c in b['coefficients'].items()}:
            pairs.append(i);i+=2
        else:i+=1
    return pairs


def _substitute_units(ds,rows,choices,protected):
    """Apply nominated INTEGER substitutions, checking each proof premise.

    Every eliminated coordinate has a unit coefficient in an exact equality.
    Its replacement mentions only retained coordinates. Bounds are pulled back
    too: they remain HARD constraints if a subsequent LP uses artificial slack.
    Shared coordinates must be protected by the source-conjunction caller.
    """
    protected=set(protected);need(protected<=set(ds),'Unbound protected interface')
    pairs=set(_equality_pairs(rows));pivots=[n for i,n in choices];pivot_set=set(pivots)
    need(len(pivot_set)==len(pivots) and not (protected&pivot_set),'Repeated or protected pivot')
    need(len({i for i,n in choices})==len(choices),'Repeated pivot equation')
    eliminated={};removed=set();expansion=[]
    for i,n in choices:
        need(i in pairs and n in rows[i]['coefficients'],'Pivot lacks its exact opposite equation')
        e=rows[i];s=e['coefficients'][n]
        need(abs(s)==1,'Nonunit integer pivot requires a divisibility condition')
        form=dict(coefficients={v:-s*c for v,c in e['coefficients'].items() if v!=n},bias=-s*e['bias'])
        need(not(set(form['coefficients'])&pivot_set),'Simultaneous substitutions depend on a discarded coordinate')
        eliminated[n]=form;removed.update((i,i+1))
        expansion.append(dict(variable=n,equality=i,domain=list(ds[n]),**form))
    retained={n:list(d) for n,d in ds.items() if n not in eliminated}
    out=[];origins=[];hard=[];dropped=[]
    def keep(cs,b,origin,is_hard=False):
        cs={n:c for n,c in cs.items() if c};g=gcd(*cs.values()) or 1
        cs={n:c//g for n,c in cs.items()};b//=g
        lower=b+sum(min(c*a,c*z) for n,c in cs.items() for a,z in [retained[n]])
        if lower>=0:dropped.append(origin);return
        if is_hard:hard.append(len(out))
        out.append(dict(coefficients=cs,bias=b,strict=False));origins.append(origin)
    for i,e in enumerate(rows):
        if i in removed:continue
        cs=dict(e['coefficients']);b=e['bias']
        for n,c in list(cs.items()):
            if n not in eliminated:continue
            del cs[n];f=eliminated[n];b+=c*f['bias']
            for v,a in f['coefficients'].items():cs[v]=cs.get(v,0)+c*a
        keep(cs,b,dict(row=i))
    for n,f in eliminated.items():
        lo,hi=ds[n]
        keep(f['coefficients'],f['bias']-lo,dict(bound=n,side='lower'),True)
        keep({v:-c for v,c in f['coefficients'].items()},hi-f['bias'],dict(bound=n,side='upper'),True)
    return dict(law='exact-integer-unit-coordinate-replacement/v1',domains=retained,rows=out,
        expansion=expansion,protected=sorted(protected),origins=origins,hard_domain_rows=hard,
        box_true_rows=dropped,
        proof=['SourceEquationSubstitution.unit_eliminate','BoundarySupport.equivalence_of_record_expansions',
               'BoundarySupport.contextual_original_region_eq'],
        grade='Complete integer boundary-relation equivalence; source applicability inherited from the parent. Not a feasibility verdict.')


def reduce_units(system,*,protected=(),max_arity=4):
    """Nominate independent private leaf pivots from actual equality incidence.

    No source labels, scores or successful outcomes choose the pivots. Leaving
    an equation unselected changes cost, never admission or mathematical scope.
    """
    from collections import Counter
    need(type(max_arity)is int and max_arity>=1,'Positive explicit substitution arity required')
    ds,rows=validate(system);protected=set(protected);pairs=_equality_pairs(rows)
    eq_degree=Counter(n for i in pairs for n in rows[i]['coefficients'])
    degree=Counter(n for r in rows for n in r['coefficients'])
    choices=[]
    for i in pairs:
        e=rows[i]
        if len(e['coefficients'])>max_arity:continue
        ns=[n for n,c in e['coefficients'].items() if abs(c)==1 and n not in protected and eq_degree[n]==1]
        if ns:choices.append((i,min(ns,key=lambda n:(degree[n],n))))
    result=_substitute_units(ds,rows,choices,protected)
    result['input_sha256']=digest(system);result['nomination']=dict(kind='private-equality-leaves',max_arity=max_arity)
    return result


def verify_unit_reduction(system,reduced):
    """Replay the algebraic substitutions, without rerunning pivot selection."""
    need(reduced.get('input_sha256')==digest(system),'Changed integer source problem')
    ds,rows=validate(system)
    choices=[(e['equality'],e['variable']) for e in reduced['expansion']]
    rebuilt=_substitute_units(ds,rows,choices,reduced['protected'])
    need(all(reduced.get(k)==v for k,v in rebuilt.items()),'Changed exact replacement, boundary or domain')
    return dict(holds=True,eliminated=len(choices),remaining_variables=len(rebuilt['domains']),
        hard_domain_rows=len(rebuilt['hard_domain_rows']),source_feasibility_resolved=False)


def expand_units(reduced,assignment):
    """Restore all private words; membership still checks the original system."""
    need(set(assignment)==set(reduced['domains']) and all(type(v)is int for v in assignment.values()),
         'Complete integer retained assignment required')
    result=dict(assignment)
    for e in reduced['expansion']:
        result[e['variable']]=e['bias']+sum(c*assignment[n] for n,c in e['coefficients'].items())
    return result


def _unit_augmentation(system,protected):
    """Fixed-domain equations are premises, not newly guessed equalities."""
    ds,rows=validate(system)
    fixed={n:a for n,(a,b) in ds.items() if a==b and n not in protected}
    extra=[]
    for n,v in fixed.items():
        extra.extend([dict(coefficients={n:1},bias=-v,strict=False),
                      dict(coefficients={n:-1},bias=v,strict=False)])
    return dict(domains={n:list(d) for n,d in ds.items()},rows=[*rows,*extra]),fixed


def _connected_unit_choices(system,protected):
    """Nominate sparse independent pivots from the actual equality incidence."""
    from collections import Counter
    ds,rows=validate(system);degree=Counter(n for r in rows for n in r['coefficients'])
    candidates=[]
    for i in _equality_pairs(rows):
        e=rows[i]
        if len(e['coefficients'])>64:continue
        for n,c in e['coefficients'].items():
            if abs(c)==1 and n not in protected:
                candidates.append((len(e['coefficients']),degree[n],n,i))
    pivots=set();rhs=set();equations=set();choices=[]
    for _,_,n,i in sorted(candidates):
        if n in pivots or n in rhs or i in equations:continue
        other=set(rows[i]['coefficients'])-{n}
        if other&pivots:continue
        choices.append((i,n));pivots.add(n);rhs.update(other);equations.add(i)
    return choices


def eliminate_connected(system,*,protected=(),max_stages=32):
    """Compose owned unit replacements until the connected equalities stop.

    Each stage retains domain pullback and exact reverse expansion. Native
    source admission of extra input equalities is the caller's obligation;
    this algebra never promotes a relaxed factor to an exact source relation.
    A stage limit leaves an equivalent problem, not an exclusion.
    """
    ds,_=validate(system);protected=list(protected)
    need(len(set(protected))==len(protected) and set(protected)<=set(ds),
         'Distinct retained source coordinates required')
    need(type(max_stages)is int and max_stages>0,'Positive substitution-stage budget required')
    initial=digest(system);stages=[];start=perf_counter();current=system;empty=False
    for _ in range(max_stages):
        ds,rows=validate(current);contracted,bad=contract(rows,ds)
        stage=dict(input=digest(current),contractions={n:list(v) for n,v in contracted.items() if v!=ds[n]},conflict=bad)
        if bad is not None:
            stages.append(stage);empty=True;break
        tightened=dict(domains={n:list(v) for n,v in contracted.items()},rows=rows)
        augmented,fixed=_unit_augmentation(tightened,protected)
        selected=_connected_unit_choices(augmented,protected)
        stage.update(fixed=fixed,choices=selected)
        if not selected:
            current=tightened;stage['output']=digest(current);stages.append(stage);break
        ad,ar=validate(augmented)
        replacement=_substitute_units(ad,ar,selected,protected)
        replacement['input_sha256']=digest(augmented)
        checked=verify_unit_reduction(augmented,replacement)
        stage.update(replacement=replacement,verified=checked,output=digest(replacement))
        stages.append(stage);current=replacement
    return dict(law='owned-connected-unit-substitution-chain/v1',input=initial,
        status='excluded' if empty else 'reduced-unresolved',stages=stages,system=current,
        seconds=perf_counter()-start,protected=protected,
        counts=dict(stages=len(stages),variables=len(current['domains']),rows=len(current['rows']),
            removed=len(system['domains'])-len(current['domains']),conflicts=int(empty),
            varying=sum(a!=b for a,b in current['domains'].values())))


def verify_connected(system,result):
    """Check a complete chain without trusting pivot selection or its verdict."""
    ds,_=validate(system);protected=result.get('protected')
    need(result.get('law')=='owned-connected-unit-substitution-chain/v1' and
         result.get('input')==digest(system),'Changed connected source problem')
    need(isinstance(protected,list) and len(set(protected))==len(protected) and set(protected)<=set(ds),
         'Changed retained interface')
    stages=result.get('stages');need(isinstance(stages,list) and stages,'Explicit replacement chain required')
    current=system;empty=False
    for index,stage in enumerate(stages):
        need(stage.get('input')==digest(current),'Disconnected substitution chain')
        ds,rows=validate(current);contracted,bad=contract(rows,ds)
        need(stage.get('contractions')=={n:list(v) for n,v in contracted.items() if v!=ds[n]} and
             stage.get('conflict')==bad,'Unproved integer contraction')
        if bad is not None:
            need(index==len(stages)-1,'Unreachable stages after exclusion');empty=True;break
        tightened=dict(domains={n:list(v) for n,v in contracted.items()},rows=rows)
        augmented,fixed=_unit_augmentation(tightened,protected)
        need(fixed==stage.get('fixed') and isinstance(stage.get('choices'),list),'Changed fixed-domain premise')
        if not stage['choices']:
            need(index==len(stages)-1,'Unreachable stages after unchanged replacement');current=tightened
        else:
            replacement=stage['replacement']
            need(replacement['protected']==sorted(protected),'Replacement dropped the retained interface')
            need([(e['equality'],e['variable']) for e in replacement['expansion']]==[tuple(c) for c in stage['choices']],
                 'Changed pivot expansion')
            verify_unit_reduction(augmented,replacement);current=replacement
        need(digest(current)==stage.get('output'),'Changed substituted equations')
    need(result.get('status')==('excluded' if empty else 'reduced-unresolved') and current==result.get('system'),
         'Connected verdict exceeds the checked chain')
    return dict(holds=True,status=result['status'],stages=len(stages),
        proof=['SourceEquationSubstitution.unit_eliminate','SourceConstraintSearch.Exclusion.contract',
               'BoundarySupport.equivalence_of_record_expansions'],source_membership_proved=False)


def expand_connected(system,result,assignment):
    """Restore a checked integer witness; original source admission is separate."""
    verify_connected(system,result)
    need(result['status']=='reduced-unresolved' and membership(result['system'],assignment),
         'A complete satisfying retained assignment is required')
    actual=dict(assignment)
    for stage in reversed(result['stages']):
        if 'replacement' in stage:actual=expand_units(stage['replacement'],actual)
    need(membership(system,actual),'Restored assignment violates original equations')
    return actual


def contract(rows,initial):
    ds=dict(initial)
    for _ in range(64):
        changed=False
        for i,r in enumerate(rows):
            best=r['bias']+sum(max(c*v for v in ds[n]) for n,c in r['coefficients'].items())
            if best<0:return ds,i
            for n,c in r['coefficients'].items():
                if not c:continue
                lo,hi=ds[n];rest=best-max(c*lo,c*hi)
                new=(max(lo,-(rest//c)),hi) if c>0 else (lo,min(hi,(-rest)//c))
                need(new[0]<=new[1],'Integer contraction lost a feasible endpoint without a row conflict')
                changed|=new!=ds[n];ds[n]=new
        if not changed:break
    return ds,None


def check_weights(rows,ds,weights):
    return L.check_weighted_rows(rows,weights,lambda n:ds[n])


def verify_projection(system,result):
    """Check source-necessary integer bounds by excluding their complements.

    No optimum or native witness is asserted. Source binding is inherited
    from the exact system; unrelated originals/consumers are not discarded.
    """
    need(result.get('law')=='checked-integer-boundary-projection/v1' and
         result.get('system')==digest(system),'Changed integer projection source')
    ds,rows=validate(system);narrowed=dict(ds);seen=set()
    names=result['coordinates']
    need(isinstance(names,list) and len(names)==len(set(names)) and all(n in ds for n in names),
         'Projection must name distinct admitted coordinates')
    for bound in result['bounds']:
        n,sign=bound['word'],bound['sign']
        need(n in names and type(sign)is int and sign in (-1,1) and (n,sign) not in seen,
             'Repeated or foreign projected direction')
        seen.add((n,sign));limit=bound['integer_limit']
        need(type(limit)is int,'Exact integer projection limit required')
        query=dict(coefficients={n:sign},bias=-limit-1,strict=False)
        check_weights([*rows,query],ds,[*bound['weights'],[len(rows),'1']])
        lo,hi=narrowed[n]
        narrowed[n]=(lo,min(hi,limit)) if sign==1 else (max(lo,-limit),hi)
    need(result['domains']=={n:list(v) for n,v in narrowed.items()},'Changed projected boundary or omitted domains')
    return dict(holds=True,domains=result['domains'],checked_bounds=len(seen),
        status='excluded' if any(a>b for a,b in narrowed.values()) else 'necessary-preimage-enclosure',
        source_membership_proved=False,attained_extrema=False,new_future_warranty=False,
        proof=['SourceConstraintSearch.weighted_boundary_consequence',
               'SourceConstraintSearch.weighted_exclusion','SourceConstraintSearch.Exclusion.contract'])


def project(system,coordinates,*,seconds=60.):
    """Nominate bounds from the COMPLETE shared rows, then verify exactly.

    Optimize the requested boundary read, not the artificial phase-I slack.
    Each successful certificate excludes an integer complement using the
    existing weighted-row checker. Failed nominations remain explicit.
    """
    import numpy as np
    from scipy.optimize import linprog
    need(isinstance(coordinates,list) and len(coordinates)==len(set(coordinates)),
         'Distinct explicit shared coordinates required')
    need(0<seconds<=60,'Explicit finite per-direction nomination allowance required')
    ds,rows=validate(system);need(all(n in ds for n in coordinates),'Unbound projected coordinate')
    start=perf_counter();centers={n:Q(a+b,2) for n,(a,b) in ds.items()}
    radii={n:Q(b-a,2) for n,(a,b) in ds.items()}
    model=L.nomination_model(rows,centers,radii);kwargs=dict(model['kwargs'])
    kwargs['bounds']=[*kwargs['bounds'][:-1],(0,0)]
    costs=dict(preparation_seconds=perf_counter()-start,nomination_seconds=0.,calls=0)
    narrowed=dict(ds);bounds=[];attempts=[]
    for n in coordinates:
        if not radii[n]:continue
        for sign in (-1,1):
            objective=np.zeros_like(model['objective']);objective[model['index'][n]]=-sign*float(radii[n])
            t=perf_counter();answer=linprog(objective,**kwargs,method='highs',options={'time_limit':seconds})
            elapsed=perf_counter()-t;costs['nomination_seconds']+=elapsed;costs['calls']+=1
            attempt=dict(word=n,sign=sign,status=int(answer.status),message=answer.message,seconds=elapsed,accepted=False)
            if answer.success:
                candidates=[]
                for denominator in (10**12,None):
                    weights=L.nomination_weights(answer,model,denominator);cs={n:Q(sign)};constant=Q(0)
                    for i,w in weights:
                        w=Q(w);constant+=w*rows[i]['bias']
                        for m,c in rows[i]['coefficients'].items():cs[m]=cs.get(m,Q(0))+w*c
                    upper=constant+sum(max(c*a,c*b) for m,c in cs.items() for a,b in [ds[m]])
                    candidates.append((upper,weights))
                upper,weights=min(candidates,key=lambda r:r[0]);limit=floor(upper)
                attempt.update(supported_upper=str(upper),integer_limit=limit)
                if limit<max(sign*v for v in ds[n]):
                    query=dict(coefficients={n:sign},bias=-limit-1,strict=False)
                    check_weights([*rows,query],ds,[*weights,[len(rows),'1']])
                    bounds.append(dict(word=n,sign=sign,integer_limit=limit,weights=weights))
                    lo,hi=narrowed[n];narrowed[n]=(lo,min(hi,limit)) if sign==1 else (max(lo,-limit),hi)
                    attempt['accepted']=True
            attempts.append(attempt)
    result=dict(law='checked-integer-boundary-projection/v1',system=digest(system),coordinates=coordinates,
        bounds=bounds,domains={n:list(v) for n,v in narrowed.items()},attempts=attempts,
        costs=dict(costs,seconds=perf_counter()-start),
        scope='Necessary joint source-image bounds. Numerical optima are nominations; native/source feasibility, whole-domain coverage and future sufficiency remain separate.')
    verify_projection(system,result)
    return result


def nominate(rows,ds,*,seconds):
    from scipy.optimize import linprog
    started=perf_counter()
    centers={n:Q(a+b,2) for n,(a,b) in ds.items()};radii={n:Q(b-a,2) for n,(a,b) in ds.items()}
    if not rows:return dict(candidate={n:(a+b)//2 for n,(a,b) in ds.items()},status='unconstrained')
    model=L.nomination_model(rows,centers,radii);ix=model['index']
    prepared=perf_counter()-started
    result=linprog(model['objective'],**model['kwargs'],method='highs',options={'time_limit':seconds})
    meta=dict(status=int(result.status),message=result.message,
              exact_equality_pairs=len(model['equalities']),inequality_rows=len(model['inequalities']),
              matrix_nonzero=model['matrix_nonzero'],preparation_seconds=prepared,
              nomination_seconds=perf_counter()-started-prepared,
              coordinates='integer-rank centers and radii; native equations remain authoritative')
    if not result.success:return meta
    meta['relaxed_slack']=float(result.x[-1])
    for denominator in (10**12,None):
        weights=L.nomination_weights(result,model,denominator)
        try:proof=check_weights(rows,ds,weights)
        except ValueError:continue
        return dict(meta,weights=weights,proof=proof)
    candidate={n:centers[n]+(radii[n]*Q(float(result.x[ix[n]])) if n in ix else 0) for n in ds}
    return dict(meta,candidate=candidate)


def semantic_contract(system,semantic):
    """Rows may be conjoined with an owned, independently replayed relation.

    This is not an optional nomination callback: missing/changed semantics
    must refuse both search and verification. Public callers reconstruct it
    from the complete authenticated source, never from a supplied verdict.
    """
    expected=system.get('semantic_relation')
    need((expected is None and semantic is None) or
         (isinstance(expected,str) and isinstance(semantic,dict) and semantic.get('identity')==expected and
          callable(semantic.get('contract')) and callable(semantic.get('check'))),
         'Missing or changed conjoined native source relation')


def contract_joined(system,rows,ds,semantic,costs):
    if semantic is not None:
        costs['semantic_contractions']=costs.get('semantic_contractions',0)+1
        ds,empty=semantic['contract'](ds)
        if empty:return ds,None,True
    ds,bad=contract(rows,ds)
    return ds,bad,False


def solve(system,*,max_nodes=64,lp_seconds=5.,realize=None,semantic=None,
          resume=None,checkpoint=None,source_choices=()):
    """Continue a checked integer cover without repeating completed nominations.

    A checkpoint carries the original proof tree and every unfinished domain.
    Resume rechecks the tree and reconstructs those domains before consuming
    them. Completed weighted exclusions/splits are retained. Choice preference
    changes nomination only; the exact relation and verifier are unchanged.
    """
    from copy import deepcopy
    need(type(max_nodes)is int and max_nodes>0 and 0<lp_seconds<=60,'Explicit finite integer-search budgets required')
    semantic_contract(system,semantic)
    need(checkpoint is None or callable(checkpoint),'Checkpoint receiver must be callable')
    initial,rows=validate(system);costs=dict(nodes=0,lp_calls=0);witness=None;start=perf_counter()
    choices=list(source_choices) if source_choices else system.get('choice_words',[])
    need(isinstance(choices,list) and len(set(choices))==len(choices) and all(n in initial for n in choices),
         'Choice preference must name distinct existing source words')
    tree=[dict(kind='open')];pending=[(initial,0)];prior_seconds=0.;prior_nodes=0;replay_seconds=0.;last_nomination=None
    if resume is not None:
        verified=verify(system,resume,semantic=semantic)
        need(verified['status']=='unresolved','Only an unfinished checked cover can resume')
        tree=deepcopy(resume['tree']);pending=[]
        def frontier(i,ds):
            node=tree[i]
            if node['kind']=='open':pending.append((ds,i));return
            if node['kind']=='split':
                ds,bad,empty=contract_joined(system,rows,ds,semantic,{})
                need(bad is None and not empty,'Changed resumed split context')
                n,cut=node['word'],node['cut'];lo,hi=ds[n]
                left,right=dict(ds),dict(ds);left[n]=(lo,cut);right[n]=(cut+1,hi)
                frontier(node['right'],right);frontier(node['left'],left)
        frontier(0,initial)
        if 'frontier' in resume:
            expected=[dict(node=i,domains={n:list(v) for n,v in ds.items()}) for ds,i in pending]
            need(resume['frontier']==expected,'Changed unfinished source domains')
        costs=deepcopy(resume['costs']);prior_seconds=costs.pop('seconds',0.);last_nomination=resume.get('last_nomination')
        prior_nodes=costs['nodes'];replay_seconds=perf_counter()-start
    def snapshot():
        status='witness' if witness is not None else 'unresolved' if pending else 'excluded'
        c=dict(costs,seconds=prior_seconds+perf_counter()-start)
        result=dict(law=LAW,system=digest(system),status=status,costs=c,source_membership_proved=False)
        result['last_nomination']=last_nomination
        result['continuation']=dict(prior_nodes=prior_nodes,new_nodes=costs['nodes']-prior_nodes,
            verification_seconds=replay_seconds,source_choices=choices)
        if witness is not None:result['assignment']=dict(witness)
        else:
            result['tree']=deepcopy(tree)
            # Canonical reverse DFS order is also the resumption stack order.
            by_index={i:ds for ds,i in pending};order=[]
            def ordered(i):
                n=tree[i]
                if n['kind']=='open':order.append(i)
                elif n['kind']=='split':ordered(n['right']);ordered(n['left'])
            ordered(0)
            result['frontier']=[dict(node=i,domains={n:list(v) for n,v in by_index[i].items()}) for i in order]
        return result
    while pending and costs['nodes']-prior_nodes<max_nodes and witness is None:
        ds,index=pending.pop()
        costs['nodes']+=1;ds,bad,empty=contract_joined(system,rows,ds,semantic,costs)
        if empty:tree[index]=dict(kind='semantic-conflict')
        elif bad is not None:tree[index]=dict(kind='interval')
        else:tree[index]=None
        if tree[index] is not None:
            if checkpoint is not None:checkpoint(snapshot())
            continue
        if all(a==b for a,b in ds.values()):
            a={n:d[0] for n,d in ds.items()};need(membership(system,a),'Fully fixed integer equations disagree with contraction')
            if semantic is not None and not semantic['check'](a):
                tree[index]=dict(kind='semantic-fixed-conflict')
            else:witness=a;tree[index]=dict(kind='witness')
            if checkpoint is not None:checkpoint(snapshot())
            continue
        got=nominate(rows,ds,seconds=lp_seconds);costs['lp_calls']+=1
        diagnostic={k:v for k,v in got.items() if k not in ('weights','proof','candidate')}
        last_nomination=diagnostic
        tag='lp_status_'+str(got.get('status','unknown'));costs[tag]=costs.get(tag,0)+1
        if 'weights' in got:
            tree[index]=dict(kind='weighted',weights=got['weights'],nomination=diagnostic)
            if checkpoint is not None:checkpoint(snapshot())
            continue
        candidate=got.get('candidate',{});nearest={n:max(lo,min(hi,round(candidate.get(n,Q(lo+hi,2))))) for n,(lo,hi) in ds.items()}
        if membership(system,nearest) and (semantic is None or semantic['check'](nearest)):
            witness=nearest
        if witness is None and realize is not None:
            costs['coherent_native_nominations']=costs.get('coherent_native_nominations',0)+1
            actual=realize(nearest)
            if actual is not None and membership(system,actual) and (semantic is None or semantic['check'](actual)):
                witness=actual
        if witness is not None:
            tree[index]=dict(kind='witness',nomination=diagnostic)
            if checkpoint is not None:checkpoint(snapshot())
            continue
        preferred=[n for n in choices if ds[n][0]<ds[n][1]]
        eligible=preferred or [n for n,(lo,hi) in ds.items() if lo<hi]
        fractional=[n for n in eligible if n in candidate and candidate[n].denominator!=1]
        if fractional:
            n=max(fractional,key=lambda n:min(candidate[n]-floor(candidate[n]),1-(candidate[n]-floor(candidate[n]))));cut=floor(candidate[n])
            cut=max(ds[n][0],min(ds[n][1]-1,cut))
        else:n=max(eligible,key=lambda n:ds[n][1]-ds[n][0]);cut=sum(ds[n])//2
        tag='source_choice_splits' if n in preferred else 'other_integer_splits'
        costs[tag]=costs.get(tag,0)+1
        left=dict(ds);left[n]=(ds[n][0],cut)
        right=dict(ds);right[n]=(cut+1,ds[n][1]);a,b=len(tree),len(tree)+1
        tree.extend([dict(kind='open'),dict(kind='open')])
        tree[index]=dict(kind='split',word=n,cut=cut,left=a,right=b,nomination=diagnostic)
        pending.extend([(right,b),(left,a)])
        if checkpoint is not None:checkpoint(snapshot())
    return snapshot()


def verify(system,result,*,semantic=None):
    semantic_contract(system,semantic)
    initial,rows=validate(system)
    need(result['law']==LAW and result['system']==digest(system),'Changed native integer source problem')
    if result['status']=='witness':
        need(membership(system,result['assignment']),'Integer witness violates an exact cell or shared assignment')
        need(semantic is None or semantic['check'](result['assignment']),'Integer witness violates the complete source relation')
    else:
        tree=result['tree'];seen=set();open_leaf=False
        def visit(i,ds):
            nonlocal open_leaf
            need(type(i)is int and 0<=i<len(tree) and i not in seen,'Invalid/cyclic native integer coverage');seen.add(i)
            ds,bad,empty=contract_joined(system,rows,ds,semantic,{});n=tree[i];kind=n['kind']
            if kind=='open':open_leaf=True;return
            if kind=='semantic-conflict':need(empty,'No conjoined source contradiction');return
            need(not empty,'Changed semantic proof context')
            if kind=='interval':need(bad is not None,'Missing exact integer interval contradiction')
            elif kind=='weighted':need(bad is None,'Changed proof context');check_weights(rows,ds,n['weights'])
            elif kind=='open':open_leaf=True
            elif kind=='semantic-fixed-conflict':
                need(semantic is not None and bad is None and all(a==b for a,b in ds.values()),'Source singleton was not fixed')
                need(not semantic['check']({n:d[0] for n,d in ds.items()}),'Source singleton is feasible')
            else:
                need(kind=='split' and bad is None and n['word'] in ds,'Invalid integer partition');w=n['word'];cut=n['cut'];lo,hi=ds[w]
                need(type(cut)is int and lo<=cut<hi,'Incomplete integer split')
                left=dict(ds);left[w]=(lo,cut);right=dict(ds);right[w]=(cut+1,hi)
                visit(n['left'],left);visit(n['right'],right)
        visit(0,initial);need(len(seen)==len(tree),'Unreachable integer evidence')
        need(result['status']==('unresolved' if open_leaf else 'excluded'),'Integer search verdict exceeds checked cover')
    return dict(holds=True,status=result['status'],source_membership_proved=False,
        proof='SourceConstraintSearch.Exclusion.sound with exact integer contractions and positive rational affine combinations; native/source correspondence remains a separate binding')


def row_problem(relations,domains,queries=()):
    from . import native_word_feasibility as W,ordered_native_return as O
    names=set(n for r in relations for n in r['incoming'])|{s['output'] for r in relations for s in r['stores']}
    need(all(n in domains for r in relations for n in r['incoming']),'Every shared source inlet needs its admitted native domain')
    return W.from_rows(relations,{n:domains.get(n,(0,O.TOP)) for n in names},queries=queries)


def chart_system(relations,domains,queries=()):
    from . import native_preimages as N,ordered_native_return as O
    system=dict(domains={},rows=[],native_words=sorted(domains),source=relations[0]['source'],relations=[r['id'] for r in relations])
    for r in relations:
        names=set(r['incoming'])|{s['output'] for s in r['stores']}
        part=O.integer_cell_constraints(O.row_cell_constraints(r,{n:list(domains[n]) for n in names}))
        for n,d in part['domains'].items():
            need(n not in system['domains'] or system['domains'][n]==d,'Shared chart state differs')
            system['domains'][n]=d
        system['rows'].extend(part['rows'])
    for q in queries:
        need(q['kind']=='linear','Complete signed linear output demand required at this interface')
        cs={};b=Q(q['constant'])
        for n,value in q['coefficients'].items():
            c=N.rank_chart('binary32',*domains[n]);v=Q(value)
            cs[n]=v*Q(c['slope']);b+=v*Q(c['value_offset'])
        d=lcm(b.denominator,*(v.denominator for v in cs.values()))
        system['rows'].append(dict(coefficients={n:int(d*v) for n,v in cs.items()},bias=int(d*b)-int(q['strict']),strict=False))
    return system


def realized_chart_record(relations,domains,nominee,costs):
    """Recompute each complete ordered writer on the SAME proposed inlets.

    Independent rounding of an LP's private prefixes need not form a native
    record. Deterministic source completion is an owned nomination method; the
    resulting record still has to satisfy every integer/domain/query condition.
    """
    from . import native_word_feasibility as W,native_preimages as N
    values={n:nominee[n] for n in domains}
    for r in relations:
        costs['proposed_inlet_writer_evaluations']+=1
        for s in r['stores']:
            xs=[W.value((8,23),values[o['variable']]) if 'variable' in o else Q(o['constant']) for o in (s['left'],s['right'])]
            precursor=xs[0]+xs[1] if s['kind']=='add' else xs[0]*xs[1] if s['kind']=='mul' else xs[0]/xs[1]
            value=W.rounded((8,23),precursor);costs['proposed_native_stores']+=1
            if value is None:return None
            values[s['output']]=value
    result=dict(values)
    for r in relations:
        for s in r['stores']:
            n=s['output'];c=N.rank_chart('binary32',*domains[n])['closed_rank_parity'];p=(c-values[n])%2
            result[n+'/cell-open']=p;result[n+'/cell-half']=(values[n]-c+p)//2
    return result


def rank_partition(domains):
    from . import native_preimages as N
    for n in sorted(domains):
        cells=N.rank_cells('binary32',*domains[n])['charts']
        if len(cells)>1:return 'chart-cover',n,[(c['lower_rank'],c['upper_rank']) for c in cells]
    return None


def solve_native(problem,system_for,realize,*,partition=rank_partition,max_charts=8,max_nodes=64,lp_seconds=5.,law=LAW+'/complete-native-charts',propagation_rounds=64,native=None,semantics_for=None):
    """One proof-producing search for admitted native relational grammars."""
    from collections import Counter
    from . import native_word_feasibility as W
    need(type(max_charts)is int and max_charts>0,'Explicit complete-chart search budget required')
    fm,initial=W.validate(problem)
    nodes=[];costs=Counter();answer=None;start=perf_counter()
    def visit(ds):
        nonlocal answer
        i=len(nodes);nodes.append(None)
        if costs['chart_nodes']>=max_charts:nodes[i]=dict(kind='open');return i
        costs['chart_nodes']+=1;ds,bad=W.propagate(problem,fm,ds,1,costs,rounds=propagation_rounds,native=native)
        if bad is not None:nodes[i]=dict(kind='native-conflict');return i
        chart=partition(ds)
        if chart is not None:
            kind,n,cells=chart;children=[]
            for cell in cells:
                child=dict(ds);child[n]=cell;children.append(visit(child))
                if answer is not None:return i
            nodes[i]=dict(kind=kind,word=n,children=children);return i
        system=system_for(ds);result=solve(system,max_nodes=max_nodes,lp_seconds=lp_seconds,
            realize=None if realize is None else lambda candidate:realize(ds,candidate,costs),
            semantic=None if semantics_for is None else semantics_for(ds,costs))
        costs['integer_nodes']+=result['costs']['nodes'];costs['lp_calls']+=result['costs']['lp_calls']
        for key in ('source_choice_splits','other_integer_splits','semantic_contractions'):
            costs[key]+=result['costs'].get(key,0)
        nodes[i]=dict(kind='integer',result=result)
        if result['status']=='witness':
            a={n:result['assignment'][n] for n in ds}
            costs['native_call_witness_lanes']+=sum(len(f['outputs']) for f in problem['factors'] if f['kind']=='native_call')
            need(all(W.calculate(f,a,fm,native=native) for f in problem['factors']),'Symbolic integer witness lost the original native stores')
            answer=a
        return i
    visit(initial)
    status='witness' if answer is not None else ('unresolved' if any(n['kind']=='open' or n['kind']=='integer' and n['result']['status']=='unresolved' for n in nodes) else 'excluded')
    result=dict(law=law,problem=digest(problem),status=status,costs=dict(costs),seconds=perf_counter()-start,propagation_rounds=propagation_rounds,
        source_membership_proved=False,scope='Complete conditional shared native-record feasibility; upstream original membership and all other observers/futures remain required')
    if answer is not None:result['assignment']=answer
    else:result['tree']=nodes
    return result


def verify_native(problem,result,system_for,*,partition=rank_partition,law=LAW+'/complete-native-charts',propagation_rounds=64,native=None,semantics_for=None):
    from collections import Counter
    from . import native_word_feasibility as W
    fm,initial=W.validate(problem)
    need(result['law']==law and result['problem']==digest(problem) and result.get('propagation_rounds',64)==propagation_rounds,'Changed complete native chart problem')
    if result['status']=='witness':
        a=result['assignment'];need(set(a)==set(initial) and all(type(a[n])is int and lo<=a[n]<=hi for n,(lo,hi) in initial.items()),'Native record outside declared source domains')
        need(all(W.calculate(f,a,fm,native=native) for f in problem['factors']),'Native record fails an actual shared store or demand')
    else:
        nodes=result['tree'];seen=set();open_leaf=False
        def visit(i,ds):
            nonlocal open_leaf
            need(type(i)is int and 0<=i<len(nodes) and i not in seen,'Invalid/cyclic native chart cover');seen.add(i)
            ds,bad=W.propagate(problem,fm,ds,1,Counter(),rounds=propagation_rounds,native=native);n=nodes[i];kind=n['kind']
            if kind=='open':open_leaf=True
            elif kind=='native-conflict':need(bad is not None,'No native contraction conflict')
            elif kind=='integer':
                need(bad is None and partition(ds) is None,'Native proof context changed');s=system_for(ds);check=verify(s,n['result'],
                    semantic=None if semantics_for is None else semantics_for(ds,Counter()))
                need(check['status']!='witness','Positive internal record is not an exclusion leaf');open_leaf|=check['status']=='unresolved'
            else:
                parts=partition(ds) if bad is None else None
                need(parts is not None and kind==parts[0] and n['word']==parts[1],'Unknown native chart proof node');w=n['word'];cells=parts[2]
                need(len(cells)>1 and len(cells)==len(n['children']),'Incomplete native chart cover')
                for cell,j in zip(cells,n['children'],strict=True):
                    child=dict(ds);child[w]=cell;visit(j,child)
        visit(0,initial);need(len(seen)==len(nodes),'Unreachable native chart proof')
        need(result['status']==('unresolved' if open_leaf else 'excluded'),'Native verdict exceeds complete chart coverage')
    return dict(holds=True,status=result['status'],source_membership_proved=False,
        scope='Checked complete conditional native record relation, not original attainment or a replacement for the enclosing procedure')


def solve_rows(relations,domains,*,queries=(),max_charts=8,max_nodes=64,lp_seconds=5.):
    return solve_native(row_problem(relations,domains,queries),lambda ds:chart_system(relations,ds,queries),
        lambda ds,c,costs:realized_chart_record(relations,ds,c,costs),
        max_charts=max_charts,max_nodes=max_nodes,lp_seconds=lp_seconds)


def verify_rows(relations,domains,result,*,queries=()):
    return verify_native(row_problem(relations,domains,queries),result,lambda ds:chart_system(relations,ds,queries))


def source_condition(program,requested,result):
    """Lift checked complete row exclusion through the enclosing source.

    Keep the joint inlet guard and the entire forbidden returned tuple. No
    component input is independently asserted reachable. The same implication
    holds on every successful original, wherever that original meets the guard.
    """
    need(result.get('status')=='excluded','Only a complete exclusion supplies a source condition')
    need(set(requested)==set(program['outputs']),'Complete shared return tuple required')
    c=dict(law=CONDITION_LAW,status='excluded-component-condition',source=program['source'],
        input_guard=program['domains'],forbidden_return=requested,program=program,certificate=result,
        scope='Joint actual native rows exclude this returned tuple under their common inlet guard; the enclosing complete source and all consumers/futures remain.',
        source_attainment=False,new_future_warranty=False)
    c['id']='native-rank-exclusion-'+digest(c);return c


def verify_source_condition(f,domains,c):
    from . import native_ordered_paths as P
    need(c.get('law')==CONDITION_LAW and c['source']==f['source'],'Foreign source native exclusion')
    p=c['program'];P.authenticate(f['graph'],p)
    need(all(n in domains for n in [*p['domains'],*p['outputs']]),'Missing shared component boundary')
    need(c==source_condition(p,c['forbidden_return'],c['certificate']),'Altered native source contract')
    ds=dict(p['domains'],**{n:[v,v] for n,v in c['forbidden_return'].items()})
    checked=verify_rows(p['relations'],ds,c['certificate'])
    return dict(checked,source=f['source'],costs=dict(native_rank_exclusion_replays=1),
        whole_domain_cover=False,new_future_warranty=False,
        proof='SourceConstraintSearch.source_exclusion and acquired_clause_projection on the actual shared native rows')


def acquire(problem,proposal,*,skip=0,limit=3,rows=2,max_charts=8,max_nodes=64,lp_seconds=5.):
    from . import native_ordered_paths as P
    from . import ordered_native_return as O
    need(type(skip)is int and skip>=0,'Explicit prior exposure count required')
    plans=P.nominate(problem,proposal,limit=skip+limit,rows=rows);attempts=[];conditions=[]
    source=next(f for f in problem['factors'] if f['kind']=='source')
    for candidate in plans['candidates'][skip:]:
        p=candidate['program'];requested={n:proposal[n] for n in p['outputs']}
        ds=dict(p['domains'],**{n:[v,v] for n,v in requested.items()})
        result=solve_rows(p['relations'],ds,max_charts=max_charts,max_nodes=max_nodes,lp_seconds=lp_seconds)
        checked=verify_rows(p['relations'],ds,result)
        attempts.append(dict(**candidate,requested_return=requested,result=result,checked=checked,problem=plans['problem']))
        if result['status']=='excluded':
            # Prefer a stronger, smaller OWNED inverse proof when it removes
            # the inlet guard. This is source admission reuse, not a new law.
            simple=[c for r in p['relations'] if (c:=O.native_return_exclusion(
                source['graph'],r['node'],r['address'],requested[r['output']])) is not None]
            conditions.extend(simple or [source_condition(p,requested,result)])
    return dict(source=plans['source'],problem=plans['problem'],attempts=attempts,
        conditions=conditions,
        prior_exposed_nominations_skipped=skip,nomination_costs=plans['costs'],
        grade='Conditional shared native-record feasibility. A positive record requires upstream source admission; a negative record is a source-valid conditional exclusion. Neither alone is a recovered decision regime.')


def verify_acquired(problem,attempt):
    from . import native_ordered_paths as P,native_word_feasibility as W
    _,ds=W.validate(problem);sources=[f for f in problem['factors'] if f['kind']=='source']
    need(len(sources)==1 and attempt['problem']==digest(problem),'Different complete source/range/query context')
    p=attempt['program'];P.authenticate(sources[0]['graph'],p)
    need(all(list(ds[n])==d for n,d in p['domains'].items()),'Changed original native admission')
    requested=attempt['requested_return'];need(set(requested)==set(p['outputs']),'Complete shared return demand required')
    need(all(type(v)is int and ds[n][0]<=v<=ds[n][1] for n,v in requested.items()),'Requested return outside its inherited source domain')
    domains=dict(p['domains'],**{n:[v,v] for n,v in requested.items()})
    return verify_rows(p['relations'],domains,attempt['result'])
