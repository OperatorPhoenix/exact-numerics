"""Bind a complete signed demand to its connected native consumer relation.

The same integer search and native cells serve ordered rows, copies, stored
normalization and rectification. This is exact conditional record admission,
not a source-original witness, a recovered replacement or an implicit change
to the complete program's protected observations and refusal clock.
"""
from fractions import Fraction as Q
from graphlib import TopologicalSorter
from math import lcm,prod

from . import native_rank_feasibility as I
try:
    from . import native_word_feasibility as W
except ImportError:
    W = None  # type: ignore[assignment]
from . import ordered_native_return as O
try:
    from . import native_preimages as N
except ImportError:
    N = None  # type: ignore[assignment]
try:
    from .topology_recovery_graph import digest,need
except ImportError:
    digest = None  # type: ignore[assignment]
    need = None  # type: ignore[assignment]

LAW='source-connected-native-consumer-query/v1'
ARITH={'add','mul','div'}
KINDS=ARITH|{'equal','neg','relu','linear','native_call','source'}
ZERO = 0x7F7FFFFF if N is None else N.MAXMAG


def bind(problem,domain,queries,*,enclosure=None,native=None,join='consumer'):
    """The signed observation and owned hierarchy choose the whole region."""
    from . import native_source_queries as R,native_source_factor as F,native_component_relaxation as C
    _,outer=W.validate(problem);sources=[f for f in problem['factors'] if f['kind']=='source']
    need(len(sources)==1 and problem['binding'].get('component_relations') is not None,'Complete enclosing source and component hierarchy required')
    need(digest(domain)==problem['binding']['domain'] and digest(queries)==problem['binding']['queries'],'Changed original domain or complete query demand')
    f=sources[0];source=F.context(f).source
    demanded={n for q in queries for n,c in q['coefficients'].items() if Q(c)}
    need(demanded,'A consequential signed source demand is required')
    roots={R.address(source,n)[0] for n in demanded};components=C.condition_components(f)
    need(join in ('consumer','source','relational-source'),'Choose the complete consumer, expanded source cone or conjoined source relation')
    if join in ('consumer','relational-source'):
        selected=[c for c in components if roots&set(c['boundary']['outputs'])]
        need(roots<=set(w for c in selected for w in c['boundary']['outputs']),'The complete requested return has no admitted enclosing component')
        allowed=set(w for c in selected for w in c['source_nodes'])
        stop=set(w for c in selected for w in c['boundary']['inputs'])-allowed
    else:
        allowed=set(source.cone(roots));stop=set(source.inputs)
        selected=[c for c in components if allowed&set(c['source_nodes'])]
    q=R.Query(f['graph'],domain,queries,native=native,enclosure=enclosure)
    pending=sorted(demanded,reverse=True);seen=set();boundary=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);wire,_=R.address(source,name)
        if wire in stop or wire in source.inputs:boundary.add(name);continue
        need(wire in allowed,'Query cone leaves the complete admitted component')
        q.expand(name)
        need(not q.unresolved,'Required native producer is not admitted: '+str(q.unresolved[-1:] or ''))
        pending.extend(sorted(q.producer_inputs(name)-seen,reverse=True))
    if join=='relational-source':
        for w,row in source.inputs.items():
            for j in range(prod(row['shape'])):q.word(w+'['+str(j)+']')
        # The complete signed suffix has already supplied necessary joint rows.
        # Keep them with their source/query provenance; do not rediscover them
        # through independent native ports or strip their shared coordinates.
        present={digest(row) for row in q.factors}
        for row in problem['factors']:
            if row['kind']!='linear' or digest(row) in present:continue
            for name in W.scope(row):q.word(name)
            q.factors.append(row);present.add(digest(row))
    local=q.problem(False)
    # Use each issued range in the enclosing problem, not an independent
    # region fit to a successful nominee. Private stores retain full carriers.
    for n,row in local['variables'].items():
        if n in outer:row['ranks']=list(outer[n])
    if join=='relational-source':
        local['factors'].insert(0,F.make(f['graph'],local['variables']))
        local['binding']['complete_source']=True
        local['binding']['inherited_source_rows']=dict(enclosing=digest(problem),
            identities=[digest(row) for row in problem['factors'] if row['kind']=='linear'],
            consumer_consequences=problem['binding'].get('consumer_consequences'),
            scope='Exact unchanged query rows and previously proved necessary source consequences. No relaxation is promoted to equality or attainment.')
        W.validate(local)
    result=dict(law=LAW,source=f['source'],enclosing=digest(problem),join=join,
        components=selected,queries=queries,original_domain=digest(domain),
        boundary=sorted(boundary),expanded=q.expanded,problem=local,
        source_scope='Complete requested native consumer cone on the actual common boundary. All other source equations, outputs, native refusals and successors remain in the enclosing problem.',
        source_membership_proved=False,new_future_warranty=False)
    if join=='relational-source':
        result['source_scope']='Complete successful source relation and explicit native consumer share every original and stored read. Exact source execution/first refusal checks positive records; uniform contractions remain outer images. All observers and actual state remain in that complete source.'
    result['id']='native-consumer-region-'+digest(result);return result


def expand(region):
    """Expand actual ordered cells; keep every shared name and native store."""
    need(region['law']==LAW and region.get('id')=='native-consumer-region-'+digest({k:v for k,v in region.items() if k!='id'}),
         'Changed connected region; rebind its complete source and query')
    p=region['problem'];W.validate(p)
    variables={n:dict(format=v['format'],ranks=list(v['ranks'])) for n,v in p['variables'].items()}
    factors=[];writers=set()
    for f in p['factors']:
        if f['kind']=='ordered':
            for s in f['relation']['stores']:
                y=s['output'];need(y not in writers,'Repeated native writer');writers.add(y)
                variables.setdefault(y,dict(format='binary32',ranks=[0,O.TOP]))
                factors.append(dict(kind=s['kind'],output=y,inputs=[
                    o['variable'] if 'variable' in o else dict(constant=o['constant']) for o in (s['left'],s['right'])]))
        elif f['kind']=='source':factors.append(f)
        elif f['kind']=='native_call':
            need(not writers&set(f['outputs']),'Repeated native vector writer')
            writers.update(f['outputs']);factors.append(f)
        else:
            need(f['kind'] in KINDS,'Unsupported connected native primitive: '+f['kind'])
            if f['kind']!='linear':need(f['output'] not in writers,'Repeated native writer');writers.add(f['output'])
            factors.append(f)
    out=dict(schema=W.SCHEMA,variables=variables,factors=factors,
        binding=dict(source=region['source'],region=region['id'],grade='conditional-complete-native-consumer',
            boundary=region['boundary'],native_call_premise=p['binding'].get('native_call_premise'),
            remaining='Joint upstream source admission, other observers, refusal clock and actual successors remain.'))
    out['factors']=[f for f in factors if f['kind']=='source']+writer_order(out)+[f for f in factors if f['kind']=='linear']
    fm,ds=W.validate(out);need(all(v==(8,23) for v in fm.values()),'Connected chart admission is binary32 numerical arithmetic')
    return out


def stores_for(problem,domains,*,joint=False):
    """Admit affine precursors without erasing the actual native factor.

    An already fixed native operand may be substituted in the proof. A zero
    multiplier has no value demand on its finite other operand. Those original
    factors and words remain in the problem and the final membership check.
    """
    def operand(x):
        if isinstance(x,dict):return dict(x)
        if domains[x][0]==domains[x][1]:return dict(constant=str(W.value((8,23),domains[x][0])))
        return dict(variable=x)
    stores=[]
    for f in problem['factors']:
        if f['kind'] not in ARITH:continue
        a,b=map(operand,f['inputs']);kind=f['kind']
        if kind=='mul':
            if any('constant' in o and Q(o['constant'])==0 for o in (a,b)):a=b=dict(constant='0')
            need(joint or 'constant' in a or 'constant' in b,'Variable product requires a joint bilinear native admission')
        if kind=='div':need(joint or 'constant' in b and Q(b['constant'])>0,'Varying or nonpositive native divisor is outside this admission')
        stores.append(dict(kind=kind,left=a,right=b,output=f['output']))
    return stores


def partition(problem,domains):
    # A rectifier needs only its sign boundary, not hundreds of numerical
    # binades of an unused negative operand. Both source alternatives remain.
    for f in problem['factors']:
        if f['kind']=='relu':
            x=f['inputs'][0];need(isinstance(x,str),'Native source rectifier needs its shared input word')
            lo,hi=domains[x]
            if lo<ZERO<hi:return 'sign-cover',x,[(lo,ZERO),(ZERO+1,hi)]
    stores=stores_for(problem,domains)
    demand={s['output'] for s in stores}|{o['variable'] for s in stores for o in (s['left'],s['right']) if 'variable' in o}
    demand|={n for f in problem['factors'] if f['kind']=='linear' for n,c in f['coefficients'].items() if Q(c)}
    return I.rank_partition({n:domains[n] for n in demand})


def chart_system(problem,domains):
    need(partition(problem,domains) is None,'Complete sign/rank partition required before integer admission')
    stores=stores_for(problem,domains)
    names={s['output'] for s in stores}|{o['variable'] for s in stores for o in (s['left'],s['right']) if 'variable' in o}
    cells=O.affine_store_cells(digest(problem),problem['binding']['source'],'binary32',stores,{n:list(domains[n]) for n in names})
    system=O.integer_cell_constraints(cells)
    system['domains'].update({n:list(d) for n,d in domains.items()})
    def row(cs,b=Q(0),strict=False):
        cs={n:Q(v) for n,v in cs.items() if v};b=Q(b)
        d=lcm(b.denominator,*(v.denominator for v in cs.values()))
        system['rows'].append(dict(coefficients={n:int(d*v) for n,v in cs.items()},bias=int(d*b)-int(strict),strict=False))
    def equality(terms,b):
        cs={}
        for n,c in terms:cs[n]=cs.get(n,0)+c
        row(cs,b);row({n:-v for n,v in cs.items()},-b)
    for f in problem['factors']:
        kind=f['kind']
        if kind in ARITH:continue
        if kind=='linear':
            cs={};b=Q(f['constant'])
            for n,v in f['coefficients'].items():
                if not Q(v):continue
                c=N.rank_chart('binary32',*domains[n]);cs[n]=Q(v)*Q(c['slope']);b+=Q(v)*Q(c['value_offset'])
            row(cs,b,f['strict']);continue
        x=f['inputs'][0];y=f['output'];need(isinstance(x,str),'Native unary relation requires a shared source word')
        if kind=='equal':equality([(y,1),(x,-1)],0)
        elif kind=='neg':equality([(y,1),(x,1)],-O.TOP)
        elif kind=='relu':
            if domains[x][1]<=ZERO:equality([(y,1)],-ZERO)
            else:need(domains[x][0]>=ZERO,'Unpartitioned response switch');equality([(y,1),(x,-1)],0)
        else:need(False,'Unadmitted native primitive')
    system.update(native_problem=digest(problem),scope='Exact complete conditional consumer relation on all supplied sign/rank branches; no upstream source witness implied')
    return system


def writer_order(problem):
    factors=[f for f in problem['factors'] if f['kind'] not in ('linear','source')];writers={}
    for i,f in enumerate(factors):
        for n in f['outputs'] if f['kind']=='native_call' else [f['output']]:
            need(n not in writers,'A native word has two writers');writers[n]=i
    graph=TopologicalSorter({i:{writers[x] for x in f['inputs'] if isinstance(x,str) and x in writers}
                            for i,f in enumerate(factors)})
    graph.prepare();order=[]
    while graph.is_active():
        ready=sorted(graph.get_ready());order.extend(ready);graph.done(*ready)
    return [factors[n] for n in order]


def joint_chart_system(problem,domains):
    """Keep all rounding/response regimes in ONE exact shared integer system."""
    c=O.JointNativeCharts(domains,source=problem['binding']['source'],identity=digest(problem))
    from . import native_response_order as R
    calls=[f for f in problem['factors'] if f['kind']=='native_call']
    if calls:R.compile_calls(c,calls,problem['binding']['native_call_premise'])
    for s in stores_for(problem,domains,joint=True):c.store(s)
    for f in problem['factors']:
        kind=f['kind']
        if kind in ARITH or kind in ('native_call','source'):continue
        if kind=='linear':
            value=({},Q(f['constant']))
            for n,v in f['coefficients'].items():
                if Q(v):value=c.combine(value,c.word(n),Q(v))
            c.row(*value,strict=f['strict']);continue
        x=f['inputs'][0];y=f['output'];need(isinstance(x,str),'Shared native unary source word required')
        if kind=='equal':c.equal([(y,1),(x,-1)])
        elif kind=='neg':c.equal([(y,1),(x,1)],-O.TOP)
        elif kind=='relu':c.response(x,y)
        else:need(False,'Unadmitted connected native factor')
    c.system['native_problem']=digest(problem)
    written={n for f in problem['factors'] if f['kind'] not in ('linear','source')
             for n in (f['outputs'] if f['kind']=='native_call' else [f['output']])}
    sources=[f for f in problem['factors'] if f['kind']=='source']
    if sources:
        need(len(sources)==1,'One complete common source relation required')
        written.update(sources[0]['reads'])
        c.system['semantic_relation']=digest(sources[0])
    c.system['choice_words']=sorted(set(domains)-written)
    c.system['choice_law']='FunctionalSource.solution_iff/run_of_solution: actual native stores are determined by the common incoming words; this is split nomination only.'
    return c.system


def source_semantics(problem,native,costs):
    """Owned complete source factor, conjoined with the integer native rows.

    The factor keeps all unexpanded writers, full observers and the refusal
    clock. Its interval contraction is only a necessary image. Its exact
    source checker alone can accept a proposed original/record relationship.
    """
    from . import native_source_factor as F
    sources=[f for f in problem['factors'] if f['kind']=='source']
    if not sources:return None
    need(len(sources)==1,'Keep one complete source and one shared assignment')
    f=sources[0];scope=F.scope(f)
    def contract(ds):
        ports={n:ds[n] for n in scope}
        _,empty=F.contract(f,ports,native)
        result=dict(ds);result.update(ports)
        return result,empty
    def check(a):
        costs['complete_source_record_checks']+=1
        return F.calculate(f,a)
    return dict(identity=digest(f),contract=contract,check=check)


def solve_joint(region,*,max_charts=1,max_nodes=64,lp_seconds=5.,native=None):
    """The integer solver can inspect complete demand before chart selection."""
    p=expand(region);order=writer_order(p);cache={}
    def system(ds):
        key=digest(ds)
        if key not in cache:cache.clear();cache[key]=joint_chart_system(p,ds)
        return cache[key]
    def realize_joint(ds,a,costs):
        values,check=complete_record(p,order,ds,a,costs,native_calls=system(ds).get('native_calls',[]))
        if values is None or check['failed']:return None
        return O.joint_chart_assignment(system(ds),values)
    return I.solve_native(p,system,realize_joint,partition=lambda ds:None,max_charts=max_charts,
        max_nodes=max_nodes,lp_seconds=lp_seconds,law=LAW+'/joint-native-proof',propagation_rounds=1,native=native,
        semantics_for=lambda ds,costs:source_semantics(p,native,costs))


def complete_record(problem,order,domains,nominee,costs,*,native_calls=()):
    """Nominate one coherent native DAG record, then check its entire demand.

    This is a conditional boundary evaluation, not a source-original query.
    Its operation order within each actual writer is unchanged. The enclosing
    source still owns first refusal, unqueried outputs and actual state.
    """
    values={n:nominee.get(n,(d[0]+d[1])//2) for n,d in domains.items()}
    from . import native_source_factor as F
    for f in problem['factors']:
        if f['kind']!='source':continue
        values=F.complete_nominee(f,values)
        costs['complete_original_nominations']+=1
        if values is None:return None,dict(kind='source-refusal',failed=True)
        for n in F.scope(f):
            if not domains[n][0]<=values[n]<=domains[n][1]:
                return None,dict(kind='source-domain',word=n,returned=values[n],domain=list(domains[n]),failed=True)
    calls={r['factor_identity']:r for r in native_calls}
    for f in order:
        if f['kind']=='native_call':
            from . import native_response_order as R
            need(digest(f) in calls,'Complete native call needs its accepted numerical expansion')
            returned=R.complete_call(calls[digest(f)],values,costs)
            for n,v in returned.items():
                if n in domains and not domains[n][0]<=v<=domains[n][1]:
                    return None,dict(kind='native-domain',word=n,returned=v,domain=list(domains[n]))
            values.update(returned);continue
        xs=[W.value((8,23),values[x]) if isinstance(x,str) else Q(x['constant']) for x in f['inputs']]
        k=f['kind'];z=(xs[0]+xs[1] if k=='add' else xs[0]*xs[1] if k=='mul' else xs[0]/xs[1] if k=='div'
            else -xs[0] if k=='neg' else max(Q(0),xs[0]) if k=='relu' else xs[0])
        y=f['output'];v=W.rounded((8,23),z);costs['proposed_native_stores']+=1
        if v is None or not domains[y][0]<=v<=domains[y][1]:return None,dict(kind='native-domain',word=y,returned=v,domain=list(domains[y]))
        values[y]=v
    failed=[]
    for i,f in enumerate(problem['factors']):
        if f['kind']=='linear':
            q=Q(f['constant'])+sum((Q(c)*W.value((8,23),values[n]) for n,c in f['coefficients'].items()),Q(0))
            if q<0 or q==0 and f['strict']:failed.append(dict(factor=i,value=str(q),strict=f['strict']))
    return values,dict(kind='query',failed=failed)


def realize(problem,order,domains,nominee,costs):
    values,account=complete_record(problem,order,domains,nominee,costs)
    if values is None or account['failed']:return None
    system=chart_system(problem,domains)
    return O.integer_cell_assignment(system,values)


def pullback_read(order,domains,coefficients,*,identities=None):
    """Contract a complete numerical read before supporting native contacts.

    Caller premises are the admitted source order, its uniform word ranges,
    and any supplied exact affine identities (for example the checked fixed
    increment and integral-prefix contracts). This routine does not prove
    those premises. Unlike nominate_boundary it retains all contacts and
    refuses to discard ambiguous responses or genuinely varying products.
    It changes a proof expression, never the execution/refusal schedule.
    """
    from . import native_linear_relaxation as L
    q={n:Q(c) for n,c in coefficients.items() if Q(c)};bias=Q(0)
    need(set(q)<=set(domains),'Unbound complete numerical read')
    identities={} if identities is None else identities
    outputs=[f['output'] for f in order];need(len(set(outputs))==len(outputs),'Repeated source writer')
    positions={n:i for i,n in enumerate(outputs)}
    need(set(identities)<=set(outputs),'Identity names no actual source writer')
    contacts=[];unresolved=[];used=[];exact=0
    def value(x):
        if isinstance(x,dict):return Q(x['constant'])
        need(x in domains,'Missing source operand range')
        lo,hi=domains[x]
        return W.value((8,23),lo) if lo==hi else None
    def add(x,c):
        nonlocal bias
        fixed=value(x)
        if fixed is not None:bias+=c*fixed
        else:q[x]=q.get(x,Q(0))+c
    for i,f in reversed(list(enumerate(order))):
        y=f['output'];c=q.pop(y,Q(0))
        if not c:continue
        xs=f['inputs'];k=f['kind']
        need(y in domains and all(not isinstance(x,str) or positions.get(x,-1)<i for x in xs),
             'Actual source order is incomplete or cyclic')
        if y in identities:
            law=identities[y];terms={n:Q(a) for n,a in law['coefficients'].items() if Q(a)}
            need(terms and terms.get(y)==1 and law.get('proof'),'Bound monic source equality required')
            need(all(n==y or positions.get(n,-1)<i for n in terms),'Identity crosses a later source write')
            bias-=c*Q(law['constant'])
            for n,a in terms.items():
                if n!=y:add(n,-c*a)
            used.append(dict(output=y,proof=law['proof'],binding=law.get('binding')));exact+=1;continue
        fixed=value(y)
        if fixed is not None:bias+=c*fixed;exact+=1;continue
        if k in ('equal','neg'):
            add(xs[0],c if k=='equal' else -c);exact+=1;continue
        if k=='relu':
            lo,hi=domains[xs[0]]
            if lo>=ZERO:add(xs[0],c);exact+=1;continue
            if hi<=ZERO:exact+=1;continue
            q[y]=c;unresolved.append(dict(word=y,kind=k,reason='Response crosses zero; retain its exact source relationship'));continue
        vals=[value(x) for x in xs];identity=False
        if k=='add':
            terms=[(x,Q(1)) for x in xs];identity=any(v==0 for v in vals)
        elif k=='mul' and any(v is not None for v in vals):
            j=0 if vals[0] is not None else 1;v=vals[j]
            terms=[(xs[1-j],v)];identity=v in (-1,0,1)
        elif k=='div' and vals[1] is not None and vals[1]>0:
            terms=[(xs[0],1/vals[1])];identity=vals[1]==1
        else:
            q[y]=c;unresolved.append(dict(word=y,kind=k,reason='Retain unadmitted nonlinear or varying source relation'));continue
        for x,a in terms:add(x,c*a)
        if identity:exact+=1;continue
        rad=L.radius((8,23),domains[y])
        contacts.append(dict(output=y,kind=k,inputs=xs,coefficient=str(c),radius=str(rad),upper=str(abs(c)*rad)))
    q={n:c for n,c in q.items() if c}
    upper=sum((Q(r['upper']) for r in contacts),Q(0))
    return dict(law='complete-native-source-read-pullback/v1',coefficients={n:str(c) for n,c in q.items()},
        constant=str(bias),contact_upper=str(upper),contacts=contacts,used_identities=used,
        exact_steps=exact,unresolved=unresolved,
        proof=['SourceOperationRead.complete_source_read','SourceOperationRead.source_partition',
               'SourceField.read_contacts','OrderedPrefixContact.signed_prefix_budget'],
        identity='Input read = retained boundary read + constant + sum of complete signed native contacts, on ONE admitted source assignment.',
        premises='Caller must bind every source factor, range and supplied exact identity. All other consumers, native refusals and actual updates remain in the unchanged parent.',
        relaxation='Contact radii are supported separately after each actual store coefficient is joined. Distinct contacts can still share source operands; no joint attainment is asserted.',
        source_feasibility_resolved=False,future_warranty=False)


def nominate_boundary(problem,order,domains):
    """Pull the first signed demand back to its common boundary.

    This reuses the affine/native-contact expansion as a NOMINATION: the
    contact and any ambiguous response are not proved zero. Every proposed
    state must execute all actual stores and satisfy all queries afterwards.
    Failure cannot exclude any source state or response branch.
    """
    queries=[f for f in problem['factors'] if f['kind']=='linear']
    q={n:Q(c) for n,c in queries[0]['coefficients'].items()};ambiguous=[]
    def add(x,c):
        if isinstance(x,str):q[x]=q.get(x,Q(0))+c
    def constant(x):
        if isinstance(x,dict):return Q(x['constant'])
        if domains[x][0]==domains[x][1]:return W.value((8,23),domains[x][0])
        return None
    for f in reversed(order):
        c=q.pop(f['output'],Q(0))
        if not c:continue
        k=f['kind'];xs=f['inputs']
        if k in ('equal','neg'):add(xs[0],c if k=='equal' else -c)
        elif k=='relu':
            lo,hi=domains[xs[0]]
            if lo<ZERO<hi:ambiguous.append(xs[0])
            if lo+hi>2*ZERO:add(xs[0],c)
        elif k=='add':
            for x in xs:add(x,c)
        elif k=='mul':
            a,b=map(constant,xs)
            need(a is not None or b is not None,'Varying native product needs joint admission')
            if b is not None:add(xs[0],c*b)
            elif a is not None:add(xs[1],c*a)
        elif k=='div':
            b=constant(xs[1]);need(b is not None and b>0,'Native divisor needs fixed-positive admission');add(xs[0],c/b)
        else:need(False,'Unsupported native nomination primitive')
    written={f['output'] for f in order}
    nominee={n:ds[1] if q.get(n,0)>0 else ds[0] if q.get(n,0)<0 else (ds[0]+ds[1])//2 for n,ds in domains.items() if n not in written}
    return nominee,dict(method='Complete signed affine/contact pullback followed by actual native execution',
        boundary_coefficients={n:str(c) for n,c in q.items() if c},ambiguous_response_choices=ambiguous,
        status='Nomination only; omitted contacts and response choices grant no exclusion or fidelity theorem')


def solve(region,*,max_charts=8,max_nodes=64,lp_seconds=5.,nominate=True):
    p=expand(region);order=writer_order(p)
    need(not any(f['kind'] in ('native_call','source') for f in p['factors']),
         'Complete native responses/source relations require the joint-chart method')
    account=None
    if nominate:
        from collections import Counter
        from time import perf_counter
        start=perf_counter();fm,ds=W.validate(p);costs=Counter()
        a,method=nominate_boundary(p,order,ds);values,check=complete_record(p,order,ds,a,costs)
        account=dict(method=method,outcome=check,costs=dict(costs),seconds=perf_counter()-start)
        if values is not None and not check['failed']:
            need(all(W.calculate(f,values,fm) for f in p['factors']),'Coherent nomination failed exact native membership')
            return dict(law=LAW+'/native-proof',problem=digest(p),status='witness',assignment=values,
                costs=dict(costs),seconds=perf_counter()-start,nomination=account,propagation_rounds=1,
                source_membership_proved=False,scope='Complete native consumer witness on its conditional boundary; upstream originals, other observers and futures remain required')
    result=I.solve_native(p,lambda ds:chart_system(p,ds),lambda ds,a,c:realize(p,order,ds,a,c),
        partition=lambda ds:partition(p,ds),max_charts=max_charts,max_nodes=max_nodes,lp_seconds=lp_seconds,law=LAW+'/native-proof',propagation_rounds=1)
    if account is not None:result['nomination']=account
    return result


def verify(region,result,*,native=None):
    p=expand(region)
    if result['law']==LAW+'/joint-native-proof':
        return I.verify_native(p,result,lambda ds:joint_chart_system(p,ds),partition=lambda ds:None,
            law=LAW+'/joint-native-proof',propagation_rounds=1,native=native,
            semantics_for=lambda ds,costs:source_semantics(p,native,costs))
    return I.verify_native(p,result,lambda ds:chart_system(p,ds),partition=lambda ds:partition(p,ds),law=LAW+'/native-proof',propagation_rounds=1)


def verify_binding(problem,domain,queries,region,*,enclosure=None,native=None):
    expected=bind(problem,domain,queries,enclosure=enclosure,native=native,join=region.get('join','consumer'))
    need(expected==region,'Changed complete consumer/source/query binding')
    return dict(holds=True,source=region['source'],enclosing=region['enclosing'],
        statement=('The complete successful original relation and explicit native consumer are conjoined on shared words; positive records require actual source and full-observer authentication.' if region.get('join')=='relational-source' else
                   'Every complete enclosing source supplies this exact conditional consumer record; positive boundary attainment is a separate obligation'))


def describe(region):
    p=region['problem']
    return dict(id=region['id'],source=region['source'],components=[c['id'] for c in region['components']],
        boundary=region['boundary'],expanded=region['expanded'],queries=region['queries'],
        native_stores=sum(len(f['relation']['stores']) if f['kind']=='ordered' else f['kind']!='linear' for f in p['factors']),
        source_scope=region['source_scope'],source_membership_proved=False,new_future_warranty=False)


def acquire(problem,domain,queries,*,enclosure=None,native=None,method='joint-charts',join='consumer',**options):
    from . import native_source_factor as F
    region=bind(problem,domain,queries,enclosure=enclosure,native=native,join=join)
    source=next((f for f in region['problem']['factors'] if f['kind']=='source'),None)
    before=F.costs(source) if source is not None else {}
    need(method in ('joint-charts','partition-charts'),'Unknown native consumer proof method')
    result=solve_joint(region,native=native,**options) if method=='joint-charts' else solve(region,**options)
    attained=source is not None and result['status']=='witness'
    record=F.assignment(source,result['assignment']) if attained else None
    attempt=dict(law=LAW,region=region,result=result,source_query_excluded=result['status']=='excluded',
        original_witness=attained,whole_domain_topology_recovery=False,
        claim='Checked exclusion lifts to this complete original-domain query. A conditional native consumer witness must still satisfy all upstream source equations; unresolved leaves preserve the remaining obligation.')
    if source is not None:
        attempt['source_costs']={k:v-before[k] for k,v in F.costs(source).items()}
        attempt['claim']='The complete original source relation is conjoined. A positive witness includes one actual full source record and all observations; exclusions lift to the stated original query. Unresolved intervals and native ports are not source witnesses. No full-domain topology or new future warranty follows.'
    if attained:attempt['witness_record']=record
    return attempt


def verify_acquired(problem,domain,queries,attempt,*,enclosure=None,native=None):
    from . import native_source_factor as F
    need(attempt['law']==LAW,'Connected native-consumer attempt required')
    binding=verify_binding(problem,domain,queries,attempt['region'],enclosure=enclosure,native=native)
    checked=verify(attempt['region'],attempt['result'],native=native)
    source=next((f for f in attempt['region']['problem']['factors'] if f['kind']=='source'),None)
    attained=source is not None and checked['status']=='witness'
    need(attempt['source_query_excluded']==(checked['status']=='excluded') and attempt['original_witness']==attained and attempt['whole_domain_topology_recovery'] is False,
         'Conditional native feasibility was promoted beyond its source/coverage grade')
    if attained:
        need(attempt.get('witness_record')==F.assignment(source,attempt['result']['assignment']),
             'Changed complete actual source record or protected observations')
    else:need('witness_record' not in attempt,'A source witness needs an accepted complete original')
    if source is not None:
        checked['source_membership_proved']=attained
        checked['scope']='Conjoined complete source and native consumer. Positive records are actual original executions with protected observations; exclusions concern the stated successful-source query. Full-domain cover and future recovery remain separate.'
    return dict(**checked,source_binding=binding,source_query_excluded=attempt['source_query_excluded'],
        original_witness=attained,whole_domain_topology_recovery=False)
