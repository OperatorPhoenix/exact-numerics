"""Stream the actual writer equations on one shared original/field assignment.

This is an assembly of owned source, row, normalization and native-call readers.
It does not flatten millions of private stores just to discover their size.
Copy equalities are substituted exactly; every outside name has an expansion.
Every remaining native row has an executable expansion and inverse contractor.
Unsupported calls stay named in the complete parent, never idealized.
"""
from collections import Counter
from copy import deepcopy
from math import prod
from time import perf_counter

try:
    from . import native_source_queries as Q
except ImportError:
    Q = None  # type: ignore[assignment]
try:
    from . import native_word_feasibility as W
except ImportError:
    W = None  # type: ignore[assignment]
try:
    from . import native_source_factor as F
except ImportError:
    F = None  # type: ignore[assignment]
try:
    from . import native_component_relaxation as C
except ImportError:
    C = None  # type: ignore[assignment]
from . import ordered_native_return as O
try:
    from . import native_response_order as R
except ImportError:
    R = None  # type: ignore[assignment]
try:
    from .topology_recovery_graph import digest, need
except ImportError:
    digest = None  # type: ignore[assignment]
    need = None  # type: ignore[assignment]

LAW='complete-source-equation-assembly/v1'
COPIES={'slice','reshape','gather'}
ORDERED={'conv2d','linear','spatial_mean'}


class Assembly:
    def __init__(self,graph,domain,queries,*,enclosure=None,native=None):
        self.q=Q.Query(graph,domain,queries,enclosure=enclosure,native=native)
        self.source=self.q.source;self.native=native;self.aliases={};self.writers=[]
        self.queries=deepcopy(queries);self.clock=list(self.source.by)
        # Word identities are shared across ALL components, not recreated at cuts.
        for w,row in [*self.source.inputs.items(),*self.source.by.items()]:
            if row['dtype']=='f32':
                for j in range(prod(row['shape'])):self.q.word(f'{w}[{j}]')
        self.initial={n:tuple(row['ranks']) for n,row in self.q.variables.items()}
        self.parent=F.make(graph,self.initial)
        self.components=C.condition_components(self.parent)
        self.ordered=O.NativeRowReader(graph)
        self.q.row_reader=self.ordered
        for w,n in self.source.by.items():
            kind=n['kind'];size=prod(n['shape'])
            if kind in COPIES:
                for j in range(size):
                    index=n['attrs']['start']+j if kind=='slice' else n['attrs']['indices'][j] if kind=='gather' else j
                    self.aliases[f'{w}[{j}]']=self.canonical(f'{n["inputs"][0]}[{index}]')
            entry=dict(node=w,kind=kind,source_clock=self.source.index[w],shape=n['shape'],
                       inputs=list(n['inputs']),binding=digest(n),
                       components=[c['id'] for c in self.components if w in c['source_nodes']])
            if kind in COPIES:
                entry.update(admission='exact-equality-substitution',units=0)
            elif kind in ORDERED:
                r=self.ordered.writers[w]
                entry.update(admission='exact-ordered-row-expansion',units=size,
                             private_stores_per_unit=r['stores_per_row']-1,
                             native_stores=size*r['stores_per_row'])
            elif kind in Q.EXACT:
                entry.update(admission='exact-native-primitive-expansion',units=size)
            elif kind=='sigmoid' and native is not None:
                entry.update(admission='conditional-complete-native-call',units=1)
            else:
                entry.update(admission='unresolved-search-admission',units=0,
                             retained_equation=n,
                             missing='Searchable native relation or proved total boundary elimination; full parent execution remains authoritative.')
            self.writers.append(entry)
        self.alias_groups={}
        for n in self.initial:self.alias_groups.setdefault(self.canonical(n),[]).append(n)
        self.domains={n:(max(self.initial[v][0] for v in group),min(self.initial[v][1] for v in group))
                      for n,group in self.alias_groups.items()}
        need(all(lo<=hi for lo,hi in self.domains.values()),'Copy equalities exclude the admitted source ranges')
        self.costs=Counter();self.call_expansions={}
        # Bind every complete call before any assessment. No outcome selects a lane.
        for entry in self.writers:
            if entry['admission']!='conditional-complete-native-call':continue
            try:
                factors=self.unit(entry['node'],0)
                need(len(factors)==1 and factors[0]['kind']=='native_call','Whole native array call required')
                relation=R.call_relations(factors[0],self.domains,native.contract)
                self.call_expansions[entry['node']]=relation
                entry.update(admission='exact-native-call-expansion',
                             native_stores=sum(len(r['stores']) for r in relation['relations']),
                             call_binding=digest(relation))
            except ValueError as error:
                entry.update(admission='unresolved-search-admission',units=0,missing=str(error))
        self.q.factors=[];self.q.pending.clear()
        roots={Q.address(self.source,n)[0] for q in queries for n in W.scope(q)}
        self.query_cone=set(self.source.cone(roots))
        self.id='native-source-equations-'+digest(self.describe(identity=False))

    def canonical(self,name):return self.aliases.get(name,name)

    def describe(self,*,identity=True):
        out=dict(law=LAW,source=self.source.identity,original_domain=digest(self.q.domain),
                 queries=self.queries,source_clock=self.clock,observations=self.source.outputs,
                 writers=self.writers,components=self.components,
                 source_words=len(self.initial),shared_words=len(self.domains),
                 copy_equalities=len(self.aliases),expansion=dict(self.aliases),
                 initial_domains=digest(self.initial),native_premise=None if self.native is None else self.native.contract['id'],
                 runtime=self.parent['runtime'],
                 range_premise=None if self.q.enclosure is None else dict(id=self.q.enclosure['id'],sha256=digest(self.q.enclosure),
                     premises=self.q.enclosure['report']['premises']),
                 ordered_native_stores=sum(w.get('native_stores',0) for w in self.writers if w['kind'] in ORDERED),
                 complete_parent_relation=self.parent['law'] if 'law' in self.parent else self.parent['kind'],
                 preservation='Exact numerical copy substitution and native writer expansion. Native guards, first refusal, complete outputs and actual updates remain in the parent.',
                 unresolved=[w['node'] for w in self.writers if w['admission']=='unresolved-search-admission'],
                 query_cone=self.source.ordered(self.query_cone),
                 unresolved_query_producers=[w['node'] for w in self.writers if w['admission']=='unresolved-search-admission' and w['node'] in self.query_cone],
                 source_feasibility_resolved=False,whole_domain_topology_recovery=False,
                 proof=['FunctionalSource.solution_iff','GuardedSource.projected_graph',
                        'SourceFrontier.binding','SourceFrontier.compiled_support_iff',
                        'BoundarySupport.equivalence_of_record_expansions',
                        'SourceConstraintSearch.projection_of_contraction'])
        if identity:out['id']=self.id
        return out

    def _rename(self,factor):
        f=deepcopy(factor)
        if f['kind']=='ordered':
            r=f['relation'];r['unsubstituted_relation']=r['id']
            r['boundary_substitution']={n:self.canonical(n) for n in r['incoming'] if self.canonical(n)!=n}
            r['incoming']={self.canonical(n):v for n,v in r['incoming'].items()}
            for s in r['stores']:
                for o in (s['left'],s['right']):
                    if 'variable' in o:o['variable']=self.canonical(o['variable'])
            r['id']='native-row-relation-'+digest({k:v for k,v in r.items() if k!='id'})
        elif f['kind']=='linear':
            from fractions import Fraction
            co={}
            for n,c in f['coefficients'].items():
                name=self.canonical(n);co[name]=co.get(name,Fraction(0))+Fraction(c)
            f['coefficients']={n:str(c) for n,c in co.items() if c}
        else:
            f['inputs']=[self.canonical(n) if isinstance(n,str) else n for n in f['inputs']]
            if 'outputs' in f:f['outputs']=[self.canonical(n) for n in f['outputs']]
            else:f['output']=self.canonical(f['output'])
        return f

    def unit(self,node,index):
        """Expand one complete writer row/call using the original source reader."""
        need(node in self.source.by,'Unknown source writer')
        n=self.source.by[node];kind=n['kind']
        need(type(index)is int and 0<=index<prod(n['shape']),'Invalid complete writer address')
        need(kind in Q.EXACT or kind=='sigmoid' and self.native is not None,
             'Unadmitted native writer remains an explicit source obligation')
        if kind in COPIES:return []
        need(kind!='sigmoid' or index==0,'Native calls retain their complete ordered vector')
        self.q.factors=[];self.q.unresolved=[];self.q.expanded=[];self.q.relations=[]
        self.q.array_calls.discard(node)
        # Query's ordinary worklist expands each writer once. A streamed inverse
        # may revisit a complete row, so recreate only that row's private stores.
        if kind=='eval_batch_norm':
            for suffix in ('center','scale','gain'):
                private=f'{node}[{index}]/'+suffix
                self.q.variables.pop(private,None);self.q.producers.pop(private,None)
        self.q.expand(f'{node}[{index}]')
        need(not self.q.unresolved,'Missing exact producer: '+str(self.q.unresolved))
        return [self._rename(f) for f in self.q.factors]

    def local_problem(self,node,index,domains=None):
        ds=self.domains if domains is None else domains;factors=self.unit(node,index)
        need(factors,'Copy equations are substituted; they have no remaining private problem')
        names={n for f in factors for n in W.scope(f)}
        variables={n:dict(format='binary32',ranks=list(ds.get(n,tuple(self.q.variables[n]['ranks'])))) for n in names}
        p=dict(schema=W.SCHEMA,variables=variables,factors=factors,
               binding=dict(source=self.source.identity,assembly=getattr(self,'id',None),node=node,address=index,
                            expansion='Actual source writer with exact shared copy substitution',
                            native_call_premise=None if self.native is None else self.native.contract))
        W.validate(p);return p

    def contract_unit(self,node,index,domains,costs):
        """Carry a necessary source/query restriction BACK through real equations.

        The local projection is conservative; its complete factors are exact.
        A surviving interval is not a witness or attained range. Whole source
        feasibility requires conjunction and repeated shared-variable search.
        """
        start=perf_counter();p=self.local_problem(node,index,domains)
        types,local=W.validate(p)
        for f in [*p['factors'],*reversed(p['factors'])]:
            costs['native_factor_contractions']+=1
            _,empty=W.contract_factor(f,types,local,1,native=self.native)
            if empty:
                costs['seconds']+=perf_counter()-start
                return dict(node=node,address=index,excluded=True,problem=digest(p))
        changed={}
        for n,b in local.items():
            if n in domains and tuple(b)!=tuple(domains[n]):changed[n]=list(b);domains[n]=tuple(b)
        costs['units']+=1;costs['seconds']+=perf_counter()-start
        return dict(node=node,address=index,excluded=False,changed=changed,problem=digest(p))

    def contract_queries(self,domains,costs):
        """The complete signed demand is part of the SAME equation problem."""
        kinds={n:(8,23) for n in domains};changed={}
        for index,q in enumerate(self.queries):
            f=self._rename(q);before={n:domains[n] for n in W.scope(f)}
            _,empty=W.contract_factor(f,kinds,domains,1,native=self.native)
            costs['complete_query_contractions']+=1
            if empty:return dict(excluded=True,query=index,changed=changed)
            changed.update({n:list(domains[n]) for n,b in before.items() if domains[n]!=b})
        return dict(excluded=False,changed=changed)

    def materialize(self,*,store_limit):
        """Use the owned factor/search interface, refusing an unpriced flatten.

        The exact complete parent remains conjoined for unsupported terminals.
        Its solver incidence is reported separately from explicit native rows.
        The limit controls construction work, never the declared source domain.
        """
        need(type(store_limit)is int and store_limit>0,'Explicit source-store construction limit required')
        required=sum(w.get('native_stores',4*w['units'] if w['kind']=='eval_batch_norm' else w['units']) for w in self.writers)
        need(required<=store_limit,'Full source expansion requires '+str(required)+' native stores; choose structured equations or explicitly fund construction')
        factors=[self._rename(q) for q in self.queries];variables={n:dict(format='binary32',ranks=list(b)) for n,b in self.domains.items()}
        for node,index in self.schedule(reverse=False):
            p=self.local_problem(node,index)
            factors.extend(p['factors'])
            for n,v in p['variables'].items():
                need(n not in variables or variables[n]==v,'Changed shared source-word domain')
                variables[n]=v
        parent=F.make(self.q.graph,self.domains)
        p=dict(schema=W.SCHEMA,variables=variables,factors=[parent,*factors],
               binding=dict(source=self.source.identity,assembly=self.id,domain=digest(self.q.domain),queries=digest(self.queries),
                            complete_source=True,source_clock=self.clock,observations=self.source.outputs,
                            native_call_premise=None if self.native is None else self.native.contract,
                            unadmitted_search_calls=self.describe()['unresolved'],
                            copy_expansion=self.aliases,
                            claim='Complete source relation plus explicit shared native equations. No native/source membership follows from a relaxed optimum.'))
        W.validate(p);return p

    def schedule(self,*,reverse=True):
        """A complete bounded pass, checkpointable at each actual source unit."""
        writers=reversed(self.writers) if reverse else self.writers
        for w in writers:
            for i in reversed(range(w['units'])) if reverse else range(w['units']):
                yield w['node'],i

    def expand_assignment(self,assignment):
        need(set(self.domains)<=set(assignment),'Every shared source field is required')
        return {n:assignment[self.canonical(n)] for n in self.initial}

    def authenticate_record(self,assignment):
        """The same complete original must realize ALL fields and observers."""
        values=self.expand_assignment(assignment)
        need(all(self.initial[n][0]<=v<=self.initial[n][1] for n,v in values.items()),
             'Record leaves its original/query source ranges')
        need(F.calculate(self.parent,values),'Complete original equations, guards or shared returns disagree')
        return dict(holds=True,source=self.source.identity,assembly=self.id,
                    scope='Complete successful source record; satisfying a query is a separate check')


def contract_request(assembly,node,index,restrictions):
    writer=next((w for w in assembly.writers if w['node']==node),None)
    need(writer is not None and type(index)is int and 0<=index<writer['units'],
         'Choose an admitted complete source writer unit; eliminated copies and unsupported calls are explicit in the plan')
    ds=dict(assembly.domains);need(isinstance(restrictions,dict),'Explicit shared-word restrictions required')
    for n,b in restrictions.items():
        need(n in ds and isinstance(b,list) and len(b)==2 and all(type(v)is int for v in b),
             'Restrictions must name admitted shared native words')
        need(ds[n][0]<=b[0]<=b[1]<=ds[n][1],'A request cannot enlarge the admitted source domain')
        ds[n]=tuple(b)
    before=dict(ds);costs=Counter();query=assembly.contract_queries(ds,costs)
    result=None if query['excluded'] else assembly.contract_unit(node,index,ds,costs)
    return dict(law=LAW,assembly=assembly.id,source=assembly.source.identity,node=node,address=index,
                restrictions=restrictions,query_contraction=query,result=result,
                changed={n:list(b) for n,b in ds.items() if b!=before[n]},
                excluded=query['excluded'] or result['excluded'],costs=dict(costs),
                statement='Necessary contraction of the complete query and this exact source equation, under the listed shared restrictions. Nonempty ranges are not feasible or attained originals.',
                full_original_domain_coverage=False,new_future_warranty=False)
