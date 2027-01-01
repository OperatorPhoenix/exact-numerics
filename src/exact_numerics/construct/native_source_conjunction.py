"""Conjoin exact source components on shared native boundary words.

The source owns writer order and incidence. Components own their private
existentials; unlike boundary words, private chart auxiliaries may not alias
merely because two independently compiled components used the same name.
"""
from fractions import Fraction as Q
import numpy as np

from . import native_source_equations as E, native_source_prefix as P
from . import native_packet_prefix as G,native_source_packets as F
from . import ordered_native_return as O
try:
    from . import native_preimages as N
except ImportError:
    N = None  # type: ignore[assignment]
try:
    from . import native_response_order as R
except ImportError:
    R = None  # type: ignore[assignment]
try:
    from .topology_recovery_graph import need,digest
except ImportError:
    need = None  # type: ignore[assignment]
    digest = None  # type: ignore[assignment]

LAW='shared-complete-source-constraint-conjunction/v1'


def reduce_component(assembly,joined):
    """Preserve every actual common interface while eliminating private leaves.

    Called only on the source compiler's admitted, scoped component. Fixed or
    locally unused shared words remain boundary coordinates. Consumers retain
    the full native parent and every other component in the conjunction.
    """
    from . import native_rank_feasibility as I
    need(joined['source']==assembly.source.identity,'Different source reduction')
    # Source identifiers are arbitrary strings. Interface status is supplied
    # by the authenticated compiler, never inferred from an identifier prefix.
    protected=set(assembly.domains)&set(joined['domains'])
    protected.update(v for f in joined.get('shared_functions',[]) for v in f['outputs'].values())
    result=I.reduce_units(joined,protected=protected)
    checked=I.verify_unit_reduction(joined,result)
    return dict(system=result,checked=checked,source=assembly.source.identity,
        parent_scope=joined['scope'],source_feasibility_resolved=False,
        contract='Exact complete component boundary relation. Expand removed private words with system.expansion; retain all shared coordinates, other source equations, native guards and actual enclosing successors.')


def primitive_range(f,ds):
    """Source-only forward native image; every endpoint is cell checked."""
    def operand(x):
        if isinstance(x,str):return N.word(ds[x])
        v=Q(x['constant']);a=np.float32(float(v));need(Q(float(a))==v,'Literal native constant required')
        return np.array([a,a],'f4')
    xs=[operand(x) for x in f['inputs']];k=f['kind']
    if k=='relu':y=np.maximum(xs[0],np.float32(0))
    elif k=='equal':y=xs[0]
    elif k=='add':y=G.native_sums(xs[0],xs[1]).view('f4')
    elif k=='mul':
        a,b=xs;yy=F.product_columns(a,np.array([b,b],'f4')).view('f4');y=np.array([yy.min(),yy.max()],'f4')
    elif k=='div':
        need(xs[1][0]==xs[1][1] and xs[1][0]>0,'Fixed positive normalization divisor required')
        y=P._division(xs[0],xs[1])
    else:raise ValueError('Unadmitted primitive remains in the complete source')
    return [int(x) for x in N.rank(y)]


def compile_units(assembly,node,start,stop):
    """Bind exact remaining source writers using owned native/call compilers."""
    entry=next((w for w in assembly.writers if w['node']==node),None)
    need(entry is not None and entry['kind'] not in E.ORDERED|E.COPIES and
         entry['admission']!='unresolved-search-admission','Choose admitted non-ordered source equations')
    need(type(start)is type(stop)is int and 0<=start<stop<=entry['units'],'Complete source unit range required')
    factors=[f for i in range(start,stop) for f in assembly.unit(node,i)]
    from . import native_word_feasibility as W
    names={n for f in factors for n in W.scope(f)}
    ds={n:list(assembly.domains[n]) for n in names if n in assembly.domains}
    c=O.JointNativeCharts(ds,source=assembly.source.identity,identity=assembly.id);forward=[]
    for f in factors:
        k=f['kind']
        if k=='native_call':
            R.compile_calls(c,[f],assembly.native.contract);continue
        y=f['output'];bounds=primitive_range(f,c.system['domains']);before=c.system['domains'].get(y)
        if before is not None:bounds=[max(before[0],bounds[0]),min(before[1],bounds[1])]
        need(bounds[0]<=bounds[1],'The source equation excludes its supplied returned guard')
        c.system['domains'][y]=bounds
        if before is None:c.system['native_words'].append(y)
        forward.append(dict(output=y,ranks=bounds))
        if k=='relu':c.response(f['inputs'][0],y)
        elif k=='equal':c.equal([(y,1),(f['inputs'][0],-1)])
        else:
            operand=lambda x:dict(variable=x) if isinstance(x,str) else x
            c.store(dict(kind=k,left=operand(f['inputs'][0]),right=operand(f['inputs'][1]),output=y))
    coverage=dict(node=node,start=start,stop=stop,writer_binding=entry['binding'],kind=entry['kind'])
    c.system['source_coverage']=[coverage]
    return dict(law=LAW,assembly=assembly.id,source=assembly.source.identity,coverage=coverage,
        factors_digest=digest(factors),forward=forward,system=c.system,
        proof=['SourceFrontier.compiled_support_iff','GuardedSource.complete_graph','BoundarySupport.equivalence_of_record_expansions'],
        source_feasibility_resolved=False)


def query_system(assembly):
    """The complete signed demand, after exact source copy substitution."""
    queries=[assembly._rename(q) for q in assembly.queries]
    names={n for q in queries for n in q['coefficients']}
    c=O.JointNativeCharts({n:list(assembly.domains[n]) for n in names},source=assembly.source.identity,identity=assembly.id)
    for q in queries:
        form=({},Q(q['constant']))
        for n,v in q['coefficients'].items():form=c.combine(form,c.scale(c.word(n),Q(v)))
        c.row(*form,strict=q['strict'])
    return c.system


def _definitions(system):
    """Check exact defining rows in an already admitted integer component."""
    from math import gcd
    from . import native_rank_feasibility as I
    ds,rows=I.validate(system)
    keys={(tuple(sorted(r['coefficients'].items())),r['bias']) for r in rows}
    def present(cs,b):
        cs={n:v for n,v in cs.items() if v}
        for n in list(cs):
            need(n in ds,'Unbound claimed functional dependency')
            if ds[n][0]==ds[n][1]:b+=cs.pop(n)*ds[n][0]
        if not cs:return b>=0
        g=gcd(*cs.values()) or 1
        return (tuple(sorted((n,v//g) for n,v in cs.items())),b//g) in keys
    def equality(terms,b=0):
        cs={}
        for n,v in terms:cs[n]=cs.get(n,0)+v
        need(present(cs,b) and present({n:-v for n,v in cs.items()},-b),
             'Claimed shared function is missing its exact defining equality')
    return ds,present,equality


def native_value_view(system,required):
    """Reuse the complete original chart bank when appending native laws.

    This view supplies only extra rows. The authenticated original system,
    including every chart equation, source guard and integer domain, must be
    retained. Its old bytes need not be recompiled or re-executed.
    """
    need(system.get('law')=='exact-native-joint-chart-relation/v2','Complete native chart component required')
    ds,present,equality=_definitions(system)
    c=O.JointNativeCharts(system['domains'],source=system['source'],identity=system['relation'])
    c.system['native_words']=list(system['native_words'])
    for word in sorted(set(required)):
        need(word in system['native_words'] and word in ds,'Missing actual native word in retained component')
        lo,hi=ds[word];charts=O.rounding.rank_cells('binary32',lo,hi)['charts']
        c.charts[word]=charts
        if len(charts)==1:continue
        bank=system.get('chart_words',{}).get(word)
        need(isinstance(bank,dict) and bank.get('part_origin')=='own chart lower rank' and
             bank['intervals']==[[v['lower_rank'],v['upper_rank']] for v in charts] and
             len(bank['parts'])==len(bank['choices'])==len(charts),'Changed complete native chart cover')
        choices,parts=bank['choices'],bank['parts']
        need(len(set(choices+parts))==2*len(charts) and word not in choices+parts,'Aliased native chart coordinates')
        for b,z,chart in zip(choices,parts,charts,strict=True):
            width=chart['upper_rank']-chart['lower_rank']
            need(ds.get(b)==(0,1) and ds.get(z)==(0,width),'Changed complete chart coordinate domain')
            need(present({z:-1,b:width},0),'Missing shared native chart part guard')
        equality([(b,1) for b in choices],-1)
        equality([(z,1) for z in parts]+[(b,v['lower_rank']) for b,v in zip(choices,charts,strict=True)]+[(word,-1)])
        c.system['chart_words'][word]=bank
    return c


def shared_function_names(system,shared):
    """Identify proved FUNCTIONS of one actual shared word, before relaxation.

    Check the defining equations, not just helper names or metadata. Distinct
    finite ranks and one-hot selection give a unique bank; the integer native
    parity equation gives a unique half/open pair. Different chart covers and
    every unrecognized private construction keep their original local scope.
    """
    ds,present,equality=_definitions(system);shared=set(shared);names={};definitions=[]
    def binary(n):need(n in ds and 0<=ds[n][0]<=ds[n][1]<=1,'Actual binary selector domain required')
    def register(kind,word,parameters,outputs):
        key=dict(source=system['source'],kind=kind,word=word,parameters=parameters)
        base='@shared-source-function/'+digest(key)
        for suffix,n in outputs:
            need(n not in shared and n not in names,'Aliased functional read or source boundary')
            names[n]=base+'/'+suffix
        definitions.append(dict(**key,outputs={n:names[n] for _,n in outputs}))
    for word,bank in system.get('finite_source_banks',{}).items():
        if word not in shared:continue
        ranks=bank['ranks'];choices=bank['choices']
        need(ranks and all(type(v)is int for v in ranks) and ranks==sorted(set(ranks)) and
             len(choices)==len(ranks) and len(set(choices))==len(choices),'Distinct native carrier ranks required')
        for n in choices:binary(n)
        equality([(n,1) for n in choices],-1)
        equality([(word,1)]+[(n,-r) for n,r in zip(choices,ranks,strict=True)])
        register('finite-source-selection',word,ranks,[(str(i),n) for i,n in enumerate(choices)])
    for word,record in system.get('auxiliary',{}).items():
        if word not in shared:continue
        half,parity,closed=record['half'],record['open'],record['closed_parity']
        need(type(closed)is int,'Exact integer native closure required');binary(parity)
        equality([(word,1),(half,-2),(parity,1)],-closed)
        register('native-rank-parity',word,closed,[('half',half),('parity',parity)])
    return names,definitions


def _word_read_cells(ds,word,bank,parity):
    """Exact chart/helper guards on one rank; definitions checked by caller."""
    lo,hi=ds[word];charts=[(lo,hi)] if bank is None else bank['intervals']
    for j,(cl,ch) in enumerate(charts):
        left,right=max(lo,cl),min(hi,ch)
        if bank:
            valid=True
            for k,(b,z) in enumerate(zip(bank['choices'],bank['parts'],strict=True)):
                if not ds[b][0]<=int(k==j)<=ds[b][1]:valid=False;break
                if k!=j and not ds[z][0]<=0<=ds[z][1]:valid=False;break
            if not valid:continue
            z=bank['parts'][j];left=max(left,cl+ds[z][0]);right=min(right,cl+ds[z][1])
        for p in ((0,1) if parity else (0,)):
            a,b=left,right
            if parity:
                half,op,closed=parity['half'],parity['open'],parity['closed_parity']
                if not ds[op][0]<=p<=ds[op][1]:continue
                a=max(a,2*ds[half][0]+closed-p);b=min(b,2*ds[half][1]+closed-p)
                residue=(closed-p)%2;a+=(residue-a)%2;b-=(b-residue)%2
            if a<=b:yield dict(lower=a,upper=b,chart=j,chart_lower=cl,parity=p,step=2 if parity else 1)


def word_record_support(system,coefficients,*,domains=None,exclude=()):
    """Support each complete chart/parity read on ONE actual native rank.

    This consumes the existing exact chart definitions. It does not execute a
    source, solve upstream feasibility, or make different words independent
    in the source. The sum of word maxima is explicitly an outer bound.
    Unrecognized coordinates retain their old interval support.
    """
    cs={n:Q(c) for n,c in coefficients.items() if Q(c)}
    ds,present,equality=_definitions(system)
    need(set(cs)<=set(ds),'Unbound signed native-record read')
    narrowed={} if domains is None else domains
    need(set(narrowed)<=set(ds),'Unknown narrowed native-record coordinate')
    for n,b in narrowed.items():
        need(len(b)==2 and all(type(v)is int for v in b) and
             ds[n][0]<=b[0]<=b[1]<=ds[n][1],'Narrowing must preserve original integer carrier')
    ds={n:tuple(narrowed.get(n,b)) for n,b in ds.items()}
    exclude=set(exclude);owners={};banks={};aux=system.get('auxiliary',{})
    for word in system.get('native_words',[]):
        bank=system.get('chart_words',{}).get(word)
        names=[word]
        if bank:names+=bank['choices']+bank['parts']
        if word in aux:names += [aux[word]['half'],aux[word]['open']]
        need(len(set(names))==len(names) and not any(n in owners for n in names),
             'Native chart/parity banks alias different words')
        for n in names:owners[n]=word
        banks[word]=(names,bank,aux.get(word))
    words=sorted({owners[n] for n in cs if n in owners and
                  not(set(banks[owners[n]][0])&exclude)})
    # Reuse the existing validator for complete chart coverage and its actual
    # one-hot/rank/part equations. This is not trust in helper-name conventions.
    if words:
        native_value_view(system,words)
        shared_function_names(system,words)
    groups=[];consumed=set();total=Q(0)
    for word in words:
        names,bank,parity=banks[word];selected=set(names)&set(cs)
        candidates=[]
        for cell in _word_read_cells(ds,word,bank,parity):
            j,p,cl=cell['chart'],cell['parity'],cell['chart_lower']
            for rank in sorted({cell['lower'],cell['upper']}):
                values={word:rank}
                if bank:
                    for k,(choice,part) in enumerate(zip(bank['choices'],bank['parts'],strict=True)):
                        values[choice]=int(k==j);values[part]=rank-cl if k==j else 0
                if parity:
                    half,op,closed=parity['half'],parity['open'],parity['closed_parity']
                    values[op]=p;values[half]=(rank-closed+p)//2
                need(all(ds[n][0]<=v<=ds[n][1] for n,v in values.items()),'Candidate leaves its linked native carrier')
                value=sum((cs.get(n,Q(0))*v for n,v in values.items()),Q(0))
                candidates.append((value,rank,j,p))
        need(candidates,'Linked native word carrier is empty; retain its explicit exclusion obligation')
        value,rank,j,p=max(candidates)
        old=sum((max(cs[n]*v for v in ds[n]) for n in selected),Q(0))
        need(value<=old,'Joint native support exceeds the independent box')
        groups.append(dict(word=word,terms=sorted(selected),upper=str(value),box_upper=str(old),
            improvement=str(old-value),rank=rank,chart=j,parity=p,endpoint_checks=len(candidates),
            attainment='This word and its own linked helpers only; not a jointly attained source assignment'))
        consumed.update(selected);total+=value
    fallback={n:c for n,c in cs.items() if n not in consumed}
    remainder=sum((max(c*v for v in ds[n]) for n,c in fallback.items()),Q(0))
    old=sum((max(c*v for v in ds[n]) for n,c in cs.items()),Q(0))
    return dict(law='shared-native-word-record-support/v1',source=system['source'],relation=system['relation'],
        upper=str(total+remainder),box_upper=str(old),improvement=str(old-total-remainder),
        groups=groups,fallback_terms=len(fallback),fallback_upper=str(remainder),
        proof=['NativeSwitchPartition.symbolic_rank_unique','NativeSwitchPartition.joint_chart_iff',
               'NativeSwitchPartition.chart_parity_read','NativeSwitchPartition.chart_parity_read_upper',
               'SourceConstraintSearch.retained_read_account'],
        source_feasibility_resolved=False,source_attainment=False,future_warranty=False,
        remaining='Product, prefix and inter-word source dependencies are still relaxed by summing word supports. Complete original equations and consumers remain required.')


def word_record_profile(system,coefficients,*,domains=None):
    """Keep the COMPLETE rank law for later same-source composition."""
    checked=word_record_support(system,coefficients,domains=domains)
    cs={n:Q(c) for n,c in coefficients.items() if Q(c)}
    ds={n:tuple((domains or {}).get(n,b)) for n,b in system['domains'].items()};profiles=[]
    for group in checked['groups']:
        word=group['word'];bank=system.get('chart_words',{}).get(word);parity=system.get('auxiliary',{}).get(word);cells=[]
        for cell in _word_read_cells(ds,word,bank,parity):
            j,p,cl=cell['chart'],cell['parity'],cell['chart_lower'];a=cs.get(word,Q(0));b=Q(0)
            if bank:
                a+=cs.get(bank['parts'][j],Q(0))
                b+=cs.get(bank['choices'][j],Q(0))-cs.get(bank['parts'][j],Q(0))*cl
            if parity:
                h=cs.get(parity['half'],Q(0));a+=h/2
                b+=h*(p-parity['closed_parity'])/2+cs.get(parity['open'],Q(0))*p
            cells.append(dict(lower=cell['lower'],upper=cell['upper'],step=cell['step'],slope=str(a),offset=str(b)))
        need(max(Q(c['slope'])*r+Q(c['offset']) for c in cells for r in (c['lower'],c['upper']))==Q(group['upper']),
             'Complete rank profile differs from its checked support')
        profiles.append(dict(source=system['source'],word=word,relation=system['relation'],cells=cells,upper=group['upper']))
    return dict(law='complete-native-rank-read-profile/v1',source=system['source'],relation=system['relation'],
        profiles=profiles,fallback_upper=checked['fallback_upper'],fallback_terms=checked['fallback_terms'],
        upper=checked['upper'],proof=checked['proof'],scope='Exact rank functions on the admitted linked records; source image and future obligations remain with the caller.')


def merge_word_profiles(profiles,*,ranks=None):
    """Conjoin admitted carriers and add reads on ONE actual stored word."""
    need(profiles,'A complete admitted rank profile is required')
    first=profiles[0];need(all(p['source']==first['source'] and p['word']==first['word'] for p in profiles),'Different source word')
    def intersect(a,b):
        lo,hi=max(a['lower'],b['lower']),min(a['upper'],b['upper']);step=max(a['step'],b['step'])
        need(a['step'] in (1,2) and b['step'] in (1,2),'Unknown native rank progression')
        if step==2:
            if a['step']==b['step']==2 and a['lower']%2!=b['lower']%2:return None
            residue=(a if a['step']==2 else b)['lower']%2;lo+=(residue-lo)%2;hi-=(hi-residue)%2
        if lo>hi:return None
        return dict(lower=lo,upper=hi,step=step,slope=str(Q(a['slope'])+Q(b['slope'])),offset=str(Q(a['offset'])+Q(b['offset'])))
    cells=list(first['cells'])
    for p in profiles[1:]:cells=[c for a in cells for b in p['cells'] if (c:=intersect(a,b)) is not None]
    if ranks is not None:
        need(len(ranks)==2 and all(type(r)is int for r in ranks) and ranks[0]<=ranks[1],'Explicit admitted rank interval required')
        bound=dict(lower=ranks[0],upper=ranks[1],step=1,slope='0',offset='0')
        cells=[c for a in cells if (c:=intersect(a,bound)) is not None]
    need(cells,'Shared rank-profile carriers are inconsistent; retain that exclusion explicitly')
    upper=max(Q(c['slope'])*r+Q(c['offset']) for c in cells for r in (c['lower'],c['upper']))
    return dict(source=first['source'],word=first['word'],cells=cells,upper=str(upper),
        constituents=len(profiles),proof='SourceOperationRead.source_partition; NativeSwitchPartition.chart_parity_read_upper',
        source_attainment=False)


def joined_native_cell_support(profile,coefficient):
    """Support rank correction and contact on the SAME native return cell.

    The precursor may still be relaxed within this cell. Open edges produce
    a supremum bound, never an asserted attainable native/source witness.
    """
    c=Q(coefficient);candidates=[]
    lo=min(s['lower'] for s in profile['cells']);hi=max(s['upper'] for s in profile['cells'])
    charts=N.rank_cells('binary32',lo,hi)['charts']
    for s in profile['cells']:
        for ch in charts:
            a,b=max(s['lower'],ch['lower_rank']),min(s['upper'],ch['upper_rank'])
            if s['step']==2:a+=(s['lower']-a)%2;b-=(b-s['lower'])%2
            if a>b:continue
            edge='lower' if c>=0 else 'upper'
            correction=c*(Q(ch['value_offset'])-Q(ch[edge+'_offset']))
            for r in sorted({a,b}):
                value=Q(s['slope'])*r+Q(s['offset'])+correction
                candidates.append((value,r,edge,r%2==ch['closed_rank_parity']))
    need(candidates,'Empty joined native return carrier')
    upper,rank,edge,closed=max(candidates)
    return dict(law='joined-rank-correction-native-cell-support/v1',source=profile['source'],word=profile['word'],
        coefficient=str(c),upper=str(upper),rank=rank,precursor_edge=edge,edge_closed=closed,endpoint_checks=len(candidates),
        proof=['NativeSwitchPartition.chart_native_contact_upper','SourceOperationRead.grouped_source_lower'],
        premise='Every actual precursor and returned rank obey ONE admitted RNE cell; rank profile and native contact refer to that same stored word.',
        source_attainment=False,future_warranty=False,remaining='Precursor feasibility, other source words and complete original assignments remain required.')


def word_value_read(system,coefficients,*,domains=None):
    """Expose actual numerical values before supporting native-record slack.

    The selected slopes only choose an exact algebraic decomposition. They
    prove no approximation by themselves: the full residual is independently
    bounded by word_record_support on the same chart/parity records. Callers
    must merge the numerical coefficients at shared source addresses before
    substituting the actual writer equations or taking any further support.
    """
    cs={n:Q(c) for n,c in coefficients.items() if Q(c)};words=[]
    for word in system.get('native_words',[]):
        bank=system.get('chart_words',{}).get(word);aux=system.get('auxiliary',{}).get(word)
        names=[word]+([] if bank is None else bank['choices']+bank['parts'])
        if aux:names += [aux['half'],aux['open']]
        if any(n in cs for n in names):words.append(word)
    view=native_value_view(system,words);shared_function_names(system,words)
    residual=dict(cs);constant=Q(0);values={};profiles=[]
    for word in words:
        charts=view.charts[word];bank=system.get('chart_words',{}).get(word)
        aux=system.get('auxiliary',{}).get(word)
        lo,hi=(domains or {}).get(word,system['domains'][word])
        eligible=[(j,c) for j,c in enumerate(charts) if max(lo,c['lower_rank'])<=min(hi,c['upper_rank'])]
        need(eligible,'Empty native value carrier')
        # Source/range geometry chooses a basis; no observed outcome is fitted.
        j,c=max(eligible,key=lambda jc:(Q(jc[1]['slope'])*(min(hi,jc[1]['upper_rank'])-
                         max(lo,jc[1]['lower_rank'])), -jc[0]))
        slope=cs.get(word,Q(0))
        if bank:slope+=cs.get(bank['parts'][j],Q(0))
        if aux:slope+=cs.get(aux['half'],Q(0))/2
        alpha=slope/Q(c['slope']) if lo<hi else Q(0)
        form,bias=view.word(word)
        if alpha:
            values[word]=alpha;constant-=alpha*bias
            for n,a in form.items():residual[n]=residual.get(n,Q(0))-alpha*a
        profiles.append(dict(word=word,coefficient=str(alpha),nominated_chart=j,
            basis='largest admitted numerical chart width; exact residual retained'))
    residual={n:c for n,c in residual.items() if c}
    bound=word_record_support(system,residual,domains=domains)
    return dict(law='native-record-numerical-value-read/v1',source=system['source'],relation=system['relation'],
        numerical_coefficients={n:str(c) for n,c in values.items()},residual_constant=str(constant),
        residual_coefficients={n:str(c) for n,c in residual.items()},residual_upper=str(constant+Q(bound['upper'])),
        profiles=profiles,residual_support=bound,
        identity='Original signed record read = merged actual numerical-value read + complete residual. This is exact on the admitted chart/parity equations; only the residual support is relaxed.',
        proof=['NativeSwitchPartition.chart_parity_read','NativeSwitchPartition.chart_parity_read_upper',
               'SourceOperationRead.complete_source_read','SourceField.read_contacts'],
        source_feasibility_resolved=False,source_attainment=False,future_warranty=False)


def scoped_system(assembly,system,scope,*,share_functions=False):
    """Exact alpha-renaming of existential auxiliaries, not cloned sources.

    A native field word is common even when two source-valid forward ranges
    differ. Its private chart selectors need not have the same chart layout.
    Those local selectors therefore receive distinct existential names.
    """
    need(system['source']==assembly.source.identity and type(scope)is str and scope,'Source identity and component scope required')
    shared=set(assembly.domains)
    functions,definitions=shared_function_names(system,shared) if share_functions else ({},[])
    rename={n:n if n in shared else functions.get(n,'@source-component/'+scope+'/'+n) for n in system['domains']}
    need(len(set(rename.values()))==len(rename),'Component namespace collision')
    return dict(source=system['source'],relation=system.get('relation'),domains={rename[n]:list(d) for n,d in system['domains'].items()},
        rows=[dict(coefficients={rename[n]:v for n,v in row['coefficients'].items()},bias=row['bias'],strict=row['strict']) for row in system['rows']],
        shared_words=sorted(set(system['domains'])&shared),expansion=rename,
        law=LAW,scope=scope,shared_functions=definitions,
        proof=['NativeSwitchPartition.symbolic_rank_unique','NativeSwitchPartition.shared_finite_choice_unique',
               'BoundarySupport.equivalence_of_record_expansions'] if share_functions else [],
        source_feasibility_resolved=False)


def coverage(assembly,parts):
    """Account for source coverage without confusing encoding with feasibility."""
    done={w['node']:set() for w in assembly.writers}
    for p in parts:
        node=p['node'];entry=next((w for w in assembly.writers if w['node']==node),None)
        need(entry is not None and type(p['start'])is type(p['stop'])is int and
             0<=p['start']<p['stop']<=entry['units'],'Invalid source coverage claim')
        selected=set(range(p['start'],p['stop']))
        need(not (done[node]&selected),'Duplicate source writer coverage')
        done[node]|=selected
    missing=[dict(node=w['node'],kind=w['kind'],units=w['units']-len(done[w['node']]))
             for w in assembly.writers if len(done[w['node']])<w['units']]
    query_missing=[w for w in missing if w['node'] in assembly.query_cone]
    unresolved=assembly.describe()['unresolved_query_producers']
    return dict(law=LAW,assembly=assembly.id,missing=missing,query_missing=query_missing,
        unresolved_query_producers=unresolved,complete_query_equations=not query_missing and not unresolved,
        copies_substituted=len(assembly.aliases),complete_parent=assembly.parent,
        terminal_search_obligations=assembly.describe()['unresolved'],
        source_feasibility_resolved=False,
        scope='Complete conditional native equation encoding on one shared source assignment. Exclusion requires an exact unsatisfiability certificate; a witness requires the complete source, query, observers and actual state to authenticate. Unsearched terminals and all refusal paths remain in the actual parent.')


def _functional_columns(system,groups):
    """Conditional finite relations, with one shared carrier per group.

    Source admission is supplied by shared_product_image and the preserved
    exact parent expansion, not by this integer support operation.
    """
    from . import native_rank_feasibility as R
    ds,rows=R.validate(system);columns={};owners={};active={}
    for g in groups:
        word=g['word'];ranks=g['ranks']
        need(word in ds and word not in columns and ranks==sorted(set(ranks)) and ranks and
             all(type(r)is int for r in ranks) and g['columns'].get(word)==ranks,
             'Distinct complete functional inlet carrier required')
        cols={n:v for n,v in g['columns'].items() if n in ds}
        need(all(len(v)==len(ranks) and all(type(x)is int for x in v) for v in cols.values()),
             'Every retained functional column must use the same complete carrier')
        need(not(set(cols)&set(owners)),'Functional groups cannot independently own a shared coordinate')
        columns[word]=cols;active[word]=list(range(len(ranks)));owners.update({n:word for n in cols})
    forms=[]
    for row in rows:
        grouped={};other={}
        for n,c in row['coefficients'].items():
            if n in owners:grouped.setdefault(owners[n],[]).append((n,c))
            else:other[n]=c
        vals={g:[sum(c*columns[g][n][i] for n,c in terms) for i in active[g]] for g,terms in grouped.items()}
        forms.append((row['bias'],vals,other))
    return ds,columns,active,forms


def _column_upper(form,ds,active):
    bias,values,other=form
    maxima={g:max(v[i] for i in active[g]) for g,v in values.items()}
    upper=bias+sum(maxima.values())+sum(max(c*a,c*b) for n,c in other.items() for a,b in [ds[n]])
    return upper,maxima


def contract_functional_columns(system,groups,*,max_sweeps=32):
    """Exact source-necessary contraction; other groups/prefixes stay relaxed.

    A candidate inlet is excluded only when its COMPLETE signed group read,
    plus the upper support of all remaining operands, violates an actual row.
    Nonconvex carriers are saved explicitly. No optimizer or source run.
    """
    need(type(max_sweeps)is int and max_sweeps>0,'Positive finite sweep allowance required')
    ds,columns,active,forms=_functional_columns(system,groups)
    events=[];conflict=None;complete=False
    for sweep in range(max_sweeps):
        before=len(events)
        for g,cols in columns.items():
            removed=[i for i in active[g] if any(not ds[n][0]<=v[i]<=ds[n][1] for n,v in cols.items())]
            if removed:
                events.append(dict(kind='domain-filter',group=g,remove=removed))
                gone=set(removed);active[g]=[i for i in active[g] if i not in gone]
            if not active[g]:conflict=dict(kind='empty-group',group=g);break
            changes={}
            for n,v in cols.items():
                bounds=(max(ds[n][0],min(v[i] for i in active[g])),min(ds[n][1],max(v[i] for i in active[g])))
                if bounds!=ds[n]:changes[n]=list(bounds);ds[n]=bounds
            if changes:events.append(dict(kind='image-hull',group=g,bounds=changes))
        if conflict:break
        for j,form in enumerate(forms):
            upper,maxima=_column_upper(form,ds,active)
            if upper<0:conflict=dict(kind='row',row=j);break
            for g,values in form[1].items():
                removed=[i for i in active[g] if upper-maxima[g]+values[i]<0]
                if removed:
                    events.append(dict(kind='row-filter',group=g,row=j,remove=removed))
                    gone=set(removed);active[g]=[i for i in active[g] if i not in gone]
                    if not active[g]:conflict=dict(kind='empty-group',group=g);break
            if conflict:break
            upper,_=_column_upper(form,ds,active)
            if upper<0:conflict=dict(kind='row',row=j);break
            changes={}
            for n,c in form[2].items():
                lo,hi=ds[n];rest=upper-max(c*lo,c*hi)
                bounds=(max(lo,-(rest//c)),hi) if c>0 else (lo,min(hi,(-rest)//c))
                need(bounds[0]<=bounds[1],'Nonempty support produced an invalid integer interval')
                if bounds!=ds[n]:changes[n]=list(bounds);ds[n]=bounds
            if changes:events.append(dict(kind='row-bounds',row=j,bounds=changes))
        if conflict:break
        if len(events)==before:complete=True;break
    return dict(law='checked-shared-functional-image-contraction/v1',system=digest(system),groups=digest(groups),
        status='excluded' if conflict else 'unresolved',fixed_point=complete,sweeps=sweep+1,
        events=events,conflict=conflict,domains={n:list(d) for n,d in ds.items()},active=active,
        source_feasibility_resolved=False,
        scope='Conditional exact exclusions/contractions under admitted tuple relations. Different inlets and remaining prefixes still use outer support. Nonempty carriers are not a source witness.')


def verify_functional_columns(system,groups,result):
    """Check only the retained proof steps, not the discovery sweep/search."""
    need(result.get('law')=='checked-shared-functional-image-contraction/v1' and
         result.get('system')==digest(system) and result.get('groups')==digest(groups),
         'Changed functional contraction problem or shared image')
    ds,columns,active,forms=_functional_columns(system,groups)
    for event in result['events']:
        kind=event['kind']
        if kind in ('domain-filter','row-filter'):
            g=event['group'];removed=event['remove']
            need(g in active and removed and len(set(removed))==len(removed) and set(removed)<=set(active[g]),
                 'Repeated or noncurrent functional exclusion')
            if kind=='domain-filter':
                need(all(any(not ds[n][0]<=v[i]<=ds[n][1] for n,v in columns[g].items()) for i in removed),
                     'Excluded a tuple satisfying every retained domain')
            else:
                form=forms[event['row']];upper,maxima=_column_upper(form,ds,active)
                need(g in form[1] and all(upper-maxima[g]+form[1][g][i]<0 for i in removed),
                     'No complete signed-row exclusion of a removed inlet')
            gone=set(removed);active[g]=[i for i in active[g] if i not in gone]
        elif kind=='image-hull':
            g=event['group'];need(active[g],'Cannot take an empty image hull')
            for n,new in event['bounds'].items():
                v=columns[g][n];lo,hi=ds[n]
                exact=(max(lo,min(v[i] for i in active[g])),min(hi,max(v[i] for i in active[g])))
                need(all(type(x)is int for x in new) and lo<=new[0]<=exact[0]<=exact[1]<=new[1]<=hi,'Functional hull discards an admitted tuple')
                ds[n]=tuple(new)
        else:
            need(kind=='row-bounds','Unknown functional proof step')
            form=forms[event['row']];upper,_=_column_upper(form,ds,active)
            need(upper>=0,'Retain an explicit row conflict before further contraction')
            for n,new in event['bounds'].items():
                need(n in form[2],'Attempted independent contraction of a shared coordinate')
                c=form[2][n];lo,hi=ds[n];rest=upper-max(c*lo,c*hi)
                exact=(max(lo,-(rest//c)),hi) if c>0 else (lo,min(hi,(-rest)//c))
                need(all(type(x)is int for x in new) and lo<=new[0]<=exact[0]<=exact[1]<=new[1]<=hi,'Unjustified retained integer bound')
                ds[n]=tuple(new)
    conflict=result['conflict']
    if conflict:
        if conflict['kind']=='empty-group':need(not active[conflict['group']],'Functional carrier is not empty')
        else:need(conflict['kind']=='row' and _column_upper(forms[conflict['row']],ds,active)[0]<0,
                  'No complete negative row support')
    need(result['status']==('excluded' if conflict else 'unresolved') and
         result['domains']=={n:list(d) for n,d in ds.items()} and result['active']==active,
         'Verdict or saved frontier differs from checked proof')
    return dict(holds=True,status=result['status'],steps=len(result['events']),
        proof=['NativeSwitchPartition.shared_finite_packet_iff','DecidingComposition.SourceCeiling.groupedField_total',
               'SourceConstraintSearch.Exclusion.contract','SourceConstraintSearch.Exclusion.sound'],
        source_feasibility_resolved=False)


def _functional_selector_system(system,groups,active):
    """Owned shared_finite_packet_iff, centered using sum(choice)=1.

    Keep inlet words as explicit boundary ports. All projected columns have
    exact inverse expansions; every prior inequality and native prefix stays.
    The supplied active carriers must come from a checked contraction or be
    the complete original carriers. Their acquisition is not assumed here.
    """
    from . import native_rank_feasibility as R
    ds,columns,initial,_=_functional_columns(system,groups)
    need(set(active)==set(initial),'Every functional carrier must be declared')
    rows=list(R.validate(system)[1]);ds={n:list(d) for n,d in ds.items()};pivots=[];banks={}
    def eq(cs,b):
        cs={n:c for n,c in cs.items() if c};i=len(rows)
        rows.extend([dict(coefficients=cs,bias=b,strict=False),
                     dict(coefficients={n:-c for n,c in cs.items()},bias=-b,strict=False)])
        return i
    for g,cols in columns.items():
        chosen=active[g]
        need(chosen and chosen==sorted(set(chosen)) and set(chosen)<=set(initial[g]),
             'Distinct nonempty admitted functional carrier required')
        prefix='@shared-product/'+digest(dict(system=digest(system),group=g,active=chosen))
        selectors=[prefix+'/'+str(i) for i in chosen]
        need(not(set(selectors)&set(ds)),'Shared-selector collision')
        ds.update({n:[0,1] for n in selectors});eq({n:1 for n in selectors},-1)
        banks[g]=dict(indices=chosen,choices=selectors)
        for n,v in cols.items():
            anchor=v[chosen[0]]
            cs={n:1,**{s:anchor-v[i] for s,i in zip(selectors,chosen,strict=True) if v[i]!=anchor}}
            row=eq(cs,-anchor)
            if n!=g:pivots.append((row,n))
    return dict(domains=ds,rows=rows),pivots,banks


def replace_functional_columns(system,groups,active):
    """Exact shared-column replacement, preserving inlet and prefix ports."""
    from . import native_rank_feasibility as R
    augmented,pivots,banks=_functional_selector_system(system,groups,active)
    ds,rows=R.validate(augmented)
    replacement=R._substitute_units(ds,rows,pivots,set(active))
    replacement['input_sha256']=digest(augmented)
    return dict(law='exact-shared-functional-column-replacement/v1',system=digest(system),
        groups=digest(groups),active=active,banks=banks,augmented=digest(augmented),replacement=replacement,
        proof=['NativeSwitchPartition.shared_finite_packet_iff','NativeSwitchPartition.shared_finite_choice_unique',
               'SourceEquationSubstitution.unit_eliminate','BoundarySupport.equivalence_of_record_expansions'],
        scope='Exact conditional integer boundary relation. Inlet words and all nonfunctional coordinates retained. Continuous selector mixtures are not native witnesses.')


def verify_functional_replacement(system,groups,result):
    from . import native_rank_feasibility as R
    need(result.get('law')=='exact-shared-functional-column-replacement/v1' and
         result.get('system')==digest(system) and result.get('groups')==digest(groups),
         'Changed functional replacement source or tuples')
    augmented,pivots,banks=_functional_selector_system(system,groups,result['active'])
    need(result['banks']==banks and result['augmented']==digest(augmented) and
         [(e['equality'],e['variable']) for e in result['replacement']['expansion']]==pivots,
         'Changed shared selector or incomplete functional expansion')
    check=R.verify_unit_reduction(augmented,result['replacement'])
    return dict(holds=True,check=check,source_feasibility_resolved=False,
        premise='Caller verifies source tuples, active-carrier contraction and the prior exact source expansion')
