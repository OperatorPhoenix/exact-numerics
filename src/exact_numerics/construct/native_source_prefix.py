"""Exact composed native product/prefix cells on complete source rows.

Reuse the actual row reader, uniform native grids, interval preimages and
shared integer compiler. Forward ranges admit identities; they are not source
images. Every failed grid admission keeps its original native operation.
"""
from collections import Counter
from fractions import Fraction as Q
import numpy as np

from . import native_packet_prefix as G, native_source_packets as P
try:
    from . import native_preimages as N
except ImportError:
    N = None  # type: ignore[assignment]
try:
    from . import ordered_contacts as C
except ImportError:
    C = None  # type: ignore[assignment]
try:
    from .topology_recovery_graph import need, digest
except ImportError:
    need = None  # type: ignore[assignment]
    digest = None  # type: ignore[assignment]

LAW='complete-source-composed-native-prefix/v1'


def _grid(lo,hi):
    a,b=[np.ascontiguousarray(x).view('u4') for x in (lo,hi)]
    am,bm=a&0x7fffffff,b&0x7fffffff;e=am>>23;f=bm>>23
    valid=((a>>31)==(b>>31))&(e==f)&(e>=2)&(e<255)&((np.minimum(am,bm)&0x7fffff)>0)
    return valid,e.astype('i2')-150


def _division(a,b):
    need(np.isfinite(b).all() and (b>0).all(),'Finite positive stored divisor required')
    y=np.divide(a,b,dtype='f4');lo,hi,even=P.cells32(y.view('u4'))
    # Each midpoint has at most 25 bits; multiplying by the 24-bit divisor
    # is exact in binary64. Binary32 exponents fit that wider normal range.
    x=a.astype('f8');d=b.astype('f8');low=lo*d;high=hi*d
    need(bool(np.all(((x>low)|((x==low)&even))&((x<high)|((x==high)&even)))),
         'Division endpoint violates its exact native cell')
    return y


def bind(assembly,node,start,stop):
    """Bind complete ordered rows, preserving each shared source operand."""
    need(node in assembly.ordered.writers,'Actual ordered source writer required')
    extent=assembly.ordered.writers[node]['rows']
    need(type(start)is type(stop)is int and 0<=start<stop<=extent,'Complete source row range required')
    relations=[assembly.unit(node,j)[0]['relation'] for j in range(start,stop)]
    count=len(relations[0]['stores']);size=stop-start
    need(all(len(r['stores'])==count for r in relations),'Unequal ordered row extents')
    ranges=np.empty((size,count,2),'u4');mode=np.zeros((size,count),'u1')
    h_exp=np.zeros((size,count),'i2');d_exp=np.zeros((size,count),'i2')
    increments=np.zeros((size,count),'f8');values={}
    def operand(row,o):
        if 'constant' in o:
            v=Q(o['constant']);w=np.float32(float(v));need(Q(float(w))==v,'Exactly stored source constant required')
            return (w,w)
        name=o['variable']
        if name in values:return values[name]
        need(name in assembly.domains,'Unbound shared source input')
        return tuple(N.word(assembly.domains[name]))
    uses=[Counter(o['variable'] for s in r['stores'] for o in (s['left'],s['right']) if 'variable' in o) for r in relations]
    for i in range(count):
        steps=[r['stores'][i] for r in relations];kind=steps[0]['kind']
        need(all(s['kind']==kind for s in steps),'Changed native store order')
        left=np.asarray([operand(j,s['left']) for j,s in enumerate(steps)],dtype='f4')
        right=np.asarray([operand(j,s['right']) for j,s in enumerate(steps)],dtype='f4')
        if kind=='mul':
            need(np.all(left[:,0]==left[:,1]),'Source ordered product has a varying coefficient')
            y=P.product_columns(left[:,0],right).view('f4');y=np.sort(y,axis=1)
        elif kind=='div':
            need(np.all(right[:,0]==right[:,1]),'Fixed ordered divisor required')
            y=_division(left,right)
        else:
            need(kind=='add','Unadmitted ordered primitive')
            y=G.native_sums(left,right).view('f4')
            model=C.variable_grid((left[:,0],left[:,1]),(right[:,0],right[:,1]),(y[:,0],y[:,1]))
            strict,v,_=C.increment_cell((left[:,0],left[:,1]),(right[:,0],right[:,1]),(y[:,0],y[:,1]))
            mode[:,i]=np.where(strict,2,0);increments[:,i]=v
            # A zero addition is exact on every finite numerical prefix.
            zero=(right[:,0]==0)&(right[:,1]==0);mode[zero,i]=1
            if i and relations[0]['stores'][i-1]['kind']=='mul':
                private=np.asarray([s['right']=={'variable':r['stores'][i-1]['output']} and
                    uses[j][r['stores'][i-1]['output']]==1 for j,(s,r) in enumerate(zip(steps,relations,strict=True))])
                pg,de=_grid(right[:,0],right[:,1]);he=model['exponent']
                nested=private&model['admitted']&pg&(he>de)&~strict&~zero
                mode[nested,i]=3;h_exp[nested,i]=he[nested];d_exp[nested,i]=de[nested]
        ranges[:,i]=y.view('u4')
        for j,s in enumerate(steps):values[s['output']]=tuple(y[j])
    arrays=dict(ranges=ranges,mode=mode,h_exp=h_exp,d_exp=d_exp,increment=increments.view('u4').reshape(size,count,2))
    out=dict(law=LAW,assembly=assembly.id,source=assembly.source.identity,node=node,start=start,stop=stop,
        relations=[r['id'] for r in relations],arrays=G.hashes(arrays),native_stores=size*count,
        counts={str(i):int(np.count_nonzero(mode==i)) for i in range(4)},
        modes={'0':'exact native cell','1':'zero addition','2':'uniform fixed increment','3':'joint product/addition preimage'},
        proof=['NativeSwitchPartition.nested_grid_cell_preimage','NativeSwitchPartition.aligned_grid_increment',
               'OrderedRoundingImage.rounded_sum_mono','BoundarySupport.equivalence_of_record_expansions'],
        scope='Complete numerical row boundary on the unchanged shared source ranges, with exact expansion and every unsupported native store retained.',
        source_feasibility_resolved=False,full_source_executions=0)
    out['id']='native-composed-prefix-'+digest(out);return out,arrays


def verify(assembly,program,arrays):
    expected,values=bind(assembly,program['node'],program['start'],program['stop'])
    need(program==expected and set(values)==set(arrays) and all(np.array_equal(values[k],arrays[k]) for k in values),
         'Changed shared source operands, native ranges, grids or composed cell')
    return dict(holds=True,id=program['id'],rows=program['stop']-program['start'])


def nested_cell(c,step,product,h,d):
    """Compile a VERIFIED joint cell; both returned-word and input stay shared."""
    from math import lcm
    need(h>0 and d>0 and h/d>=2 and (h/d).denominator==1,'Admitted nested grids required')
    ratio=int(h/d);need(ratio&(ratio-1)==0,'Native dyadic grid ratio required')
    y=step['output'];s=c.operand(step['left']);z=c.product(product['left'],product['right'])
    delta=c.combine(c.word(y),s,-1);p=c.parity(y)
    # The product interval endpoints have parity (m+p)%2. For dyadic ratios,
    # m=1 or m is even; this strictness is linked to the SAME returned parity.
    q=({p:-Q(1)},Q(1)) if ratio==2 else ({p:Q(1)},Q(0))
    for difference in (c.combine(z,delta,-1),c.combine(delta,z,-1)):
        cs,bias=c.combine(difference,({p:-d},h/2+d/2))
        den=lcm(bias.denominator,*(v.denominator for v in cs.values()))
        row={n:den*v for n,v in cs.items()};offset=den*bias-q[1]
        for n,v in q[0].items():row[n]=row.get(n,0)-v
        c.row(row,offset)


def integral_equalities(assembly,program,arrays,address):
    """Read already proved exact additions from complete paid native ranges.

    This consumes aligned_integral_increment, also used by recurrence_terms.
    Products, shared operands and every source clock store remain. The output
    equations use numerical word values, never independently chosen errors.
    """
    need(program['id']=='native-composed-prefix-'+digest({k:v for k,v in program.items() if k!='id'}) and
         G.hashes(arrays)==program['arrays'],'Changed complete source range record')
    need(program['assembly']==assembly.id and program['source']==assembly.source.identity and
         type(address)is int and program['start']<=address<program['stop'],'Unbound same-source row')
    j=address-program['start'];r=assembly.unit(program['node'],address)[0]['relation']
    need(r['id']==program['relations'][j],'Changed actual ordered source relation')
    values=arrays['ranges'][j].view('f4');index={s['output']:i for i,s in enumerate(r['stores'])}
    def bounds(o):
        if 'constant' in o:
            v=np.float32(float(Q(o['constant'])));need(Q(float(v))==Q(o['constant']),'Unstored source literal')
            return (v,v)
        n=o['variable']
        return values[index[n]] if n in index else N.word(assembly.domains[n])
    candidates=[i for i,s in enumerate(r['stores']) if s['kind']=='add' and int(arrays['mode'][j,i])==0]
    admitted={};grid=zero=np.zeros(len(candidates),bool)
    if candidates:
        left=np.asarray([bounds(r['stores'][i]['left']) for i in candidates],dtype='f4')
        right=np.asarray([bounds(r['stores'][i]['right']) for i in candidates],dtype='f4')
        returned=values[candidates]
        m=C.variable_grid((left[:,0],left[:,1]),(right[:,0],right[:,1]),(returned[:,0],returned[:,1]))
        integral,_,_=C._grid_membership((right[:,0],right[:,1]),m['exponent'])
        grid=m['admitted']&integral
        zero=((left[:,0]==0)&(left[:,1]==0))|((right[:,0]==0)&(right[:,1]==0))
        admitted={i:('zero' if zero[k] else 'integral-grid') for k,i in enumerate(candidates) if zero[k] or grid[k]}
    forms={};equations=[]
    def form(o):return ({},Q(o['constant'])) if 'constant' in o else forms.get(o['variable'],({o['variable']:Q(1)},Q(0)))
    from .ordered_native_return import JointNativeCharts as J
    for i,s in enumerate(r['stores']):
        y=s['output'];code=int(arrays['mode'][j,i])
        if code in (1,2):
            v=Q(float(arrays['increment'][j,i].view('f8')[0])) if code==2 else Q(0)
            forms[y]=J.combine(form(s['left']),({},v))
        else:
            forms[y]=({y:Q(1)},Q(0))
            if i in admitted:
                cs,b=J.combine(forms[y],J.combine(form(s['left']),form(s['right'])),-1)
                equations.append(dict(store=i,kind=admitted[i],coefficients={n:str(v) for n,v in cs.items()},constant=str(b)))
    return dict(law='source-native-integral-prefix-equalities/v1',source=assembly.source.identity,assembly=assembly.id,
        program=program['id'],address=address,relation=r['id'],equations=equations,
        proof=['NativeSwitchPartition.aligned_integral_increment','BoundarySupport.equivalence_of_record_expansions'],
        scope='Uniform necessary equalities of the same complete source records; product contacts and all original equations/guards remain. No original witness or coverage inferred.')


def add_integral_equalities(c,contract):
    """Conjoin the source law in the existing word charts, without new ports."""
    need(c.system['source']==contract['source'],'Different source for exact native equalities')
    start=len(c.system['rows'])
    for equation in contract['equations']:
        form=({},Q(equation['constant']))
        for n,v in equation['coefficients'].items():
            need(n in c.system['domains'],'Missing actual shared native word')
            form=c.combine(form,c.scale(c.word(n),Q(v)))
        c.equal(list(form[0].items()),form[1])
    return dict(equations=len(contract['equations']),rows=len(c.system['rows'])-start)


def dyadic_grid(value):
    """Largest power-of-two divisor of an exact literal; None denotes zero."""
    q=Q(value)
    if not q:return None
    n,d=abs(q.numerator),q.denominator
    need(d&(d-1)==0,'A stored dyadic numerical literal is required')
    return (n&-n).bit_length()-1-(d.bit_length()-1)


def range_grid(lower,upper):
    """Uniform binary32 value grid, including zero and binade boundaries."""
    lo,hi=np.float32(lower),np.float32(upper)
    need(np.isfinite(lo) and np.isfinite(hi) and lo<=hi,'Finite complete native range required')
    if lo==hi:return dyadic_grid(Q(float(lo)))
    if lo<=0<=hi:return -149
    bits=int(np.array([min(abs(lo),abs(hi))],dtype='f4').view('u4')[0])
    return max((bits>>23)-150,-149)


def inherited_grid_row(assembly,program,arrays,address):
    """Necessary arithmetic image of the actual complete ordered row.

    Inlets retain their proved complete ranges; no particular input is run.
    Propagate an integer dyadic lattice through actual ordered stores, using
    accepted fixed increments where available. This can be much stronger than
    the format carrier of a cancellation prefix whose interval contains zero.
    """
    # Reuse the same source/range authentication, including the actual row id.
    bound=integral_equalities(assembly,program,arrays,address)
    j=address-program['start'];r=assembly.unit(program['node'],address)[0]['relation']
    values=arrays['ranges'][j].view('f4');grids={};records=[];constants={}
    def incoming(o):
        if 'constant' in o:
            k=o['constant']
            if k not in constants:constants[k]=dyadic_grid(k)
            return constants[k]
        n=o['variable']
        if n not in grids:grids[n]=range_grid(*N.word(assembly.domains[n]))
        return grids[n]
    def finer(a,b):return b if a is None else a if b is None else min(a,b)
    for i,s in enumerate(r['stores']):
        a,b=incoming(s['left']),incoming(s['right']);k=s['kind'];code=int(arrays['mode'][j,i])
        native=range_grid(*values[i]);rule=k
        if code in (1,2):
            need(k=='add','Only an admitted actual addition can use a fixed increment')
            inc=Q(float(arrays['increment'][j,i].view('f8')[0])) if code==2 else Q(0)
            precursor=finer(a,dyadic_grid(inc));rule='accepted-fixed-increment'
        elif k=='add':precursor=finer(a,b)
        elif k=='mul':precursor=None if a is None or b is None else a+b
        elif k=='div':
            literal=s['right'].get('constant')
            q=Q(literal) if literal is not None else None
            if q is not None and q>0 and abs(q.numerator)&(abs(q.numerator)-1)==0:
                precursor=None if a is None else a-dyadic_grid(q)
            else:precursor=native;rule='retained-native-division-range'
        else:raise ValueError('Unadmitted native operation in inherited grid')
        # Both independently proved dyadic memberships hold, so use their
        # intersection. None means exact zero, not an unknown/freed grid.
        exponent=None if native is None or precursor is None else max(native,precursor,-149)
        grids[s['output']]=exponent
        records.append(dict(word=s['output'],store=i,exponent=exponent,format_exponent=native,rule=rule))
    return dict(law='source-inherited-native-grid/v1',source=assembly.source.identity,assembly=assembly.id,
        program=program['id'],address=address,relation=r['id'],records=records,
        proof=['NativeSwitchPartition.nested_grid_return','NativeSwitchPartition.grid_nonzero_lower'],
        applicability='Complete source-bound inlet/range record and actual ordered native stores; numerical signed-zero quotient.',
        scope='Necessary source-image lattice. No assertion that the remaining multiples are reachable or a decision is constant.')


def grid_chart_exclusions(system,contracts):
    """Exclude an old chart only when it contains no inherited lattice point."""
    from math import ceil,floor
    from . import native_source_conjunction as J,ordered_native_return as O
    by_word={r['word']:r for c in contracts for r in c['records'] if r['word'] in system.get('chart_words',{})}
    need(all(c['source']==system['source'] and c['assembly']==system['relation'] for c in contracts),
         'Changed source or original context for inherited grids')
    # Check existing chart equations once; no new interpretation of the word.
    view=J.native_value_view(system,by_word);excluded=[]
    for n,rec in by_word.items():
        exponent=rec['exponent'];g=None if exponent is None else O.rounding.power2(exponent)
        bank=system['chart_words'][n]
        for i,chart in enumerate(view.charts[n]):
            slope=Q(chart['slope']);offset=Q(chart['value_offset'])
            lo=slope*chart['lower_rank']+offset;hi=slope*chart['upper_rank']+offset
            empty=not(lo<=0<=hi) if g is None else ceil(lo/g)>floor(hi/g)
            if empty:
                excluded.append(dict(word=n,chart=i,choice=bank['choices'][i],part=bank['parts'][i],
                    ranks=bank['intervals'][i],values=[str(lo),str(hi)],exponent=exponent,
                    reason='no integer multiple in complete chart value interval'))
    return dict(law='source-inherited-native-chart-exclusion/v1',source=system['source'],assembly=system['relation'],
        exclusions=excluded,scope='Conjoin with the unchanged original source component; each excluded choice and part is zero. Surviving choices are not original witnesses.')


def compile_row(c,assembly,program,arrays,address,*,external=()):
    """Consume a verified row component in the existing shared native compiler."""
    need(N.format_spec(c.format)==N.format_spec('binary32'),'Composed source prefixes require binary32')
    need(program['id']=='native-composed-prefix-'+digest({k:v for k,v in program.items() if k!='id'}) and
         G.hashes(arrays)==program['arrays'],'Changed composed source contract')
    need(c.system['source']==assembly.source.identity==program['source'] and assembly.id==program['assembly'],
         'Different complete source or original domain')
    need(type(address)is int and program['start']<=address<program['stop'],'Unbound complete source row')
    j=address-program['start'];r=assembly.unit(program['node'],address)[0]['relation']
    need(r['id']==program['relations'][j],'Changed actual source row')
    private={s['output'] for s in r['stores'][:-1]}
    need(not private.intersection(c.system['domains']) and not private.intersection(external) and
         not any((n,'value') in c.forms for n in private),'A private source word has another range/reader; retain its complete relation')
    for n in r['incoming']:
        a,b=assembly.domains[n]
        need(n in c.system['domains'] and a<=c.system['domains'][n][0]<=c.system['domains'][n][1]<=b,
             'Shared inlet leaves its bound source carrier')
    returned=r['output'];forward=[int(v) for v in N.rank(arrays['ranges'][j,-1].view('f4'))]
    need(returned in c.system['domains'] and returned not in c.charts and (returned,'value') not in c.forms,
         'Compile the complete returned source word before any use')
    old=c.system['domains'][returned];forward=[max(forward[0],old[0]),min(forward[1],old[1])]
    need(forward[0]<=forward[1],'Returned source guard excludes its uniform forward range')
    c.system['domains'][returned]=forward
    start_rows=len(c.system['rows']);start_words=len(c.system['domains']);counts=Counter()
    skip={i-1 for i,s in enumerate(r['stores']) if i and s['kind']=='add' and int(arrays['mode'][j,i]) in (1,2,3)
          and s['right']=={'variable':r['stores'][i-1]['output']} and r['stores'][i-1]['kind']=='mul'}
    for i,s in enumerate(r['stores']):
        if i in skip:counts['eliminated_products']+=1;continue
        code=int(arrays['mode'][j,i]);y=s['output']
        if code in (1,2):
            current=c.operand(s['left']);v=Q(float(arrays['increment'][j,i].view('f8')[0])) if code==2 else Q(0)
            c.forms[(y,'value')]=c.combine(current,({},v));counts['exact_prefix_substitutions']+=1
        else:
            bounds=[int(v) for v in N.rank(arrays['ranges'][j,i].view('f4'))]
            if y in c.system['domains']:
                old=c.system['domains'][y];bounds=[max(old[0],bounds[0]),min(old[1],bounds[1])]
                need((y,'value') not in c.forms and y not in c.charts,'Returned row was compiled before its source relation')
            else:c.system['native_words'].append(y)
            need(bounds[0]<=bounds[1],'Returned source guard excludes its uniform forward range')
            c.system['domains'][y]=bounds
            if code==3:
                nested_cell(c,s,r['stores'][i-1],Q(2)**int(arrays['h_exp'][j,i]),Q(2)**int(arrays['d_exp'][j,i]))
                counts['composed_native_pairs']+=1
            else:c.store(s);counts['original_native_cells']+=1
        # Only source-private exact prefix copies are replaced. A returned
        # field still has its actual native word and inherited guard.
        if y==r['output'] and code in (1,2):
            form=c.forms.pop((y,'value'));eq=c.combine(c.word(y),form,-1);c.equal(list(eq[0].items()),eq[1])
    exact=integral_equalities(assembly,program,arrays,address)
    added=add_integral_equalities(c,exact);counts['integral_source_equalities']=added['equations']
    c.system.setdefault('source_prefix_rows',[]).append(dict(program=program['id'],output=r['output'],counts=dict(counts),
        integral_equalities=exact))
    return dict(output=r['output'],counts=dict(counts),new_variables=len(c.system['domains'])-start_words,
                new_rows=len(c.system['rows'])-start_rows)
