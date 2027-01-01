"""Compose shared original packets through complete ordered native prefixes.

The source row reader owns incidence; selected product columns own the shared
input relationship. Owned monotone rounding and gridRun laws admit exact
private-prefix projection. Unadmitted additions retain their native cells.
"""
from collections import Counter
from fractions import Fraction as Q
import hashlib
import numpy as np

from . import native_source_packets as P
try:
    from . import native_preimages as N
except ImportError:
    N = None  # type: ignore[assignment]
from . import ordered_native_return as O
try:
    from . import ordered_contacts as C
except ImportError:
    C = None  # type: ignore[assignment]
try:
    from .topology_recovery_graph import need, digest
except ImportError:
    need = None  # type: ignore[assignment]
    digest = None  # type: ignore[assignment]

LAW='shared-original-selected-native-prefix/v1'


def native_sums(a,b,returned=None):
    """Check native endpoint sums with owned exact TwoSum and rounding cells.

    All binary32 operands and their sum fit the binary64 normal range (apart
    from exact zero). The high word is RN64(a+b); an exactly represented cell
    edge can only need the low word when it equals that high word.
    """
    from ..recovered.native_premises import _two_sum
    a,b=np.broadcast_arrays(a,b)
    need(a.dtype==b.dtype==np.dtype('f4') and np.isfinite(a).all() and np.isfinite(b).all(),
         'Finite actual binary32 addition operands required')
    hi,lo=_two_sum(a.astype('f8'),b.astype('f8'))
    if returned is None:
        with np.errstate(over='ignore',invalid='ignore'):returned=np.add(a,b,dtype='f4').view('u4')
    returned=np.asarray(returned)
    need(returned.dtype==np.dtype('u4') and returned.shape==a.shape,'Literal native addition returns required')
    left,right,closed=P.cells32(returned)
    lower=(hi>left)|((hi==left)&((lo>0)|((lo==0)&closed)))
    upper=(hi<right)|((hi==right)&((lo<0)|((lo==0)&closed)))
    need(bool(np.all(lower&upper)),'Addition endpoint violates its exact native cell')
    return returned


def hashes(arrays):
    return {k:dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest())
            for k,a in arrays.items()}


def bind(assembly,packet,report,arrays):
    """Complete row-range source admission, without complete source execution.

    Forward extrema only prove grid applicability. Every returned relation
    retains the actual selected products and prefix parity. No tightened
    private-state guard is silently dropped; private ranges here are solely
    the source-derived forward enclosure, not a query-conditioned restriction.
    """
    P.verify_rows(assembly,packet,report,arrays)
    start,stop=report['start'],report['stop'];width=arrays['columns'].shape[1]
    terms=[];origins=[];steps=[];relations=[];stores=0
    for address in range(start,stop):
        relation=assembly.ordered.relation(packet['node'],address);relations.append(relation['id'])
        stores+=len(relation['stores']);products={};values=[];names=[];addsteps=[];previous={'constant':'0'}
        chosen=np.flatnonzero(arrays['row']==address);by_step={int(arrays['step'][i]):i for i in chosen}
        uses=Counter(o['variable'] for s in relation['stores'] for o in (s['left'],s['right']) if 'variable' in o)
        for step,s in enumerate(relation['stores']):
            if s['kind']=='mul':
                need(uses[s['output']]==1,'A projected product has another source consumer')
                if step in by_step:
                    i=by_step[step];products[s['output']]=(arrays['columns'][i],int(arrays['original'][i]))
                else:
                    need(all('constant' in o for o in (s['left'],s['right'])),'Unbound original product')
                    a,b=[np.float32(float(Q(o['constant']))) for o in (s['left'],s['right'])]
                    if a==0 or b==0:
                        need(np.isfinite(a) and np.isfinite(b),'Finite padding product required')
                        cols=np.full(width,np.multiply(a,b,dtype='f4'),'f4').view('u4')
                    else:cols=P.product_columns(np.array([a],'f4'),np.full((1,width),b,'f4'))[0]
                    products[s['output']]=(cols,-1)
            else:
                initial=not addsteps and 'constant' in s['left'] and Q(s['left']['constant'])==0
                need(s['kind']=='add' and (initial or s['left']==previous),'Complete actual ordered additions required')
                right=s['right']
                if 'constant' in right:
                    v=np.float32(float(Q(right['constant'])));need(Q(float(v))==Q(right['constant']),'Non-native constant')
                    cols,j=np.full(width,v,'f4').view('u4'),-1
                else:
                    need(right['variable'] in products,'Unaccounted addition input')
                    cols,j=products.pop(right['variable'])
                values.append(cols);names.append(j);addsteps.append(step);previous={'variable':s['output']}
                need(s['output']==relation['output'] or uses[s['output']]==1,'A private prefix has another source reader')
        need(not products and previous=={'variable':relation['output']},'Incomplete native row expansion')
        terms.append(values);origins.append(names);steps.append(addsteps)
    need(len({len(row) for row in terms})==1,'Common complete ordered row extent required')
    cols=np.asarray(terms,dtype='u4');rows,count,_=cols.shape
    lo=np.zeros(rows,'f4');hi=lo.copy();ranges=np.zeros((rows,count+1,2),'u4')
    kinds=np.empty((rows,count),'u1');exps=np.zeros((rows,count),'i2')
    increments=np.zeros(cols.shape,'i8');halves=np.zeros(cols.shape,'u1')
    for step in range(count):
        p=cols[:,step].view('f4');pl=p.min(axis=1);ph=p.max(axis=1)
        returned=native_sums(np.stack((lo,hi),axis=1),np.stack((pl,ph),axis=1)).view('f4')
        yl,yh=returned[:,0],returned[:,1];model=C.variable_grid((lo,hi),(pl,ph),(yl,yh))
        admitted=model['admitted'];exps[:,step]=np.where(admitted,model['exponent'],0)
        u=np.ldexp(p.astype('f8'),-exps[:,step,None]);floor=np.floor(u)
        half=u==floor+.5;k=np.where(half,floor,np.rint(u))
        # Failed admissions do not convert an unbounded scaled value to int64.
        increments[:,step]=np.where(admitted[:,None],k,0).astype('i8')
        halves[:,step]=half&admitted[:,None]
        code=np.where(admitted,2,3);code=np.where((lo==0)&(hi==0),1,code)
        code=np.where((pl==0)&(ph==0),0,code);kinds[:,step]=code
        ranges[:,step+1]=returned.view('u4');lo,hi=yl,yh
    result=dict(columns=cols,original=np.asarray(origins,'i4'),steps=np.asarray(steps,'u4'),
                ranges=ranges,kind=kinds,exponent=exps,increment=increments,half=halves)
    out=dict(law=LAW,source=packet['source'],assembly=assembly.id,packet=packet['id'],node=packet['node'],
             start=start,stop=stop,relations=relations,product_report=report['id'],native_stores=stores,
             arrays=hashes(result),kinds={'0':'zero addition','1':'zero prefix copy','2':'selected grid increment','3':'native addition'},
             counts={str(k):int(np.count_nonzero(kinds==k)) for k in range(4)},
             proof=['OrderedRoundingImage.rounded_sum_mono','NativeSwitchPartition.shared_finite_packet_iff',
                    'NativeSwitchPartition.aligned_strict_gridStep','NativeSwitchPartition.aligned_half_gridStep',
                    'NativeSwitchPartition.gridRun_two_read','NativeSwitchPartition.gridRun_append',
                    'NativeSwitchPartition.binary_product_iff','BoundarySupport.equivalence_of_record_expansions'],
             scope='Exact numerical original-to-row relation on the complete admitted carriers and output guard. Forward ranges only admit grid rules; all shared selections, native fallback cells and enclosing source/refusal obligations remain.',
             source_executions=0,source_feasibility_resolved=False)
    out['id']='native-selected-prefix-'+digest(out);return out,result


def verify(assembly,packet,report,products,program,arrays):
    expected,values=bind(assembly,packet,report,products)
    need(program==expected and set(values)==set(arrays) and all(np.array_equal(values[k],arrays[k]) for k in values),
         'Changed complete source prefix, shared column, range or selected increment')
    return dict(holds=True,id=program['id'],rows=program['stop']-program['start'],counts=program['counts'])


def _accumulate(target,form,scale=1):
    for n,v in form[0].items():
        target[0][n]=target[0].get(n,Q(0))+scale*v
        if not target[0][n]:del target[0][n]
    target[1]+=scale*form[1]


def _bounds(c,form):
    lo=hi=form[1]
    for n,v in form[0].items():
        a,b=c.system['domains'][n];lo+=v*(a if v>=0 else b);hi+=v*(b if v>=0 else a)
    return lo,hi


def _mod2(c,form,name):
    need(all(Q(v).denominator==1 for v in [form[1],*form[0].values()]),'Unproved integral native grid')
    # Even terms cannot affect parity; retaining them would enlarge auxiliaries.
    reduced=({n:Q(v.numerator%2) for n,v in form[0].items() if v.numerator%2},Q(form[1].numerator%2))
    if not reduced[0]:return ({},reduced[1])
    q=name+'/half';e=name+'/parity';ds=c.system['domains']
    need(q not in ds and e not in ds,'Prefix parity identity collision')
    lo,hi=_bounds(c,reduced);ds[q]=[int(lo)//2,int(hi)//2];ds[e]=[0,1]
    c.equal([*reduced[0].items(),(q,-2),(e,-1)],reduced[1])
    c.system.setdefault('selected_prefix_instructions',[]).append(dict(kind='parity',form=reduced,quotient=q,output=e))
    return ({e:Q(1)},Q(0))


def _boolean_product(c,a,b,name):
    if not a[0]:return c.scale(b,a[1])
    if not b[0]:return c.scale(a,b[1])
    need(name not in c.system['domains'],'Selected tie identity collision');c.system['domains'][name]=[0,1]
    r=({name:Q(1)},Q(0))
    c.row(*c.combine(a,r,-1));c.row(*c.combine(b,r,-1))
    last=c.combine(c.combine(r,a,-1),b,-1);c.row(last[0],last[1]+1)
    c.system.setdefault('selected_prefix_instructions',[]).append(dict(kind='product',left=a,right=b,output=name))
    return r


def compile_row(c,packet,program,arrays,address,*,external=()):
    """Consume a VERIFIED source program in the owned exact integer compiler.

    Start before private row compilation. All original banks are shared with
    other rows. Only source-private products/prefixes are projected. Outside
    reads or query-tightened private ranges are refused, not discarded.
    """
    need(program['id']=='native-selected-prefix-'+digest({k:v for k,v in program.items() if k!='id'}) and
         hashes(arrays)==program['arrays'],'Changed selected-prefix contract')
    need(c.system['source']==packet['source']==program['source'] and program['packet']==packet['id'],
         'Different source/packet binding')
    fmt=N.format_spec(c.format)
    need(fmt['exponent_bits']==8 and fmt['fraction_bits']==23,'Selected prefixes retain binary32 arithmetic')
    need(type(address)is int and program['start']<=address<program['stop'],'Unbound complete row')
    j=address-program['start'];node=program['node'];output=f'{node}[{address}]';prefix=output+'/store'
    per_row=program['native_stores']//(program['stop']-program['start'])
    private=[prefix+str(i) for i in range(per_row-1)]
    need(not any(n in c.system['domains'] or n in c.charts or (n,'value') in c.forms for n in private)
         and not any(n.startswith(prefix) for n in external),
         'Private prefix has a range, compiled identity or outside observer; retain its complete pullback')
    need(output in c.system['domains'] and (output,'value') not in c.forms,'Compile this source row before its returned read')
    initial=(len(c.system['domains']),len(c.system['rows']));current=({},Q(0));i=0;blocks=0
    columns=arrays['columns'][j];origins=arrays['original'][j];steps=arrays['steps'][j]
    kinds=arrays['kind'][j];exponents=arrays['exponent'][j];ranges=arrays['ranges'][j]

    def selected(values,index):
        if index<0 or all(v==values[0] for v in values):return ({},Q(values[0]))
        name=packet['names'][int(index)];ranks=packet['ranks'][int(index)]
        choices=P.bank(c,name,ranks)
        base=Q(values[0])
        return ({n:Q(v)-base for n,v in zip(choices,values[:len(ranks)],strict=True) if Q(v)!=base},base)

    def word(k):
        name=output if k==len(kinds)-1 else prefix+str(int(steps[k]))
        bounds=[int(r) for r in N.rank(ranges[k+1].view('f4'))]
        exists=name in c.system['domains']
        if exists:
            old=c.system['domains'][name];bounds=[max(bounds[0],old[0]),min(bounds[1],old[1])]
        need(bounds[0]<=bounds[1],'Output guard excludes the complete forward enclosure')
        c.system['domains'][name]=bounds
        if not exists:c.system['native_words'].append(name)
        return name

    while i<len(kinds):
        kind=int(kinds[i]);values=columns[i].view('f4');product=selected([Q(float(v)) for v in values],int(origins[i]))
        if kind==0:i+=1;continue
        if kind==1:current=product;i+=1;continue
        if kind==3:
            y=word(i);left=y+'/selected-left';right=y+'/selected-product'
            c.forms[(left,'value')]=current;c.forms[(right,'value')]=product
            c.store(dict(kind='add',left=dict(variable=left),right=dict(variable=right),output=y))
            current=c.word(y);i+=1;continue
        exponent=int(exponents[i]);h=Q(2)**exponent
        parity=_mod2(c,c.scale(current,1/h),prefix+str(int(steps[i]))+'/entering')
        total=[{},Q(0)];pending=[{},Q(0)];correction=[{},Q(0)]
        while i<len(kinds) and int(kinds[i])==2 and int(exponents[i])==exponent:
            k=selected([Q(int(v)) for v in arrays['increment'][j,i]],int(origins[i]))
            t=selected([Q(int(v)) for v in arrays['half'][j,i]],int(origins[i]))
            _accumulate(total,k);_accumulate(pending,k)
            if t[0] or t[1]:
                stem=prefix+str(int(steps[i]))+'/selected-tie'
                e=_mod2(c,c.combine(parity,pending),stem)
                r=_boolean_product(c,t,e,stem+'/correction');_accumulate(correction,r)
                parity=c.combine(e,r,-1);pending=[{},Q(0)]
            i+=1
        _accumulate(total,correction);result=c.combine(current,c.scale(total,h));y=word(i-1)
        eq=c.combine(c.word(y),result,-1);c.equal(list(eq[0].items()),eq[1]);current=c.word(y);blocks+=1
    # Copies/zero additions at the tail still return the declared source word.
    y=word(len(kinds)-1);eq=c.combine(c.word(y),current,-1);c.equal(list(eq[0].items()),eq[1])
    record=dict(program=program['id'],packet=packet['id'],output=output,grid_blocks=blocks,
                native_fallbacks=int(np.count_nonzero(kinds==3)),new_integer_variables=len(c.system['domains'])-initial[0],
                new_integer_rows=len(c.system['rows'])-initial[1])
    c.system.setdefault('selected_prefix_rows',[]).append(record);return record


def lift(system,assignment):
    """Unique auxiliary extension of a supplied native boundary assignment."""
    out=O.joint_chart_assignment(system,assignment)
    for name,bank in system.get('finite_source_banks',{}).items():
        need(assignment[name] in bank['ranks'],'Original leaves its shared carrier')
        out.update({n:int(assignment[name]==r) for n,r in zip(bank['choices'],bank['ranks'],strict=True)})
    def value(form):return Q(form[1])+sum((Q(v)*out[n] for n,v in form[0].items()),Q(0))
    for ins in system.get('selected_prefix_instructions',[]):
        if ins['kind']=='parity':
            z=value(ins['form']);need(z.denominator==1,'Nonintegral derived prefix')
            out[ins['quotient']]=z.numerator//2;out[ins['output']]=z.numerator%2
        else:out[ins['output']]=int(value(ins['left'])*value(ins['right']))
    return out


def encode(arrays):
    return {k:dict(dtype=str(a.dtype),shape=list(a.shape),values=a.tolist()) for k,a in arrays.items()}


def decode(payload):
    need(type(payload)is dict,'Complete literal prefix arrays required');result={}
    for k,row in payload.items():
        need(set(row)=={'dtype','shape','values'} and row['dtype'] in ('uint32','int32','int64','int16','uint8'),
             'Literal native prefix integer arrays required')
        dt=np.dtype(row['dtype']);limits=np.iinfo(dt);a=np.asarray(row['values'])
        need(a.dtype.kind in 'iu' and list(a.shape)==row['shape'] and np.all(a>=limits.min) and np.all(a<=limits.max),
             'Native prefix array would narrow or change its declared shape')
        result[k]=a.astype(dt)
    return result


def bind_shared_steps(reader,image,parent):
    """Admit the owned gridStep law on complete, retained native records.

    The caller verifies image with native_source_packets. Unlike compile_row,
    this retains every query-conditioned private prefix guard in parent. A
    failed grid keeps the original native store; no forward-image assertion.
    """
    need(image['id']=='shared-native-product-image-'+digest({k:v for k,v in image.items() if k!='id'}) and
         image['source']==reader.source.identity==parent.get('source') and
         parent.get('relations')==image['relations'],'Different verified product image or complete native parent')
    products={u['output']:(g['word'],g['columns'][u['output']]) for g in image['groups'] for u in g['uses']}
    steps=[];ds=parent['domains']
    def bounds(o):
        if 'constant' in o:
            q=Q(o['constant']);v=np.float32(float(q));need(Q(float(v))==q,'Exactly stored native constant required')
            return np.asarray([v,v],'f4')
        need(o['variable'] in parent['native_words'],'Missing actual native prefix')
        return N.word(ds[o['variable']])
    for request,identity in zip(image['requests'],image['relations'],strict=True):
        relation=reader.relation(*request);need(relation['id']==identity,'Changed complete source order')
        for index,s in enumerate(relation['stores']):
            if s['kind']!='add':continue
            right=s['right']
            if 'constant' in right:
                values=[Q(right['constant'])];root=None
                need(Q(float(np.float32(float(values[0]))))==values[0],'Exactly stored native constant required')
            else:
                need(right['variable'] in products,'Addition is not fed by the verified common-input product image')
                root,ranks=products[right['variable']];values=[Q(float(v)) for v in N.word(ranks)]
            left=bounds(s['left']);output=bounds(dict(variable=s['output']))
            pl,ph=np.float32(float(min(values))),np.float32(float(max(values)))
            model=C.variable_grid((left[0],left[1]),(pl,ph),(output[0],output[1]))
            exponent=int(model['exponent']);h=Q(2)**exponent
            mode='copy-product' if bool(np.all(left==0)) else 'copy-prefix' if pl==ph==0 else 'grid-step' if bool(model['admitted']) else 'native-cell'
            record=dict(relation=identity,store=index,source_step=s,input=root,mode=mode,
                prefix_ranks=[int(r) for r in N.rank(left)],output_ranks=[int(r) for r in N.rank(output)],
                exponent=exponent,product_values=[str(v) for v in values])
            if mode=='grid-step':
                units=[v/h for v in values];floor=[v.numerator//v.denominator for v in units]
                tie=[int(v-k==Q(1,2)) for v,k in zip(units,floor,strict=True)]
                k=[a if t or v-a<Q(1,2) else a+1 for v,a,t in zip(units,floor,tie,strict=True)]
                need(all((v==a+Q(1,2)) if t else abs(v-a)<Q(1,2) for v,a,t in zip(units,k,tie,strict=True)),
                     'Selected product does not satisfy its exact increment cell')
                record.update(increment=k,half=tie)
            steps.append(record)
    out=dict(law='source-shared-selected-prefix-steps/v1',source=image['source'],image=image['id'],parent=digest(parent),
        steps=steps,counts={kind:sum(s['mode']==kind for s in steps) for kind in ('copy-product','copy-prefix','grid-step','native-cell')},
        tie_steps=sum(s['mode']=='grid-step' and any(s['half']) for s in steps),
        proof=['NativeSwitchPartition.aligned_strict_gridStep','NativeSwitchPartition.aligned_half_gridStep',
               'NativeSwitchPartition.gridRun_append','NativeSwitchPartition.gridRun_two_read'],
        scope='Complete source-ordered conditional prefix laws. Every native parent row and private guard remains; unadmitted steps use their unchanged native equations. No original reachability or future closure.',
        source_executions=0)
    out['id']='native-shared-prefix-steps-'+digest(out);return out


def verify_shared_steps(reader,image,parent,contract):
    need(bind_shared_steps(reader,image,parent)==contract,'Changed prefix grid, source order, selected increment or inherited guard')
    return dict(holds=True,id=contract['id'],counts=contract['counts'],tie_steps=contract['tie_steps'])


def conjoin_shared_steps(system,parent,image,contract,replacements,banks):
    """Conjoin complete grid actions through verified prior unit expansions.

    Caller verifies the source contract, finite tuple/selector binding and all
    prior replacements. This algebraic layer does not infer those premises
    from metadata. Parent source words pull through the exact saved identities;
    no old inequality, private range, original inlet or prefix is removed.
    """
    from . import native_rank_feasibility as R
    need(contract['id']=='native-shared-prefix-steps-'+digest({k:v for k,v in contract.items() if k!='id'}) and
         contract['parent']==digest(parent) and contract['image']==image['id'],'Changed complete prefix component')
    ds,rows=R.validate(system);system_id=digest(system);c=O.JointNativeCharts(ds,source=image['source'],identity=contract['id'])
    c.system['rows']=rows.copy();first=len(rows);groups={g['word']:g for g in image['groups']};cache={}
    expansion=[{e['variable']:e for e in r['expansion']} for r in replacements]
    need(not any(n in ds for stage in expansion for n in stage),
         'A prior replacement eliminates a retained coordinate; bind the chain that ends at this system')
    from math import gcd
    keys={(tuple(sorted(r['coefficients'].items())),r['bias']) for r in rows};ports=set()
    def holds(cs,b):
        # Present exactly, or dropped by the owner's own box-true rule on these domains.
        cs={n:v for n,v in cs.items() if v};g=gcd(*cs.values()) or 1;cs={n:v//g for n,v in cs.items()};b//=g
        return (tuple(sorted(cs.items())),b) in keys or b+sum(min(v*ds[n][0],v*ds[n][1]) for n,v in cs.items())>=0
    def word(o):
        if 'constant' in o:return ({},Q(o['constant']))
        n=o['variable']
        if n in cache:return cache[n]
        low,high=parent['domains'][n]
        if low==high:form=({},Q(float(N.word(low))))
        else:
            chart=N.rank_chart('binary32',low,high);form=({n:Q(chart['slope'])},Q(chart['value_offset']))
        for stage in expansion:
            cs,b=dict(form[0]),form[1]
            for k,v in list(cs.items()):
                if k not in stage:continue
                del cs[k];e=stage[k];b+=v*e['bias']
                for m,a in e['coefficients'].items():cs[m]=cs.get(m,Q(0))+v*a
            form=({k:v for k,v in cs.items() if v},b)
        need(set(form[0])<=set(ds),'Incomplete reverse expansion into actual retained source words')
        cache[n]=form;return form
    def selected(values,root):
        if root is None:return ({},Q(values[0]))
        need(root in banks and len(values)==len(groups[root]['ranks']),'Unbound complete selected source column')
        bank=banks[root];indices=bank['indices'];names=bank['choices']
        need(indices and len(indices)==len(names) and all(n in ds for n in names),'Changed shared selector bank')
        if root not in ports:
            ranks=groups[root]['ranks']
            need(indices==sorted(set(indices)) and 0<=indices[0] and indices[-1]<len(ranks) and root in ds and
                 all(0<=ds[n][0]<=ds[n][1]<=1 for n in names),'Changed shared selector bank')
            anchor=ranks[indices[0]];port={root:1,**{n:anchor-ranks[i] for n,i in zip(names,indices,strict=True) if ranks[i]!=anchor}}
            need(holds(port,-anchor) and holds({n:-v for n,v in port.items()},anchor) and
                 holds({n:1 for n in names},-1) and holds({n:-1 for n in names},1),
                 'Selector bank is not bound to its inlet port and one-hot row in this system')
            ports.add(root)
        base=Q(values[indices[0]])
        return ({n:Q(values[i])-base for n,i in zip(names,indices,strict=True) if Q(values[i])!=base},base)
    accounts=[]
    for step in contract['steps']:
        if step['mode']=='native-cell':continue
        source=step['source_step'];root=step['input'];left=word(source['left']);out=word(dict(variable=source['output']))
        start=len(c.system['rows'])
        if step['mode']=='copy-prefix':right=left
        elif step['mode']=='copy-product':right=selected(step['product_values'],root)
        else:
            h=Q(2)**step['exponent'];increment=selected(step['increment'],root);half=selected(step['half'],root)
            total=increment
            if half[0] or half[1]:
                name='@source-grid/'+digest(dict(parent=system_id,component=contract['id'],relation=step['relation'],store=step['store']))
                parity=_mod2(c,c.combine(c.scale(left,1/h),increment),name+'/entering')
                correction=_boolean_product(c,half,parity,name+'/tie')
                total=c.combine(increment,correction)
            right=c.combine(left,c.scale(total,h))
        cs,b=c.combine(out,right,-1);c.equal(list(cs.items()),b)
        accounts.append(dict(relation=step['relation'],store=step['store'],mode=step['mode'],rows=[start,len(c.system['rows'])]))
    def plain(x):
        if isinstance(x,Q):return str(x)
        if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [plain(v) for v in x]
        return x
    return dict(law='source-shared-selected-prefix-conjunction/v1',source=image['source'],input=system_id,component=contract['id'],
        replacement_bindings=[digest(r) for r in replacements],banks=digest(banks),
        system=dict(domains=c.system['domains'],rows=c.system['rows']),accounts=accounts,
        added_rows=len(c.system['rows'])-first,added_coordinates=len(c.system['domains'])-len(ds),
        instructions=plain(c.system.get('selected_prefix_instructions',[])),
        scope='Owned source grid actions conjoined with every prior equation. Complete source/selector/unit-expansion admission required. No source or original witness asserted.')


def verify_shared_conjunction(system,parent,image,contract,replacements,banks,result):
    need(conjoin_shared_steps(system,parent,image,contract,replacements,banks)==result,
         'Changed actual prefix parity, selected correction, source expansion or preserved parent rows')
    return dict(holds=True,added_rows=result['added_rows'],added_coordinates=result['added_coordinates'],
        source_feasibility_resolved=False)


CARRY_LAW='source-shared-selected-prefix-carries/v1'


def _rne(x,e):
    """Exact ties-to-even integer nearest x/2^e, for integer x and e>=0."""
    if not e:return x
    q=x>>e;r=x-(q<<e);half=1<<(e-1)
    return q if r<half else q+1 if r>half else q+(q&1)


def _hull(points):
    """Exact counter-clockwise convex hull vertices of integer points."""
    pts=sorted(set(points))
    if len(pts)<=2:return pts
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lower=[];upper=[]
    for p in pts:
        while len(lower)>=2 and cross(lower[-2],lower[-1],p)<=0:lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper)>=2 and cross(upper[-2],upper[-1],p)<=0:upper.pop()
        upper.append(p)
    return lower[:-1]+upper[:-1]


def _step_flags(step):
    sl,sh=N.word(step['prefix_ranks']);yl,yh=N.word(step['output_ranks'])
    values=[Q(v) for v in step['product_values']]
    pl,ph=np.float32(float(min(values))),np.float32(float(max(values)))
    _,_,adm=C.increment_cell((sl,sh),(pl,ph),(yl,yh))
    return (sl,sh),(yl,yh),values,{k:bool(v) for k,v in adm.items()}


def _exact_magnitude_step(step):
    """gridStep where only increment_cell's float64 magnitude guard refused.

    aligned_strict_gridStep and aligned_half_gridStep carry no magnitude
    premise. Output grid and prefix alignment are integer word tests; each
    increment cell here is exact rational arithmetic, not a scaled float.
    """
    (sl,sh),_,values,adm=_step_flags(step)
    if not (adm['grid'] and adm['aligned']) or adm['arithmetic']:return None
    h=Q(2)**step['exponent']
    need(all((Q(float(x))/h).denominator==1 for x in (sl,sh)),'Unaligned native prefix endpoint')
    units=[v/h for v in values];floor=[v.numerator//v.denominator for v in units]
    tie=[int(v-k==Q(1,2)) for v,k in zip(units,floor,strict=True)]
    k=[a if t or v-a<Q(1,2) else a+1 for v,a,t in zip(units,floor,tie,strict=True)]
    need(all((v==a+Q(1,2)) if t else abs(v-a)<Q(1,2) for v,a,t in zip(units,k,tie,strict=True)),
         'Selected product does not satisfy its exact increment cell')
    return dict(step,mode='grid-step',increment=k,half=tie,admission='exact-rational-magnitude')


def _carry_table(step):
    """Residue-shifted gridStep table of one carry and its exact convex hull.

    Outputs lie strictly inside one normal binade of spacing h=2^e. Prefix
    words g*m lie in ONE same-sign binade (or are one word) of spacing
    g=h/2^G, G>0. With q=floor(m/2^G), rho=m-2^G*q and the addend p'=g*rho+p,
    the native store gives y=h*gridStep((k,t),q) by aligned_strict_gridStep /
    aligned_half_gridStep at the aligned prefix h*q: the residue is an exact
    rational and the tie parity is that of q+k. The table is monotone in m,
    of period 2^(G+1) and step 2, so its first and last periods carry its
    whole convex hull. Values whose table is empty on the ranges are refused
    by their rows. None when the step is not such a carry.
    """
    (sl,sh),(yl,yh),values,adm=_step_flags(step)
    if not adm['grid'] or adm['aligned']:return None
    a,b,y=(int(np.asarray(x,'f4').view('u4')) for x in (sl,sh,yl))
    ea,eb,ey=((w&0x7fffffff)>>23 for w in (a,b,y))
    if not (a&0x7fffffff and b&0x7fffffff) or (sl!=sh and (a>>31!=b>>31 or ea!=eb)):return None
    need(step['exponent']==ey-150,'Changed native output grid')
    ge=max(ea,1)-150;G=step['exponent']-ge;need(G>0,'A carry prefix lies on a finer native grid')
    g=Q(2)**ge;h=Q(2)**step['exponent']
    (ml,mh),(fl,fh)=[(Q(float(lo))/z,Q(float(hi))/z) for lo,hi,z in ((sl,sh,g),(yl,yh,h))]
    need(all(x.denominator==1 for x in (ml,mh,fl,fh)),'A native word leaves its binade grid')
    ml,mh,fl,fh=int(ml),int(mh),int(fl),int(fh);period=1<<(G+1);tables=[];hulls=[]
    for v in values:
        w=v/g;d=w.denominator.bit_length()-1;need(w.denominator==1<<d,'Non-dyadic native addend')
        def F(m,A=w.numerator,d=d):return _rne((m<<d)+A,G+d)
        lo,hi=ml,mh+1
        while lo<hi:
            mid=(lo+hi)//2
            if F(mid)>=fl:hi=mid
            else:lo=mid+1
        first=lo;lo,hi=ml-1,mh
        while lo<hi:
            mid=(lo+hi+1)//2
            if F(mid)<=fh:lo=mid
            else:hi=mid-1
        last=lo
        if first>last:tables.append(None);hulls.append([]);continue
        ms=range(first,last+1) if last-first<2*period else [*range(first,first+period),*range(last-period+1,last+1)]
        H=_hull([(m,F(m)) for m in ms])
        for m,f in H:
            q=m>>G;u=(Q(m-(q<<G))+w)/2**G;k=u.numerator//u.denominator;t=u-k==Q(1,2)
            if not t and u-k>Q(1,2):k+=1
            need(f==q+k+(t and (q+k)%2),'Residue-shifted addend leaves its gridStep cell')
        tables.append([first,last]);hulls.append(H)
    from math import gcd
    normals={(1,0),(-1,0),(0,1),(0,-1)}
    for H in hulls:
        if len(H)>1:
            for p0,p1 in zip(H,H[1:]+H[:1]):
                dx,dy=p1[0]-p0[0],p1[1]-p0[1];r=gcd(dx,dy);normals.add((-dy//r,dx//r))
    corners=[(m,f) for m in (ml,mh) for f in (fl,fh)];normals=sorted(normals)
    bounds=[[min(al*m+be*f for m,f in H) if H else max(al*m+be*f for m,f in corners)+1 for H in hulls] for al,be in normals]
    return dict(prefix_exponent=ge,residue_bits=G,tables=tables,normals=[list(n) for n in normals],bounds=bounds,
        hull_vertices=sum(map(len,hulls)))


def bind_carry_steps(reader,image,parent,base):
    """Admit the carries and the magnitude-guarded grid steps of a component.

    base is first verified against the complete source. Only its native-cell
    fallbacks change: an aligned step refused solely by increment_cell's
    float64 magnitude guard becomes an exact rational grid step; a carry
    becomes its exact gridStep table on the parent ranges and that table's
    convex hull. Every native parent row, cell and guard remains; hull rows
    only tighten the relaxation. Anything else keeps its native cell.
    """
    verify_shared_steps(reader,image,parent,base);steps=[]
    for s in base['steps']:
        if s['mode']=='native-cell':
            r=_exact_magnitude_step(s)
            if r is None:
                t=_carry_table(s)
                if t is not None:r=dict(s,mode='carry-hull',**t)
            s=r or s
        steps.append(s)
    carries=[s for s in steps if s['mode']=='carry-hull']
    out=dict(law=CARRY_LAW,source=image['source'],image=image['id'],parent=digest(parent),base=base['id'],steps=steps,
        counts={m:sum(s['mode']==m for s in steps) for m in ('copy-product','copy-prefix','grid-step','carry-hull','native-cell')},
        exact_magnitude_steps=sum(s.get('admission')=='exact-rational-magnitude' for s in steps),
        tie_steps=sum(s['mode']=='grid-step' and any(s['half']) for s in steps),
        carry_rows=sum(len(s['normals']) for s in carries),
        empty_value_tables=sum(t is None for s in carries for t in s['tables']),
        proof=['NativeSwitchPartition.aligned_strict_gridStep','NativeSwitchPartition.aligned_half_gridStep',
               'NativeSwitchPartition.gridRun_append','NativeSwitchPartition.gridRun_two_read'],
        derivation="Carry: s=h*q+g*rho and y=h*gridStep((k,t),q) for the addend p'=g*rho+p at the aligned prefix h*q; its rows are the exact convex hull of that finite table on the parent ranges. Magnitude: the same two lemmas with exact rational cells.",
        scope='Every native parent row, cell and private guard remains. Grid steps are equalities; carry rows are implied by the native cells on the parent ranges and only tighten the relaxation. No original reachability or future closure.',
        source_executions=0)
    out['id']='native-shared-prefix-carries-'+digest(out);return out


def verify_carry_steps(reader,image,parent,base,contract):
    need(bind_carry_steps(reader,image,parent,base)==contract,
         'Changed carry table, hull row, exact magnitude cell or base component')
    return dict(holds=True,id=contract['id'],base=base['id'],counts=contract['counts'],carry_rows=contract['carry_rows'],
        exact_magnitude_steps=contract['exact_magnitude_steps'])


def _shared_forms(ds,rows,parent,image,replacements,banks):
    """conjoin_shared_steps' reverse word expansion and bound selector forms, for further rows."""
    from math import gcd
    groups={g['word']:g for g in image['groups']};cache={};ports=set()
    expansion=[{e['variable']:e for e in r['expansion']} for r in replacements]
    keys={(tuple(sorted(r['coefficients'].items())),r['bias']) for r in rows}
    def holds(cs,b):
        cs={n:v for n,v in cs.items() if v};g=gcd(*cs.values()) or 1;cs={n:v//g for n,v in cs.items()};b//=g
        return (tuple(sorted(cs.items())),b) in keys or b+sum(min(v*ds[n][0],v*ds[n][1]) for n,v in cs.items())>=0
    def word(o):
        if 'constant' in o:return ({},Q(o['constant']))
        n=o['variable']
        if n in cache:return cache[n]
        low,high=parent['domains'][n]
        if low==high:form=({},Q(float(N.word(low))))
        else:
            chart=N.rank_chart('binary32',low,high);form=({n:Q(chart['slope'])},Q(chart['value_offset']))
        for stage in expansion:
            cs,b=dict(form[0]),form[1]
            for k,v in list(cs.items()):
                if k not in stage:continue
                del cs[k];e=stage[k];b+=v*e['bias']
                for m,a in e['coefficients'].items():cs[m]=cs.get(m,Q(0))+v*a
            form=({k:v for k,v in cs.items() if v},b)
        need(set(form[0])<=set(ds),'Incomplete reverse expansion into actual retained source words')
        cache[n]=form;return form
    def selected(values,root):
        if root is None:return ({},Q(values[0]))
        need(root in banks and len(values)==len(groups[root]['ranks']),'Unbound complete selected source column')
        bank=banks[root];indices=bank['indices'];names=bank['choices']
        need(indices and len(indices)==len(names) and all(n in ds for n in names),'Changed shared selector bank')
        if root not in ports:
            ranks=groups[root]['ranks']
            need(indices==sorted(set(indices)) and 0<=indices[0] and indices[-1]<len(ranks) and root in ds and
                 all(0<=ds[n][0]<=ds[n][1]<=1 for n in names),'Changed shared selector bank')
            anchor=ranks[indices[0]];port={root:1,**{n:anchor-ranks[i] for n,i in zip(names,indices,strict=True) if ranks[i]!=anchor}}
            need(holds(port,-anchor) and holds({n:-v for n,v in port.items()},anchor) and
                 holds({n:1 for n in names},-1) and holds({n:-1 for n in names},1),
                 'Selector bank is not bound to its inlet port and one-hot row in this system')
            ports.add(root)
        base=Q(values[indices[0]])
        return ({n:Q(values[i])-base for n,i in zip(names,indices,strict=True) if Q(values[i])!=base},base)
    return word,selected


def conjoin_carry_steps(system,parent,image,base,contract,replacements,banks):
    """Conjoin the enlarged component through the owned grid conjunction.

    Caller verifies base and contract (verify_carry_steps), the selector
    binding and every prior replacement. All grid steps, the exact magnitude
    ones included, enter through conjoin_shared_steps unchanged; each carry
    adds its hull rows on the SAME expanded prefix/output words and bound
    selector forms. No prior row, guard or inlet port is removed.
    """
    from . import native_rank_feasibility as R
    need(contract['id']=='native-shared-prefix-carries-'+digest({k:v for k,v in contract.items() if k!='id'}) and
         base['id']=='native-shared-prefix-steps-'+digest({k:v for k,v in base.items() if k!='id'}) and
         contract['base']==base['id'] and contract['parent']==base['parent']==digest(parent) and
         contract['image']==base['image']==image['id'] and len(contract['steps'])==len(base['steps']),
         'Changed carry component')
    steps=[]
    for s,b in zip(contract['steps'],base['steps'],strict=True):
        need(s==b or (b['mode']=='native-cell' and s['mode'] in ('grid-step','carry-hull') and
             all(s[k]==b[k] for k in b if k!='mode')),'A carry component changes an admitted base step')
        steps.append(s if s['mode']=='grid-step' else b)
    view=dict(base,steps=steps,law=base['law']+'/exact-rational-magnitude',carries=contract['id'],
        counts={m:sum(s['mode']==m for s in steps) for m in ('copy-product','copy-prefix','grid-step','native-cell')},
        tie_steps=sum(s['mode']=='grid-step' and any(s['half']) for s in steps))
    del view['id'];view['id']='native-shared-prefix-steps-'+digest(view)
    inner=conjoin_shared_steps(system,parent,image,view,replacements,banks)
    ds,rows=R.validate(system);word,selected=_shared_forms(ds,rows,parent,image,replacements,banks)
    c=O.JointNativeCharts(inner['system']['domains'],source=image['source'],identity=contract['id'])
    c.system['rows']=list(inner['system']['rows']);accounts=[]
    for s in contract['steps']:
        if s['mode']!='carry-hull':continue
        source=s['source_step'];start=len(c.system['rows'])
        m=c.scale(word(source['left']),1/Q(2)**s['prefix_exponent'])
        f=c.scale(word(dict(variable=source['output'])),1/Q(2)**s['exponent'])
        for (a,b),bound in zip(s['normals'],s['bounds'],strict=True):
            c.row(*c.combine(c.combine(c.scale(m,a),c.scale(f,b)),selected([Q(x) for x in bound],s['input']),-1))
        accounts.append(dict(relation=s['relation'],store=s['store'],mode='carry-hull',rows=[start,len(c.system['rows'])]))
    return dict(law='source-shared-selected-prefix-carry-conjunction/v1',source=image['source'],input=inner['input'],
        component=contract['id'],base=base['id'],grid_view=view['id'],replacement_bindings=inner['replacement_bindings'],
        banks=inner['banks'],system=dict(domains=c.system['domains'],rows=c.system['rows']),
        accounts=inner['accounts']+accounts,added_rows=len(c.system['rows'])-len(rows),
        added_coordinates=len(c.system['domains'])-len(ds),carry_rows=len(c.system['rows'])-len(inner['system']['rows']),
        instructions=inner['instructions'],
        scope='Owned grid actions and carry hull rows conjoined with every prior equation. Complete source/selector/unit-expansion admission required. No source or original witness asserted.')


def verify_carry_conjunction(system,parent,image,base,contract,replacements,banks,result):
    need(conjoin_carry_steps(system,parent,image,base,contract,replacements,banks)==result,
         'Changed carry hull row, exact magnitude step, selected correction, source expansion or preserved parent rows')
    return dict(holds=True,added_rows=result['added_rows'],added_coordinates=result['added_coordinates'],
        carry_rows=result['carry_rows'],source_feasibility_resolved=False)
