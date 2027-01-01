"""Exact finite original-input packets, joined across actual native uses.

Source incidence comes from NativeRowReader, not another convolution engine.
The owned finite-packet theorem supplies the shared one-hot relation. Products
are certified against the owned rounding cells using exact binary64 precursors
of binary32 operands. Prefix stores and the complete source clock remain.
"""
from array import array
from fractions import Fraction as Q
from math import prod
import numpy as np

try:
    from . import native_preimages as N
except ImportError:
    N = None  # type: ignore[assignment]
try:
    from . import native_word_feasibility as W
except ImportError:
    W = None  # type: ignore[assignment]
from . import ordered_native_return as O
try:
    from .topology_recovery_graph import digest, need
except ImportError:
    digest = None  # type: ignore[assignment]
    need = None  # type: ignore[assignment]

LAW='shared-original-native-product-packet/v2'


def cells32(bits):
    """Vector evaluation of native_preimages.cell, with identical zero quotient.

    Adjacent binary32 midpoints require at most 25 significand bits, with
    exponents -150..128, so all operations here are exact in binary64.
    This statement concerns finite numerical cells, not signed-zero bits.
    """
    bits=np.asarray(bits)
    need(bits.dtype==np.dtype('u4'),'Literal binary32 words required')
    m=bits & np.uint32(0x7fffffff);need(bool(np.all(m<=N.MAXMAG)),'Finite cell words required')
    center=m.view('f4').astype('f8')
    previous=np.maximum(m,1).astype('u4')-np.uint32(1)
    following=np.minimum(m+np.uint32(1),N.MAXMAG).astype('u4')
    lower=(previous.view('f4').astype('f8')+center)*0.5
    upper=(following.view('f4').astype('f8')+center)*0.5
    upper=np.where(m==N.MAXMAG,(center+float(2**128))*0.5,upper)
    lower=np.where(m==0,-float(2**-150),lower)
    upper=np.where(m==0,float(2**-150),upper)
    negative=(bits >> np.uint32(31))!=0
    return np.where(negative,-upper,lower),np.where(negative,-lower,upper),(m & 1)==0


def product_columns(coefficients,inputs,returned=None):
    """Certify EVERY column, without tolerance or an input-grid substitution.

    Finite binary32 products need <=48 significant bits and have exponents
    within -298..256. The owned _exact_scaled therefore has no binary64
    overflow/underflow exception on this narrower admitted source domain.
    A binary32 multiply nominates the return; exact cell membership accepts it.
    """
    from ..recovered.readout import _exact_scaled
    a=np.asarray(coefficients);b=np.asarray(inputs)
    need(a.dtype==b.dtype==np.dtype('f4') and a.ndim==1 and b.ndim==2 and len(a)==len(b),
         'Actual binary32 coefficients and complete two-dimensional input columns required')
    need(bool(np.isfinite(a).all() and np.isfinite(b).all()),'Finite original operands required')
    repeated=np.repeat(a,b.shape[1])
    exact=_exact_scaled(repeated.reshape(1,-1),b.ravel()).reshape(b.shape)
    if returned is None:
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            returned=np.multiply(a[:,None],b,dtype='f4').view('u4')
    returned=np.asarray(returned)
    need(returned.dtype==np.dtype('u4') and returned.shape==b.shape,'Complete literal returned columns required')
    lo,hi,closed=cells32(returned)
    need(bool(np.all(((exact>lo)|((exact==lo)&closed)) & ((exact<hi)|((exact==hi)&closed)))),
         'Product column violates its exact native rounding cell')
    return returned


def original_writers(assembly):
    """Nominate by complete source wiring; no internal role/outcome labels."""
    result=[]
    for w in assembly.writers:
        if w['kind'] not in ('conv2d','linear'):continue
        n=assembly.source.by[w['node']];parent=n['inputs'][0]
        names=[assembly.canonical(f'{parent}[{i}]') for i in range(prod(assembly.source.shape(parent)))]
        if all(name.split('[')[0] in assembly.source.inputs for name in names):result.append(w['node'])
    return result


def plan(assembly,node,*,max_words=5):
    need(node in original_writers(assembly),'Writer is not entirely fed by admitted originals and exact copies')
    n=assembly.source.by[node];parent=n['inputs'][0]
    names=list(dict.fromkeys(assembly.canonical(f'{parent}[{i}]') for i in range(prod(assembly.source.shape(parent)))))
    ds=[assembly.domains[name] for name in names]
    need(type(max_words)is int and 1<=max_words<=5 and all(0<=hi-lo<max_words for lo,hi in ds),
         'Larger original carriers retain their complete native equations')
    ranks=[list(range(lo,hi+1)) for lo,hi in ds]
    out=dict(law=LAW,source=assembly.source.identity,assembly=assembly.id,node=node,
             original_domain=digest(assembly.q.domain),names=names,ranks=ranks,
             rows=prod(n['shape']),writer=digest(n),parameter_bindings=assembly.ordered.parameter_hashes,
             arithmetic='Separate binary32 RNE products; numerical zero quotient; complete actual prefix order retained',
             proof='NativeSwitchPartition.shared_finite_packet_iff; native_preimages.cell; readout._exact_scaled',
             scope='Exact shared original-to-product relation on the complete admitted word carriers. No attained source assignment or decision certificate.',
             private_projection='Only unnamed product temporaries with no outside reads; expand every product from the same original bank',
             unchanged='All sums, padding, biases, later source writers, output consumers, first refusal and actual updates')
    out['id']='native-original-packet-'+digest(out);return out


def rows(assembly,packet,start,stop):
    """Bind a complete row range through the existing actual source expansion."""
    need(packet==plan(assembly,packet['node']),'Changed source packet premises')
    need(type(start)is type(stop)is int and 0<=start<stop<=packet['rows'],'Complete ordered row range required')
    index={name:i for i,name in enumerate(packet['names'])}
    buffers={k:array('I') for k in ('row','step','original','parameter','coefficient')}
    expansions=[];stores=0;padding=0
    for j in range(start,stop):
        relation=assembly.ordered.relation(packet['node'],j)
        expansions.append(relation['id']);stores+=len(relation['stores'])
        for step,s in enumerate(relation['stores']):
            if s['kind']!='mul':continue
            sides=(s['left'],s['right']);vs=[a for a in sides if 'variable' in a]
            if not vs:padding+=1;continue
            fixed=[a for a in sides if 'constant' in a]
            need(len(vs)==len(fixed)==1,'Shared unary native product required')
            name=assembly.canonical(vs[0]['variable']);need(name in index,'A native product reads a nonoriginal word')
            bind=fixed[0].get('binding',{});need(set(bind)=={'parameter','index','bits'},'Actual learned coefficient binding required')
            need(bind['parameter']==assembly.source.by[packet['node']]['parameters'][0],
                 'Different learned coefficient bank')
            need(s['output']==f"{packet['node']}[{j}]/store{step}",'Native product identity or source order differs')
            for k,v in zip(buffers,(j,step,index[name],bind['index'],bind['bits']),strict=True):buffers[k].append(v)
    arrays={k:np.asarray(v,dtype='u4') for k,v in buffers.items()}
    counts=np.asarray([len(r) for r in packet['ranks']],dtype='u4')
    first=np.asarray([r[0] for r in packet['ranks']],dtype='i8')
    carrier=first[:,None]+np.minimum(np.arange(int(counts.max()))[None,:],counts[:,None]-1)
    inputs=N.word(carrier[arrays['original']])
    arrays['columns']=product_columns(arrays['coefficient'].view('f4'),inputs)
    report=dict(packet=packet['id'],start=start,stop=stop,expansions=expansions,native_stores=stores,
                variable_products=len(inputs),padding_products_retained=padding,
                required_columns=int(counts[arrays['original']].sum()),computed_columns=int(inputs.size),
                primitive_cell_checks=int(inputs.size),full_source_executions=0)
    report['arrays']={k:dict(shape=list(a.shape),dtype=str(a.dtype),sha256=__import__('hashlib').sha256(a.tobytes()).hexdigest()) for k,a in arrays.items()}
    report['id']='native-original-packet-rows-'+digest(report)
    return report,arrays


def verify_rows(assembly,packet,report,arrays):
    """Replay source incidence and all exact cells, independently of a receipt."""
    expected,values=rows(assembly,packet,report['start'],report['stop'])
    need(expected==report and set(values)==set(arrays) and all(np.array_equal(values[k],arrays[k]) for k in values),
         'Changed packet columns, original assignment, learned coefficients or actual source incidence')
    return dict(holds=True,packet=packet['id'],rows=report['stop']-report['start'],exact_cells=report['primitive_cell_checks'])


def bank(charts,name,ranks):
    """ONE bank per original, reused across all products, rows and consumers."""
    fmt=N.format_spec(charts.format)
    need(fmt['exponent_bits']==8 and fmt['fraction_bits']==23,'The source packet carries binary32 words')
    need(tuple(charts.system['domains'][name])==(ranks[0],ranks[-1]),'Changed original carrier')
    banks=charts.system.setdefault('finite_source_banks',{})
    if name not in banks:
        base='@finite-source/'+digest(dict(source=charts.system['source'],word=name,ranks=ranks))
        choices=[base+'/'+str(i) for i in range(len(ranks))]
        need(not set(choices)&set(charts.system['domains']),'Original selector collision')
        for c in choices:charts.system['domains'][c]=[0,1]
        charts.equal([(c,1) for c in choices],-1)
        charts.equal([(name,1)]+[(c,-r) for c,r in zip(choices,ranks,strict=True)])
        banks[name]=dict(ranks=ranks,choices=choices)
    need(banks[name]['ranks']==ranks,'Incompatible shared original banks')
    return banks[name]['choices']


def inline_product(charts,packet,input_index,output,columns,*,external=()):
    """Install the packet value at the exact ordered-prefix boundary.

    Every native range and external read must be preserved. Column guards are
    applied to the SAME original selector. This is exact private-state
    projection, not replacing the native runtime or its signed-zero behavior.
    """
    need(charts.system['source']==packet['source'],'Different source bindings')
    need(output not in external and output not in charts.charts and not any(n==output for n,_ in charts.forms),
         'A retained or previously compiled product cannot be privately projected')
    need(not any(output in r['coefficients'] for r in charts.system['rows']), 'Outside constraint reads this product')
    name=packet['names'][input_index];ranks=packet['ranks'][input_index]
    columns=np.asarray(columns);need(columns.dtype==np.dtype('u4') and len(columns)>=len(ranks),'Complete native columns required')
    choices=bank(charts,name,ranks);ds=charts.system['domains'];bounds=ds[output]
    values=columns[:len(ranks)].view('f4');returned=N.rank(values)
    for c,r in zip(choices,returned,strict=True):
        if not bounds[0]<=int(r)<=bounds[1]:charts.row({c:-1})
    charts.forms[(output,'value')]=({c:Q(float(v)) for c,v in zip(choices,values,strict=True) if v},Q(0))
    del ds[output]
    charts.system.setdefault('projected_original_products',[]).append(dict(output=output,original=name,
        columns=[int(r) for r in returned],packet=packet['id']))


def row_projection(assembly,packet,address,report,arrays):
    """Exact boundary replacement for a complete actual ordered row.

    No product return is independently selectable. Stored columns carry ONE
    original selector into every actual prefix use. This expanded interface
    keeps all sums (including padding) and the learned bias. It is a relation,
    not a newly evaluated source row or a claim of original feasibility.
    """
    need(report['packet']==packet['id'] and report['start']<=address<report['stop'],
         'Packet and complete row range differ')
    # Do not accept supplied values merely because a receipt names them.
    need(packet==plan(assembly,packet['node']),'Changed shared original carrier or source')
    relation=assembly.unit(packet['node'],address)[0]['relation']
    selected=np.flatnonzero(arrays['row']==address)
    by_step={int(arrays['step'][i]):int(i) for i in selected}
    need(len(by_step)==len(selected),'Duplicate source product store')
    original_map={name:i for i,name in enumerate(packet['names'])}
    substitutions={};retained=[];read=set()
    # All columns are checked in one exact batch; do not re-run a vector kernel
    # for each individual source occurrence.
    count=arrays['columns'].shape[1]
    inputs=np.asarray([r+[r[-1]]*(count-len(r)) for r in packet['ranks']],dtype='i8')
    if len(selected):
        product_columns(arrays['coefficient'][selected].view('f4'),N.word(inputs[arrays['original'][selected]]),
                        arrays['columns'][selected])
    for step,s in enumerate(relation['stores']):
        if s['kind']=='mul' and any('variable' in o for o in (s['left'],s['right'])):
            need(step in by_step,'Missing actual product occurrence')
            i=by_step.pop(step);v=next(o['variable'] for o in (s['left'],s['right']) if 'variable' in o)
            fixed=next(o for o in (s['left'],s['right']) if 'constant' in o)
            j=original_map[v];bind=fixed['binding'];ranks=packet['ranks'][j]
            need(int(arrays['original'][i])==j and int(arrays['parameter'][i])==bind['index'] and
                 int(arrays['coefficient'][i])==bind['bits'],'Changed common original or learned coefficient binding')
            columns=arrays['columns'][i,:len(ranks)]
            substitutions[s['output']]=dict(original=v,ranks=ranks,columns=[int(b) for b in columns])
            read.add(v)
        else:retained.append(s)
    need(not by_step,'Packet contains a nonexistent source product')
    out=dict(law=LAW+'/ordered-prefix-projection',packet=packet['id'],source=packet['source'],
             assembly=assembly.id,relation=relation['id'],node=packet['node'],address=address,
             inputs=sorted(read),output=relation['output'],substitutions=substitutions,stores=retained,
             actual_stores=len(relation['stores']),projected_products=len(substitutions),
             proof='NativeSwitchPartition.shared_finite_packet_iff; BoundarySupport.equivalence_of_record_expansions',
             scope='Exact numerical boundary relation with complete private-product reconstruction; caller retains guards, outside reads and native/refusal context')
    out['id']='native-original-prefix-'+digest(out);return out


def compile_projection(charts,packet,projection,*,external=()):
    """Consume a verified row projection in the OWNED joint native compiler.

    The caller supplies all native prefix ranges and must authenticate the
    projection with row_projection. Only the product variables are removed;
    native addition cells and their actual shared prefix parities remain.
    """
    need(projection['id']=='native-original-prefix-'+digest({k:v for k,v in projection.items() if k!='id'}) and
         projection['source']==packet['source'] and projection['packet']==packet['id'],'Changed complete row projection')
    index={name:i for i,name in enumerate(packet['names'])}
    for output,s in projection['substitutions'].items():
        j=index[s['original']];need(s['ranks']==packet['ranks'][j],'Changed original rank bank')
        inline_product(charts,packet,j,output,np.asarray(s['columns'],dtype='u4'),external=external)
    for s in projection['stores']:charts.store(s)
    removed=set(projection['substitutions'])
    charts.system['native_words']=[n for n in charts.system['native_words'] if n not in removed]
    charts.system.setdefault('original_prefix_projections',[]).append(projection['id'])


def encode(arrays):
    """Literal integer columns for public transport; no float serialization."""
    return {k:dict(dtype=str(a.dtype),shape=list(a.shape),values=a.tolist()) for k,a in arrays.items()}


def decode(payload):
    result={}
    need(type(payload)is dict,'Complete literal packet arrays required')
    for k,row in payload.items():
        need(set(row)=={'dtype','shape','values'} and row['dtype']=='uint32','Literal uint32 columns required')
        a=np.asarray(row['values'])
        need(list(a.shape)==row['shape'] and a.dtype.kind in 'iu' and bool(np.all(a>=0) and np.all(a<=2**32-1)),
             'Out-of-range literal column; implicit narrowing is forbidden')
        result[k]=a.astype('u4')
    return result


def shared_product_image(reader, requests, domains, *, max_cells=1000000, inlets=None):
    """Bind complete unary product families at an admitted internal boundary.

    Unlike plan(), this does not claim that its inlet is an original. Each
    finite carrier is a supplied source-necessary boundary premise. All uses
    in the requested complete rows share ONE inlet; no Cartesian product of
    inlet carriers is enumerated. Every column is checked by product_columns.
    """
    need(isinstance(requests,list) and requests and
         len({tuple(r) for r in requests})==len(requests),'Distinct complete source rows required')
    need(type(max_cells)is int and max_cells>0,'Explicit local native-cell allowance required')
    groups={};relations=[];stores=0
    for node,address in requests:
        relation=reader.relation(node,address);relations.append(relation['id']);stores+=len(relation['stores'])
        for step,s in enumerate(relation['stores']):
            if s['kind']!='mul':continue
            sides=(s['left'],s['right']);vs=[a for a in sides if 'variable' in a]
            if not vs:continue
            fixed=[a for a in sides if 'constant' in a]
            need(len(vs)==len(fixed)==1 and vs[0]['variable'] in relation['incoming'],
                 'Only actual inlet times learned-constant products are admitted')
            name=vs[0]['variable']
            if inlets is not None and name not in inlets:continue
            bind=fixed[0].get('binding',{})
            need(set(bind)=={'parameter','index','bits'},'Complete learned coefficient binding required')
            coefficient=np.asarray([bind['bits']],dtype='u4').view('f4')[0]
            need(np.isfinite(coefficient) and Q(float(coefficient))==Q(fixed[0]['constant']),
                 'Learned constant is not its declared binary32 word')
            need(name in domains and len(domains[name])==2 and
                 all(type(v)is int for v in domains[name]) and
                 0<=domains[name][0]<=domains[name][1]<=2*N.MAXMAG,'Complete finite inlet carrier required')
            groups.setdefault(name,[]).append(dict(output=s['output'],node=node,address=address,
                step=step,relation=relation['id'],binding=bind,coefficient=fixed[0]['constant']))
    need(groups,'No admitted shared constant-product family')
    if inlets is not None:
        need(isinstance(inlets,list) and inlets and len(inlets)==len(set(inlets)) and
             set(inlets)<=set(groups),'Requested inlets must be actual complete product families')
        groups={n:groups[n] for n in sorted(inlets)}
    cells=sum(len(uses)*(domains[n][1]-domains[n][0]+1) for n,uses in groups.items())
    need(cells<=max_cells,'Shared product image exceeds the declared local cell allowance')
    packets=[]
    for name,uses in sorted(groups.items()):
        ranks=list(range(domains[name][0],domains[name][1]+1))
        inputs=np.repeat(N.word(np.asarray(ranks,dtype='i8'))[None,:],len(uses),axis=0)
        coefficients=np.asarray([u['binding']['bits'] for u in uses],dtype='u4').view('f4')
        columns=product_columns(coefficients,inputs)
        returned=N.rank(columns.view('f4'))
        need(len({u['output'] for u in uses})==len(uses),'Duplicate product return in one source family')
        packets.append(dict(word=name,ranks=ranks,uses=uses,
            columns={name:ranks,**{u['output']:[int(r) for r in col] for u,col in zip(uses,returned,strict=True)}}))
    out=dict(law='shared-boundary-native-product-image/v1',source=reader.source.identity,
        requests=requests,relations=relations,inlets=sorted(groups),domains={n:list(domains[n]) for n in sorted(groups)},
        groups=packets,primitive_cell_checks=cells,native_stores_retained=stores,
        source_executions=0,proof=['NativeSwitchPartition.shared_finite_packet_iff',
        'NativeSwitchPartition.shared_finite_choice_unique','native_source_packets.product_columns'],
        scope='Exact local product tuple conditional on one admitted inlet word. Internal carrier need not be an attained original image. All ordered prefixes and enclosing consumers/refusals/futures remain.')
    out['id']='shared-native-product-image-'+digest(out);return out


def verify_shared_product_image(reader,image):
    expected=shared_product_image(reader,image['requests'],image['domains'],
        max_cells=image['primitive_cell_checks'],inlets=image['inlets'])
    need(expected==image,'Changed shared source, carrier, coefficient binding or native product tuple')
    return dict(holds=True,source=image['source'],groups=len(image['groups']),
        exact_cells=image['primitive_cell_checks'],original_membership_proved=False)


def integer_product_image(image,system):
    """Carry actual product tuples into their proved integer helper records.

    The caller authenticates image and the parent system separately. The
    helper's defining equation is checked in that complete parent, before any
    unit elimination. A reduced consumer may retain any subset of the columns.
    """
    from . import native_rank_feasibility as R
    need(image['id']=='shared-native-product-image-'+digest({k:v for k,v in image.items() if k!='id'}) and
         system.get('source')==image['source'] and system.get('relations')==image['relations'],
         'Changed source or complete ordered-row bindings')
    ds,rows=R.validate(system);groups=[]
    keys={(tuple(sorted(r['coefficients'].items())),r['bias']) for r in rows}
    for g in image['groups']:
        columns=dict(g['columns']);definitions=[]
        for word,values in list(columns.items()):
            need(word in system['native_words'],'Product tuple is not part of the actual native parent')
            half,opened=word+'/cell-half',word+'/cell-open'
            if half not in ds and opened not in ds:continue
            need(half in ds and opened in ds and 0<=ds[opened][0]<=ds[opened][1]<=1,
                 'Missing binary native-helper carrier')
            closed=N.rank_chart('binary32',*ds[word])['closed_rank_parity']
            cs={word:1,half:-2,opened:1}
            need((tuple(sorted(cs.items())),-closed) in keys and
                 (tuple(sorted((n,-c) for n,c in cs.items())),closed) in keys,
                 'Missing complete native-helper defining equation')
            parities=[(closed-r)%2 for r in values]
            columns[opened]=parities;columns[half]=[(r-closed+p)//2 for r,p in zip(values,parities,strict=True)]
            definitions.append(dict(word=word,half=half,open=opened,closed_parity=closed))
        groups.append(dict(word=g['word'],ranks=g['ranks'],columns=columns,definitions=definitions))
    return dict(law='shared-native-product-integer-image/v1',source=image['source'],
        image=image['id'],parent=digest(system),groups=groups,
        premise='Verified complete source product image and exact parent-to-consumer expansion; no original attainment assertion')

