"""Acquire the complete joint guard image of an admitted native tree ensemble.

No component locations or attainable leaf tuples are inputs. Engine-specific
source read-back is separate; this module consumes its authenticated tree dump.
"""
from bisect import bisect_right
from copy import deepcopy
from itertools import product,islice
from math import isfinite,isnan,prod
import hashlib
import json
import struct
import time
import numpy as np

MASK=(1<<64)-1
LOW=0x000fffffffffffff  # -infinity in ordered non-NaN word ranks
HIGH=0xfff0000000000000
NAN_WORDS=2*((1<<52)-1)
ZERO=float(struct.unpack('<f',struct.pack('<f',1e-35))[0])


def need(ok,message):
    if not ok:
        raise ValueError(message)


def word(x):
    return struct.unpack('<Q',struct.pack('<d',float(x)))[0]


def scalar(w):
    need(type(w) is int and 0<=w<=MASK,'Invalid binary64 word')
    return struct.unpack('<d',struct.pack('<Q',w))[0]


def rank(x):
    need(not isnan(float(x)),'NaN has no ordered numeric rank')
    w=word(x)
    return (~w&MASK) if w>>63 else w^(1<<63)


def unrank(r):
    need(type(r) is int and LOW<=r<=HIGH,'Outside non-NaN word ranks')
    return scalar((r^(1<<63)) if r>=(1<<63) else (~r&MASK))


def first_gt(x):
    if x==float('inf'):
        return HIGH+1
    if x==0:
        return rank(0.)+1
    return rank(x)+1


def first_ge(x):
    return rank(-0.) if x==0 else rank(x)


def prepared(x):
    return 0. if abs(x)<=ZERO else x


def decide(p,x):
    x=prepared(float(x))
    if p['kind']=='cat':
        if isnan(x):
            return False
        need(-2147483649<x<2147483648,'Undefined native categorical conversion')
        v=int(x)
        return v>=0 and v in p['categories']
    if isnan(x) and p['missing']!='NaN':
        x=0.
    if (p['missing']=='Zero' and abs(x)<=ZERO) or (p['missing']=='NaN' and isnan(x)):
        return p['default_left']
    return x<=p['threshold']


def _check_zero_modifier(dump, key):
    if key in dump and dump[key] is not None:
        val = dump[key]
        need(
            type(val) in (int, float) and not isinstance(val, bool) and isfinite(val) and float(val) == 0.0,
            f'Unsupported non-zero prediction modifier: {key}',
        )


def _check_unit_modifier(obj, key):
    if key in obj and obj[key] is not None:
        val = obj[key]
        need(
            type(val) in (int, float) and not isinstance(val, bool) and isfinite(val) and float(val) == 1.0,
            f'Unsupported non-unit prediction modifier: {key}',
        )


def _check_disabled_modifier(obj, key):
    if key in obj and obj[key] is not None:
        val = obj[key]
        need(val is False, f'Unsupported prediction modifier: {key}')


def admit(dump):
    need(isinstance(dump, dict), 'Tree dump must be a dict')
    need(dump['num_class']==dump['num_tree_per_iteration']==1 and dump['objective']=='regression'
         and not dump.get('average_output',False),'Unsupported complete prediction profile')
    _check_unit_modifier(dump, 'shrinkage')
    _check_zero_modifier(dump, 'init_score')
    _check_zero_modifier(dump, 'base_score')
    _check_disabled_modifier(dump, 'boost_from_average')
    _check_disabled_modifier(dump, 'sigmoid')
    features=dump['max_feature_idx']+1
    need(type(features) is int and features>0,'Feature dimension')
    predicates=[];trees=[];seen_objects=set()
    for t,info in enumerate(dump['tree_info']):
        need(isinstance(info, dict), 'Tree info entry must be a dict')
        _check_unit_modifier(info, 'shrinkage')
        _check_zero_modifier(info, 'init_score')
        _check_zero_modifier(info, 'base_score')
        _check_disabled_modifier(info, 'boost_from_average')
        _check_disabled_modifier(info, 'sigmoid')
        need(info['tree_index']==t and info['num_leaves']>=1,'Tree order or extent')
        nodes={};leaves={}
        def visit(n):
            need(type(n) is dict and id(n) not in seen_objects,'Aliased/cyclic source tree')
            seen_objects.add(id(n))
            if 'leaf_value' in n:
                need('leaf_const' not in n and 'leaf_coeff' not in n,'Linear leaf unsupported')
                i=n.get('leaf_index',0)
                need(type(i) is int and i>=0 and i not in leaves and isfinite(n['leaf_value']),'Invalid leaf')
                leaves[i]=float(n['leaf_value']);return -i-1
            i=n['split_index'];f=n['split_feature'];kind=n['decision_type']
            need(type(i) is int and i>=0 and i not in nodes and type(f) is int and 0<=f<features,
                 'Invalid split/source feature')
            need(kind in ('==','<=') and n['missing_type'] in ('None','Zero','NaN')
                 and type(n['default_left']) is bool,'Unsupported native branch')
            p=dict(feature=f,kind='cat' if kind=='==' else 'num',missing=n['missing_type'],
                   default_left=n['default_left'])
            if kind=='==':
                cats=tuple(map(int,n['threshold'].split('||'))) if n['threshold'] else ()
                need(len(cats)==len(set(cats)) and all(0<=c<2**31 for c in cats),'Invalid native bitset')
                p['categories']=cats
            else:
                need(type(n['threshold']) in (int,float) and isfinite(n['threshold']),'Nonfinite threshold')
                p['threshold']=float(n['threshold'])
            index=len(predicates);predicates.append(p);nodes[i]=None
            left,right=visit(n['left_child']),visit(n['right_child'])
            nodes[i]=(index,left,right);return i
        root=visit(info['tree_structure'])
        need(set(leaves)==set(range(info['num_leaves'])) and set(nodes)==set(range(info['num_leaves']-1)),
             'Incomplete tree topology')
        need(root==(0 if nodes else -1),'Foreign tree root')
        trees.append(dict(nodes=nodes,leaves=leaves,root=root))
    need(trees,'Empty source ensemble')
    return dict(features=features,predicates=predicates,trees=trees)


def axis(predicates,indices):
    categorical=any(predicates[i]['kind']=='cat' for i in indices)
    low,high=(first_gt(-2147483649.),first_ge(2147483648.)-1) if categorical else (LOW,HIGH)
    cuts={low,high+1}
    def cut(r):
        if low<r<=high:
            cuts.add(r)
    cut(first_ge(-ZERO));cut(first_gt(ZERO))
    for i in indices:
        p=predicates[i]
        if p['kind']=='num':
            cut(first_gt(p['threshold']))
        else:
            for c in p['categories']:
                cut(first_gt(-1.) if c==0 else first_ge(float(c)))
                cut(first_ge(float(c+1)))
    cuts=sorted(cuts);atoms=[];by_signature={};interval_ids=[]
    def intern(x,piece):
        signature=tuple(decide(predicates[i],x) for i in indices)
        if signature not in by_signature:
            by_signature[signature]=len(atoms)
            atoms.append(dict(signature=signature,pieces=[],representative=word(x)))
        at=by_signature[signature];atoms[at]['pieces'].append(piece);return at
    for a,b in zip(cuts[:-1],cuts[1:],strict=True):
        need(a<b,'Empty numeric atom')
        at=intern(unrank(a),[a,b-1]);interval_ids.append(at)
        need(tuple(decide(predicates[i],unrank(b-1)) for i in indices)==atoms[at]['signature'],
             'Predicate endpoint changed inside an alleged atom')
    nan_id=intern(float('nan'),'NaN')
    for a in atoms:
        a['word_count']=sum(NAN_WORDS if p=='NaN' else p[1]-p[0]+1 for p in a['pieces'])
    need(sum(a['word_count'] for a in atoms)==high-low+1+NAN_WORDS,'Axis word cover incomplete')
    return dict(categorical=categorical,low=low,high=high,cuts=cuts,interval_ids=interval_ids,
                nan_id=nan_id,indices=indices,atoms=atoms)


def locate(a,x):
    if isnan(float(x)):
        return a['nan_id']
    r=rank(x);need(a['low']<=r<=a['high'],'Original outside defined categorical conversion domain')
    return a['interval_ids'][bisect_right(a['cuts'],r)-1]


def model_digest(model, *, source, axes, dimensions):
    """Deterministic IEEE-754 binary64-word-bound SHA-256 digest of the admitted ensemble & cover."""
    canon_predicates = []
    for p in model['predicates']:
        entry = {
            'feature': p['feature'],
            'kind': p['kind'],
            'missing': p['missing'],
            'default_left': p['default_left'],
        }
        if p['kind'] == 'num':
            entry['threshold_word'] = word(p['threshold'])
        else:
            entry['categories'] = list(p['categories'])
        canon_predicates.append(entry)
    canon_trees = []
    for tr in model['trees']:
        canon_trees.append({
            'root': tr['root'],
            'nodes': [[k, list(tr['nodes'][k])] for k in sorted(tr['nodes'])],
            'leaves': [[k, word(tr['leaves'][k])] for k in sorted(tr['leaves'])],
        })
    body = {
        'source': source,
        'features': model['features'],
        'dimensions': list(dimensions),
        'axes': axes,
        'predicates': canon_predicates,
        'trees': canon_trees,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _checkpoint_digest(payload):
    body = {
        'source': payload.get('source'),
        'model_sha256': payload.get('model_sha256'),
        'dimensions': payload.get('dimensions'),
        'axes': payload.get('axes'),
        'next_ordinal': payload.get('next_ordinal'),
        'status': payload.get('status'),
        'terminals': payload.get('terminals'),
        'table': payload.get('table'),
        'counts': payload.get('counts'),
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _verify_resumed_terminals(model, terminals, table):
    need(isinstance(terminals, list) and isinstance(table, list), 'Invalid resumed checkpoint structure')
    n_trees = len(model['trees'])
    n_terms = len(terminals)
    for idx in table:
        need(type(idx) is int and 0 <= idx < n_terms, 'Invalid resumed table index')
    by_tuple = {}
    for i, t in enumerate(terminals):
        need(isinstance(t, dict) and isinstance(t.get('leaves'), list) and len(t['leaves']) == n_trees,
             'Invalid resumed terminal')
        key = tuple(t['leaves'])
        need(key not in by_tuple, 'Repeated resumed terminal')
        result = np.float64(0)
        with np.errstate(all='ignore'):
            for tree, leaf in zip(model['trees'], key, strict=True):
                need(type(leaf) is int and leaf in tree['leaves'], 'Invalid resumed leaf index')
                result = np.add(result, np.float64(tree['leaves'][leaf]), dtype=np.float64)
        need(not np.isnan(result), 'Unexpected NaN from resumed terminal ordered sum')
        expected_w = word(result)
        need(t.get('raw') == expected_w and t.get('normal') == expected_w,
             'Resumed terminal score disagrees with model leaves')
        by_tuple[key] = i
    return by_tuple


def compile(dump,source,*,cell_limit=2000000,checkpoint=None,deadline=None,resume=None,stop_after_cells=None):
    start=time.perf_counter();model=admit(dump);predicates=model['predicates']
    if stop_after_cells is not None:
        need(type(stop_after_cells) is int and stop_after_cells>=0,'Invalid stop_after_cells')
    axes=[axis(predicates,[i for i,p in enumerate(predicates) if p['feature']==f])
          for f in range(model['features'])]
    dimensions=[len(a['atoms']) for a in axes];cardinality=prod(dimensions)
    current_model_sha256=model_digest(model,source=source,axes=axes,dimensions=dimensions)
    prefix=dict(source=source,axes=axes,dimensions=dimensions,model=model,model_sha256=current_model_sha256,
                original_word_count=prod(sum(a['word_count'] for a in ax['atoms']) for ax in axes))
    if cardinality>cell_limit:
        if checkpoint:
            snap=dict(prefix,terminals=[],table=[],next_ordinal=0,status='UNRESOLVED',
                      reason='storage ceiling',counts=dict(source_branch_steps=0,ordered_adds=0))
            snap['checkpoint_sha256']=_checkpoint_digest(snap)
            checkpoint(snap)
        raise ValueError('Complete atom product exceeds storage ceiling: '+str(cardinality))
    terminals=[];by_tuple={};table=[];paths=0;adds=0
    first=0
    if resume is not None:
        need(isinstance(resume, dict),'Resume checkpoint must be a dict')
        need(resume.get('source')==source and json.dumps(resume.get('axes'),sort_keys=True)==json.dumps(axes,sort_keys=True)
             and resume.get('dimensions')==dimensions,'Resume belongs to another source/cover')
        need(resume.get('model_sha256')==current_model_sha256,'Resume model digest mismatch')
        need(isinstance(resume.get('checkpoint_sha256'),str)
             and resume.get('checkpoint_sha256')==_checkpoint_digest(resume),'Resume checkpoint digest mismatch')
        terminals=deepcopy(resume['terminals']);table=list(resume['table']);first=resume.get('next_ordinal')
        need(type(first) is int and first==len(table) and 0<=first<=cardinality,'Invalid completed prefix')
        by_tuple=_verify_resumed_terminals(model,terminals,table)
        counts=resume.get('counts')
        need(isinstance(counts,dict) and type(counts.get('source_branch_steps')) is int
             and counts['source_branch_steps']>=0 and type(counts.get('ordered_adds')) is int
             and counts['ordered_adds']>=0,'Invalid resumed counts')
        paths=counts['source_branch_steps'];adds=counts['ordered_adds']
    def saved(ordinal,status):
        snap=dict(prefix,terminals=deepcopy(terminals),table=list(table),next_ordinal=ordinal,status=status,
                  counts=dict(source_branch_steps=paths,ordered_adds=adds))
        snap['checkpoint_sha256']=_checkpoint_digest(snap)
        return snap
    processed_this_call=0
    for ordinal,selected in enumerate(islice(product(*(range(n) for n in dimensions)),first,None),first):
        if deadline is not None and time.perf_counter()>deadline:
            if checkpoint:
                checkpoint(saved(ordinal,'UNRESOLVED'))
            raise TimeoutError('Complete acquisition unfinished; no smaller-domain result')
        if stop_after_cells is not None and processed_this_call>=stop_after_cells:
            if checkpoint:
                checkpoint(saved(ordinal,'UNRESOLVED'))
            raise TimeoutError('Complete acquisition paused at stop_after_cells; no smaller-domain result')
        decisions={}
        for a,index in zip(axes,selected,strict=True):
            decisions.update(zip(a['indices'],a['atoms'][index]['signature'],strict=True))
        leaves=[]
        for tree in model['trees']:
            n=tree['root']
            while n>=0:
                p,left,right=tree['nodes'][n];n=left if decisions[p] else right;paths+=1
            leaves.append(-n-1)
        key=tuple(leaves)
        if key not in by_tuple:
            result=np.float64(0)
            with np.errstate(all='ignore'):
                for tree,leaf in zip(model['trees'],leaves,strict=True):
                    result=np.add(result,np.float64(tree['leaves'][leaf]),dtype=np.float64);adds+=1
            need(not np.isnan(result),'Unexpected NaN from finite-leaf ordered sum')
            by_tuple[key]=len(terminals)
            terminals.append(dict(leaves=leaves,raw=word(result),normal=word(result)))
        table.append(by_tuple[key])
        processed_this_call+=1
        if checkpoint and (ordinal+1)%4096==0:
            checkpoint(saved(ordinal+1,'PARTIAL'))
    packet=dict(source=source,axes=axes,dimensions=dimensions,table=table,terminals=terminals,
        original_word_count=prefix['original_word_count'],source_predicates=len(predicates),trees=len(model['trees']),
        counts=dict(atom_products=cardinality,terminal_tuples=len(terminals),source_branch_steps=paths,
                    ordered_adds=adds),seconds=time.perf_counter()-start)
    return packet


def query(packet,values):
    need(isinstance(values,np.ndarray) and values.dtype==np.float64 and values.shape==(len(packet['axes']),),
         'Complete native binary64 original required')
    ordinal=0
    for a,n,x in zip(packet['axes'],packet['dimensions'],values,strict=True):
        ordinal=ordinal*n+locate(a,x)
    t=packet['terminals'][packet['table'][ordinal]]
    return dict(raw=np.asarray([scalar(t['raw'])],np.float64),normal=np.asarray([scalar(t['normal'])],np.float64),
                leaves=np.asarray(t['leaves'],np.float64))


def digest(packet):
    body={k:v for k,v in packet.items() if k!='seconds'}
    return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def restore(packet,source,expected_digest):
    need(isinstance(packet, dict),'Exported packet must be a dict')
    need(packet.get('source')==source and digest(packet)==expected_digest,'Wrong exported source/program')
    need(len(packet['table'])==prod(packet['dimensions']) and all(0<=i<len(packet['terminals']) for i in packet['table']),
         'Incomplete exported cover')
    return deepcopy(packet)
