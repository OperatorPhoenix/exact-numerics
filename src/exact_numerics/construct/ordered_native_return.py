"""Pull a rectified ordered binary32 row back to an interval of earlier native accumulators."""
from fractions import Fraction as Q
from functools import lru_cache

import numpy as np

try:
    from . import native_preimages as rounding
except ImportError:
    rounding = None  # type: ignore[assignment]
try:
    from .native_preimages import MAXMAG, rank, word
except ImportError:
    MAXMAG = None  # type: ignore[assignment]
    rank = None  # type: ignore[assignment]
    word = None  # type: ignore[assignment]
try:
    from .topology_recovery_graph import need
except ImportError:
    need = None  # type: ignore[assignment]


TOP = 2 * (0x7F7FFFFF if MAXMAG is None else MAXMAG)
STORE_EXCLUSION_LAW='source-native-fixed-store-exclusion/v1'


def native_relation_inventory(graph):
    """Locate actual ordered writers; no supplied activity or source execution."""
    from .topology_recovery_graph import Source
    from . import spatial_program as S
    S.validate(graph);source=Source(graph);writers=[]
    for n in graph['nodes']:
        s=n['attrs'];k=n['kind']
        if k=='conv2d':terms=s['in_channels']*s['kernel']**2;stores=2*terms+(len(n['parameters'])==2)
        elif k=='linear':terms=s['cols'];stores=2*terms+1
        elif k=='spatial_mean':terms=s['rows']*s['cols'];stores=terms+1
        else:continue
        writers.append(dict(node=n['id'],kind=k,rows=int(np.prod(n['shape'])),terms=terms,
            stores_per_row=stores,source_clock=source.index[n['id']],parent=n['inputs'][0],
            observed_by=[p for p,w in source.outputs.items() if n['id'] in source.cone([w])]))
    return dict(source=source.identity,writers=writers,observations=source.outputs,
        relation='Exact finite numerical product/add/division cells with shared integer word ranks',
        numerical_zero_quotient=True,
        scope='Successful finite ordered writers, conditional on their actual incoming records. Other writers, bit observations, refusal order and futures remain in the enclosing source.',
        original_domain_feasibility='open; a writer relation is not a realizable original assignment',
        source_evaluations=0,original_model_queries=0)


class NativeRowReader:
    """Authenticate one source once while expanding its complete row cone."""
    def __init__(self, graph):
        from .topology_recovery_graph import Source, digest
        self.inventory=native_relation_inventory(graph);self.source=Source(graph)
        self.writers={r['node']:r for r in self.inventory['writers']}
        self.parameters={};self.parameter_hashes={k:digest(v) for k,v in self.source.parameters.items()}

    def relation(self,node,address):
        return _native_row_relation(self,node,address)


def native_row_relation(graph,node,address):
    return NativeRowReader(graph).relation(node,address)


def _native_row_relation(reader, node, address):
    """Expand ONE actual ordered row into joint native record factors.

    Every occurrence of a parent coordinate has the same name across rows.
    Stores are retained even for padding, zero coefficients and bias. This is
    a source-bound mathematical interface, not a changed execution schedule.
    """
    from .topology_recovery_graph import digest
    from . import spatial_program as S
    source=reader.source
    found=[reader.writers[node]] if node in reader.writers else []
    need(len(found)==1,'No admitted ordered native writer at this node')
    info=found[0];need(type(address)is int and 0<=address<info['rows'],'Invalid source row address')
    n=source.by[node];s=n['attrs'];parent=n['inputs'][0];steps=[];incoming={};bindings=reader.parameters
    def fixed(value,binding):return dict(constant=str(Q(float(value))),binding=binding)
    def parameter(key,index):
        if key not in bindings:bindings[key]=S.array(source.parameters[key]).ravel()
        value=bindings[key][index]
        return fixed(value,dict(parameter=key,index=index,bits=int(value.view('u4'))))
    def inlet(index):
        name=parent+'['+str(index)+']';incoming[name]=dict(wire=parent,index=index)
        return dict(variable=name)
    def store(kind,left,right):
        name=node+'['+str(address)+']/store'+str(len(steps))
        steps.append(dict(kind=kind,left=left,right=right,output=name));return dict(variable=name)
    acc=fixed(0,dict(role='initial-prefix'))
    if n['kind']=='conv2d':
        ci,co,h,w,k=[s[v] for v in ('in_channels','out_channels','rows','cols','kernel')]
        channel,site=divmod(address,h*w);i,j=divmod(site,w);pad=k//2
        for c in range(ci):
            for r in range(k):
                for t in range(k):
                    ii,jj=i+r-pad,j+t-pad
                    x=inlet(c*h*w+ii*w+jj) if 0<=ii<h and 0<=jj<w else fixed(0,dict(role='padding',coordinate=[c,ii,jj]))
                    weight=parameter(n['parameters'][0],((channel*ci+c)*k+r)*k+t)
                    acc=store('add',acc,store('mul',weight,x))
        if len(n['parameters'])==2:acc=store('add',acc,parameter(n['parameters'][1],channel))
    elif n['kind']=='linear':
        batch,channel=divmod(address,s['out'])
        for j in range(s['cols']):
            acc=store('add',acc,store('mul',parameter(n['parameters'][0],channel*s['cols']+j),inlet(batch*s['cols']+j)))
        acc=store('add',acc,parameter(n['parameters'][1],channel))
    else:
        extent=s['rows']*s['cols']
        for j in range(extent):acc=store('add',acc,inlet(address*extent+j))
        extent_word=np.float32(extent)
        need(np.isfinite(extent_word) and int(extent_word)==extent,'Stored mean extent must equal the declared positive count')
        acc=store('div',acc,fixed(extent_word,dict(role='stored-extent',extent=extent)))
    output=node+'['+str(address)+']';steps[-1]['output']=output
    result=dict(law='source-ordered-native-cell-relation/v1',source=source.identity,node=node,address=address,
        source_clock=source.index[node],format='binary32',incoming=incoming,output=output,stores=steps,
        native_stores=len(steps),numerical_zero_quotient=True,
        expansion_sha256=digest(n),parameter_sha256={k:reader.parameter_hashes[k] for k in n['parameters']},
        arithmetic_premise='Separate correctly rounded binary32 product/add/division stores in declared order; no FMA or reassociation',
        claim='Complete finite numerical row relation, conditional on admitted incoming source records',
        source_membership_proved=False,refusal_clock_preserved_by='Unchanged enclosing source; no row scheduling replacement')
    need(len(steps)==info['stores_per_row'],'Incomplete source store expansion')
    result['id']='native-row-relation-'+digest(result);return result


def row_cell_constraints(relation, domains):
    """Compile a chosen rank-chart branch to exact rational linear predicates.

    This performs no independent interval support. Domains retain integer ranks,
    and every half-cell tests the actual RETURNED rank's parity. Other chart
    branches form a disjunction; omitting them is conditional admission, not
    coverage. The caller authenticates the row against its source.
    """
    need(relation.get('law')=='source-ordered-native-cell-relation/v1','Complete source row relation required')
    names=set(relation['incoming'])|{s['output'] for s in relation['stores']}
    need(type(domains)is dict and set(domains)==names,'Every shared input/product/prefix/return needs one rank domain')
    return affine_store_cells(relation['id'],relation['source'],relation['format'],relation['stores'],domains)


def affine_store_cells(identity, source, fmt, stores, domains):
    """Owned exact rank-chart cells, shared by rows and connected graphs.

    This is arithmetic admission only. The caller authenticates every store,
    coefficient and chart against its complete source. No synthetic row is
    passed off as an actual ordered writer. A varying product retains its
    bilinear rank term, lifted exactly by integer_cell_constraints rather
    than replaced by independent product/contact intervals.
    """
    charts={}
    for name,bounds in domains.items():
        need(type(bounds)is list and len(bounds)==2,'Two finite integer rank endpoints required')
        charts[name]=rounding.rank_chart(fmt,*bounds)
    def affine(operand):
        if 'constant' in operand:return {},Q(operand['constant'])
        name=operand['variable'];c=charts[name];return {name:Q(c['slope'])},Q(c['value_offset'])
    def combine(a,b,scale=Q(1)):
        coefficients=dict(a[0])
        for k,v in b[0].items():coefficients[k]=coefficients.get(k,Q(0))+scale*v
        return {k:v for k,v in coefficients.items() if v},a[1]+scale*b[1]
    def scale(a,k):return {v:q*k for v,q in a[0].items() if q*k},a[1]*k
    constraints=[];rank_products={}
    for i,step in enumerate(stores):
        a,b=affine(step['left']),affine(step['right']);kind=step['kind']
        if kind=='add':precursor=combine(a,b)
        elif kind=='mul':
            if a[0] and b[0]:
                from .topology_recovery_graph import digest
                need(len(a[0])==len(b[0])==1,'Each native precursor operand must be one actual word')
                x,sx=next(iter(a[0].items()));z,sz=next(iter(b[0].items()))
                pair=sorted((x,z));p='@native-rank-product/'+digest(pair)
                need(p not in charts,'Native product auxiliary collides with source state')
                rank_products[p]=pair
                precursor=combine(({p:sx*sz},a[1]*b[1]),combine(({x:sx*b[1]},Q(0)),({z:sz*a[1]},Q(0))))
            else:precursor=scale(a,b[1]) if not b[0] else scale(b,a[1])
        else:
            need(kind=='div' and not b[0] and b[1]>0,'Only the actual fixed positive stored divisor is admitted')
            precursor=scale(a,1/b[1])
        y=step['output'];c=charts[y]
        for side in ('lower','upper'):
            edge=({y:Q(c['slope'])},Q(c[side+'_offset']))
            z=combine(precursor,edge,-1) if side=='lower' else combine(edge,precursor,-1)
            constraints.append(dict(store=i,side=side,coefficients={k:str(v) for k,v in z[0].items()},
                constant=str(z[1]),relation='>=0 if even returned significand, otherwise >0',
                closure=dict(variable=y,rank_parity=c['closed_rank_parity'])))
    result=dict(relation=identity,source=source,charts=charts,constraints=constraints,
        exact_on_declared_integer_charts=True,source_membership_proved=False,
        remaining='Conjoin other rows and upstream source writers on the same variables before source feasibility or attainment; no real-rank relaxation is claimed exact.')
    if rank_products:result['rank_products']=rank_products
    return result


def evaluate_cell_constraints(compiled, assignment):
    """Read the joint predicates, retaining which actual shared equation fails."""
    need(type(assignment)is dict and set(assignment)==set(compiled['charts']),'Complete shared rank assignment required')
    for k,r in assignment.items():
        c=compiled['charts'][k]
        need(type(r)is int and c['lower_rank']<=r<=c['upper_rank'],'Integer rank outside its admitted chart')
    failures=[]
    values=dict(assignment)
    for name,(left,right) in compiled.get('rank_products',{}).items():values[name]=assignment[left]*assignment[right]
    for c in compiled['constraints']:
        value=Q(c['constant'])+sum((Q(q)*values[k] for k,q in c['coefficients'].items()),Q(0))
        closed=assignment[c['closure']['variable']]%2==c['closure']['rank_parity']
        if value<0 or value==0 and not closed:failures.append(dict(store=c['store'],side=c['side'],value=str(value),closed=closed))
    return dict(holds=not failures,failed_relations=failures,
        grade='Exact supplied joint rank-branch membership; not a feasibility search or original witness')


def integer_rank_product(system, name, left, right):
    """Exact bounded integer lift of two shared ranks, with shared source bits.

    Four inequalities represent each binary-times-bounded product exactly.
    The same rank's digits are reused across every controlled site. They are
    constrained to reconstruct that rank, including its original upper bound.
    This does not admit the source's elementary calls or upstream originals.
    """
    from .topology_recovery_graph import digest
    ds=system['domains'];rows=system['rows']
    need(name not in ds,'Native product identity collision')
    left,right=sorted((left,right),key=lambda n:(ds[n][1]-ds[n][0],n))
    lo,hi=ds[left];lower,upper=ds[right]
    def row(cs,b=0):rows.append(dict(coefficients={n:v for n,v in cs.items() if v},bias=b,strict=False))
    def eq(terms,b=0):
        cs={}
        for n,c in terms:cs[n]=cs.get(n,0)+c
        row(cs,b);row({n:-c for n,c in cs.items()},-b)
    bits=system.setdefault('rank_bits',{})
    if left not in bits:
        names=['@native-rank-bit/'+digest(left)+'/'+str(i) for i in range((hi-lo).bit_length())]
        for n in names:need(n not in ds,'Native bit identity collision');ds[n]=[0,1]
        bits[left]=dict(lower=lo,upper=hi,bits=names)
        eq([(left,1)]+[(n,-(1<<i)) for i,n in enumerate(names)],-lo)
    else:need((lo,hi)==(bits[left]['lower'],bits[left]['upper']),'Changed shared bit domain')
    selected=[]
    for i,b in enumerate(bits[left]['bits']):
        z=name+'/selected/'+str(i);need(z not in ds,'Native selected-product identity collision')
        ds[z]=[min(0,lower),max(0,upper)];selected.append(z)
        row({z:1,b:-lower});row({z:-1,b:upper})
        row({z:1,right:-1,b:-upper},upper);row({z:-1,right:1,b:lower},-lower)
    corners=[a*b for a in (lo,hi) for b in (lower,upper)];ds[name]=[min(corners),max(corners)]
    eq([(name,1),(right,-lo)]+[(z,-(1<<i)) for i,z in enumerate(selected)])
    system.setdefault('rank_products',{})[name]=dict(left=left,right=right,selected=selected)


def integer_cell_constraints(compiled):
    """Exact integer form of owned chart predicates; no free parity choices.

    Positive denominator clearing turns each edge into an integer E. For the
    SAME returned rank r=2*k+c-p, 0<=p<=1, its native edge is E>=p. Source chart
    coverage and complete upstream realization remain separate obligations.
    """
    from math import lcm
    domains={n:[c['lower_rank'],c['upper_rank']] for n,c in compiled['charts'].items()}
    auxiliary={};rows=[]
    for constraint in compiled['constraints']:
        y=constraint['closure']['variable'];c=constraint['closure']['rank_parity']
        if y not in auxiliary:
            k=y+'/cell-half';p=y+'/cell-open'
            need(k not in domains and p not in domains,'Native integer auxiliary identity collision')
            lo,hi=domains[y];domains[k]=[(lo-c+1)//2,(hi-c+1)//2];domains[p]=[0,1]
            auxiliary[y]=dict(half=k,open=p,closed_parity=c)
            rows.extend([dict(coefficients={y:1,k:-2,p:1},bias=-c,strict=False),
                         dict(coefficients={y:-1,k:2,p:-1},bias=c,strict=False)])
        else:need(auxiliary[y]['closed_parity']==c,'Both edges must share the same returned parity')
        a={n:Q(v) for n,v in constraint['coefficients'].items()};b=Q(constraint['constant'])
        d=lcm(b.denominator,*(v.denominator for v in a.values()))
        cs={n:int(d*v) for n,v in a.items()};p=auxiliary[y]['open'];cs[p]=cs.get(p,0)-1
        rows.append(dict(coefficients=cs,bias=int(d*b),strict=False))
    result=dict(law='exact-native-symbolic-integer-cell/v1',source=compiled['source'],relation=compiled['relation'],
        domains=domains,rows=rows,auxiliary=auxiliary,
        proof='NativeSwitchPartition.symbolic_cell_edge/symbolic_cell_pair/symbolic_rank_exists; owned exact native rank charts',
        scope='Exact conditional integer chart relation. All chart alternatives, upstream source, consumers and future obligations remain required.')
    for name,pair in compiled.get('rank_products',{}).items():integer_rank_product(result,name,*pair)
    if compiled.get('rank_products'):
        result['proof']+='; binary_product_iff/bounded_rank_bit/shared_rank_product'
    return result


def integer_cell_assignment(system,assignment):
    """Unique parity/half extension of the same actual native rank assignment."""
    result=dict(assignment)
    for y,a in system['auxiliary'].items():
        p=(a['closed_parity']-assignment[y])%2
        result[a['open']]=p;result[a['half']]=(assignment[y]-a['closed_parity']+p)//2
    for n,s in system.get('rank_bits',{}).items():
        d=assignment[n]-s['lower']
        for i,b in enumerate(s['bits']):result[b]=(d>>i)&1
    for n,s in system.get('rank_products',{}).items():
        a,b=s['left'],s['right'];result[n]=assignment[a]*assignment[b]
        for digit,z in zip(system['rank_bits'][a]['bits'],s['selected'],strict=True):result[z]=result[digit]*assignment[b]
    return result


class JointNativeCharts:
    """Exact integer union of every native chart on shared word domains.

    A word has ONE selector/part bank, reused by its value, both rounding
    edges and every consumer. Parts are relative to each chart's lower rank:
    mathematical part_i = stored_part_i + lower_i*choice_i. This exact change
    of coordinates removes artificial 32-bit offsets; it does not strengthen
    the real relaxation or supply source feasibility. Integer one-hot selection
    is exact; its real relaxation only nominates weights and assignments.
    """
    def __init__(self, domains, *, source, identity, fmt='binary32'):
        self.format=fmt
        self.system=dict(law='exact-native-joint-chart-relation/v2',source=source,relation=identity,
            domains={n:list(d) for n,d in domains.items()},rows=[],native_words=sorted(domains),
            chart_words={},auxiliary={},
            proof='NativeSwitchPartition.joint_chart_iff, symbolic_cell_pair; owned complete rank_cells',
            scope='Complete finite chart disjunction on shared native words; original-source correspondence remains required')
        self.charts={};self.forms={};self.covers={}

    def row(self,cs,b=Q(0),*,strict=False):
        from math import lcm
        cs={n:Q(v) for n,v in cs.items() if v};b=Q(b)
        ds=self.system['domains']
        for n in list(cs):
            if ds[n][0]==ds[n][1]:b+=cs.pop(n)*ds[n][0]
        if not cs and (b>0 if strict else b>=0):return
        d=lcm(b.denominator,*(v.denominator for v in cs.values()))
        self.system['rows'].append(dict(coefficients={n:int(d*v) for n,v in cs.items()},
            bias=int(d*b)-int(strict),strict=False))

    def equal(self,terms,b=Q(0)):
        cs={}
        for n,v in terms:cs[n]=cs.get(n,Q(0))+v
        self.row(cs,b);self.row({n:-v for n,v in cs.items()},-b)

    @staticmethod
    def combine(a,b,scale=Q(1)):
        cs=dict(a[0])
        for n,v in b[0].items():cs[n]=cs.get(n,Q(0))+scale*v
        return {n:v for n,v in cs.items() if v},a[1]+scale*b[1]

    @staticmethod
    def scale(a,k):return {n:v*k for n,v in a[0].items() if v*k},a[1]*k

    def prepare(self,n):
        if n in self.charts:return self.charts[n]
        ds=self.system['domains'];lo,hi=ds[n];key=(lo,hi)
        if key not in self.covers:self.covers[key]=rounding.rank_cells(self.format,lo,hi)['charts']
        charts=self.covers[key];self.charts[n]=charts
        if len(charts)>1:
            choices=[];parts=[]
            for i,c in enumerate(charts):
                b=n+'/chart-choice/'+str(i);z=n+'/chart-part/'+str(i)
                need(b not in ds and z not in ds,'Shared chart auxiliary identity collision')
                lower,upper=c['lower_rank'],c['upper_rank']
                ds[b]=[0,1];ds[z]=[0,upper-lower]
                choices.append(b);parts.append(z)
                self.row({z:1});self.row({z:-1,b:upper-lower})
            self.equal([(b,1) for b in choices],-1)
            self.equal([(z,1) for z in parts]+[(b,c['lower_rank']) for b,c in zip(choices,charts,strict=True)]+[(n,-1)])
            self.system['chart_words'][n]=dict(choices=choices,parts=parts,
                intervals=[[c['lower_rank'],c['upper_rank']] for c in charts],part_origin='own chart lower rank')
        return charts

    def word(self,n,side='value'):
        key=(n,side)
        if key in self.forms:return self.forms[key]
        charts=self.prepare(n);lo,hi=self.system['domains'][n]
        if len(charts)==1:
            c=charts[0];h=Q(c['slope']);b=Q(c[side+'_offset'])
            out=({},h*lo+b) if lo==hi else ({n:h},b)
        else:
            bank=self.system['chart_words'][n];cs={}
            for c,b,z in zip(charts,bank['choices'],bank['parts'],strict=True):
                cs[z]=Q(c['slope']);cs[b]=Q(c['slope'])*c['lower_rank']+Q(c[side+'_offset'])
            out=({n:v for n,v in cs.items() if v},Q(0))
        self.forms[key]=out;return out

    def operand(self,x):
        return ({},Q(x['constant'])) if 'constant' in x else self.word(x['variable'])

    def lattice_word(self,n,side='value'):
        """The actual dyadic value/edge, on its exact integer lattice.

        This is a linked auxiliary read of the SAME rank and chart bank,
        never a discretization of a learned value or an independently chosen
        interval. Narrow source word ranges give narrow integer products.
        """
        from math import lcm
        key=n+'/native-lattice/'+side;ds=self.system['domains']
        if key in self.system.get('lattice_words',{}):return key,self.system['lattice_words'][key]['scale']
        need(key not in ds,'Native lattice identity collision');cs,b=self.word(n,side)
        scale=lcm(b.denominator,*(v.denominator for v in cs.values()))
        lo,hi=ds[n]
        def endpoint(r):
            c=rounding.chart_cell(self.format,rounding.rank_chart(self.format,r,r),r)
            return Q(c[side])
        low,high=scale*endpoint(lo),scale*endpoint(hi)
        need(low.denominator==high.denominator==1,'Native lattice endpoint is not integral')
        ds[key]=[int(low),int(high)]
        self.equal([(key,1)]+[(v,-scale*q) for v,q in cs.items()],-scale*b)
        self.system.setdefault('lattice_words',{})[key]=dict(word=n,side=side,scale=scale,format=self.format)
        return key,scale

    def product(self,left,right,*,left_side='value',right_side='value'):
        from .topology_recovery_graph import digest
        def form(x,side):return ({},Q(x['constant'])) if 'constant' in x else self.word(x['variable'],side)
        a,b=form(left,left_side),form(right,right_side)
        if not a[0]:return self.scale(b,a[1])
        if not b[0]:return self.scale(a,b[1])
        x,dx=self.lattice_word(left['variable'],left_side);y,dy=self.lattice_word(right['variable'],right_side)
        name='@native-lattice-product/'+digest(sorted((x,y)))
        if name not in self.system.get('rank_products',{}):integer_rank_product(self.system,name,x,y)
        return {name:Q(1,dx*dy)},Q(0)

    def parity(self,n):
        aux=self.system['auxiliary'];ds=self.system['domains']
        if n in aux:return aux[n]['open']
        charts=self.prepare(n);closed=charts[0]['closed_rank_parity']
        need(all(c['closed_rank_parity']==closed for c in charts),'Native charts disagree on shared rank parity')
        k=n+'/cell-half';p=n+'/cell-open'
        need(k not in ds and p not in ds,'Native parity identity collision')
        lo,hi=ds[n];ds[k]=[(lo-closed+1)//2,(hi-closed+1)//2]
        ds[p]=[(closed-lo)%2]*2 if lo==hi else [0,1]
        aux[n]=dict(half=k,open=p,closed_parity=closed)
        self.equal([(n,1),(k,-2),(p,1)],-closed);return p

    def store(self,step):
        left,right=step['left'],step['right'];a,b=map(self.operand,(left,right));kind=step['kind']
        if kind=='add':value=self.combine(a,b)
        elif kind in ('mul','fma'):
            value=self.product(left,right)
            if kind=='fma':value=self.combine(value,self.operand(step['third']))
        else:
            need(kind=='div','Unadmitted native store')
            if not b[0]:need(b[1]>0,'Actual native divisor must be positive');value=self.scale(a,1/b[1])
            else:
                r=self.system['domains'][right['variable']][0]
                need(Q(rounding.finite_rank(self.format,r)['value'])>0,'Varying native divisor must be uniformly positive')
                value=a
        y=step['output'];p=self.parity(y)
        for side in ('lower','upper'):
            edge=(self.product(dict(variable=y),right,left_side=side)
                  if kind=='div' and b[0] else self.word(y,side))
            cs,bias=self.combine(value,edge,-1) if side=='lower' else self.combine(edge,value,-1)
            # Clear the edge FIRST, then require integer E >= this same p.
            from math import lcm
            d=lcm(bias.denominator,*(v.denominator for v in cs.values()))
            row={n:int(d*v) for n,v in cs.items()};row[p]=row.get(p,0)-1
            self.row(row,int(d*bias))

    def response(self,x,y):
        charts=self.prepare(x);zero=rounding.format_spec(self.format)
        e,f=zero['exponent_bits'],zero['fraction_bits'];zero=((2**e-1)<<f)-1
        lo,hi=self.system['domains'][x]
        if hi<=zero:self.equal([(y,1)],-zero)
        elif lo>=zero:self.equal([(y,1),(x,-1)])
        else:
            bank=self.system['chart_words'][x];terms=[(y,1)]
            for c,b,z in zip(charts,bank['choices'],bank['parts'],strict=True):
                if c['lower_rank']>zero:terms.extend([(z,-1),(b,zero-c['lower_rank'])])
                else:need(c['upper_rank']<=zero,'Native chart crosses the zero response boundary')
            self.equal(terms,-zero)


def joint_chart_assignment(system,assignment):
    """Extend an actual common rank record; no free chart/parity nomination."""
    result=dict(assignment)
    for n,s in system['chart_words'].items():
        r=assignment[n];chosen=0
        for b,z,(lo,hi) in zip(s['choices'],s['parts'],s['intervals'],strict=True):
            hit=int(lo<=r<=hi);chosen+=hit;result[b]=hit;result[z]=hit*(r-lo)
        need(chosen==1,'Native rank is outside the complete admitted chart union')
    for n,s in system['auxiliary'].items():
        r=assignment[n];p=(s['closed_parity']-r)%2
        result[s['open']]=p;result[s['half']]=(r-s['closed_parity']+p)//2
    for n,s in system.get('lattice_words',{}).items():
        r=assignment[s['word']];c=rounding.chart_cell(s['format'],rounding.rank_chart(s['format'],r,r),r)
        v=s['scale']*Q(c[s['side']]);need(v.denominator==1,'Native lattice correspondence failed')
        result[n]=int(v)
    if system.get('rank_products'):result=integer_cell_assignment(system,result)
    return result


def native_relation_datasheet(relation):
    """A conditional exact relation, distinct from the older one-sided support."""
    from ..recovered import datasheet as D
    from .topology_recovery_graph import digest
    certs=[D.ref_lean('row-law',['AtlasMechanics.Recovered.OrderedRoundingImage.'+n for n in
        ('product_cell_trace_iff','product_cell_contact_identity')],
        '17bc2fcc37b1921eedccd42f6a476acf17f467c3','proofs/lean/AtlasKernel/Consumer/NativeRegion.lean',
        '4f7a7489fc48734933cddf424b92a87f8858047b4801699d9208128b2de7c889','iff',
        role='Two-way ordered product record law under admitted exact finite cell correspondence; add-only and fixed-division factors use the owned primitive cell directly.'),
        D.ref_record('source',relation['id'],digest(relation),'Exact source addresses, coefficients, order and complete store expansion')]
    return D.issue(D.entry(name=relation['id'],kind='exact-native-record-relation',grain='functional',
        partition='One complete ordered source write and its shared numerical inlets',
        subject={k:relation[k] for k in ('source','node','address','source_clock')},
        source=dict(domain='Finite numerical inputs and intermediate stores admitted by the exact cell predicates',semantics=relation['arithmetic_premise']),
        admission=dict(grade='iff',statement='Conjoin every exact store cell on the SAME input/product/prefix variables; preserve integer rank domains and returned parity.',
            certificates=['row-law','source'],refusal_meaning='A failed joint predicate excludes that conditional numerical record; unsupported chart/interface is a method refusal.'),
        observable_state=[dict(consumer_class='joint source feasibility and complete signed contact composition',consumer_kind='interface',
            required_state='Actual shared inlet words, ordered products and prefixes, output words and all declared cell domains.',
            grade='exact',certificates=['row-law','source'])],
        update_law=dict(kind='exact-relational-expansion',statement='P=RN(w*x), Y=RN(S+P); each Y is the next actual S. Complete contacts telescope without independent error choices.',
            expansion=relation,rank_charts='native_preimages.rank_cells',compiled='ordered_native_return.row_cell_constraints'),
        future_contract=dict(statement='The enclosing source still carries every co-observation, first refusal and successor. This numerical row relation alone licenses no state quotient.',
            scope='Successful finite conditional row; signed-zero bits and full original reachability are separate'),
        premises=[dict(id='source-wiring',status='discharged',statement='Public interface derives this expansion from the authenticated complete source and stored coefficients'),
            dict(id='primitive-correspondence',status='carried',statement='Declared separate RNE binary32 stores, finite admission and the owned exact numerical cell decoder'),
            dict(id='branch-domain',status='carried',statement='Every variable has an admitted integer rank chart; full coverage requires every relevant chart branch'),
            dict(id='original-feasibility',status='open',statement='Conjoin all upstream writers and other rows; no independent inlet, prefix or parity reachability'),
            dict(id='consumer-and-future',status='carried',statement='All signed output competitors/ties, both values, other nonlinear/native terms and actual continuations remain obligations of the complete program')],
        certificates=certs,arithmetic=dict(semantics='Exact rational cell inequalities on integer native ranks; numerical signed-zero quotient, no opaque elementary-function replacement'),
        nonclaims=['No feasibility search, attained source optimum, new decision family, bitwise replacement, or future guarantee follows from format validation.'],
        provenance=dict(producer='native_row_relation',owner='atlas_tools.construct.ordered_native_return',date='2026-11-06')))


def increment_cell_preimage(weight, lower, upper, exponent, kind, index):
    """One symbolic increment cell, inverted exactly to its shared input.

    The integer index names a mathematical threshold, not an example or a
    table entry. This is the same inverse rule used by complete acquisition.
    """
    need(type(lower)is int and type(upper)is int and 0<=lower<=upper<=TOP,'Finite native input interval required')
    need(type(exponent)is int and -149<=exponent<=104,'Binary32 grid exponent required')
    need(kind in ('half','strict') and type(index)is int,'A strict cell or half threshold and integer index are required')
    w=np.float32(weight);need(np.isfinite(w) and Q(float(w))==Q(float(weight)),'Exactly stored finite learned weight required')
    h=rounding.power2(exponent)
    if kind=='half':
        value=h*(Q(index)+Q(1,2));pl=first_word(value,True);ph=TOP-first_word(-value,True)
        increments=[h*(index+index%2),h*(index+(index+1)%2)]
    else:
        pl=first_word(h*(Q(index)-Q(1,2)),False);ph=TOP-first_word(-h*(Q(index)+Q(1,2)),False)
        increments=[h*index,h*index]
    lo,hi=product_preimage(float(w),pl,ph)
    return dict(lower=max(lower,lo),upper=min(upper,hi),kind=kind,index=index,
        increments=[str(v) for v in increments],product_ranks=[pl,ph])


def increment_cell_at(weight, lower, upper, exponent, input_rank):
    """Nominate one branch, then replay its complete exact preimage."""
    need(type(input_rank)is int and lower<=input_rank<=upper,'Input outside admitted native interval')
    w=np.float32(weight);x=at(input_rank)
    with np.errstate(over='ignore',invalid='ignore'):p=np.multiply(w,x,dtype='f4')
    need(np.isfinite(p),'Nonfinite product outside the admitted increment interface')
    prec=Q(float(w))*Q(float(x));cell=rounding.cell('binary32',int(p.view('u4')))
    need(rounding.contains(cell,prec),'Product nomination failed exact RNE replay')
    u=Q(float(p))/rounding.power2(exponent);k=u.numerator//u.denominator
    half=u-k==Q(1,2);v=u+Q(1,2)
    a=increment_cell_preimage(weight,lower,upper,exponent,'half' if half else 'strict',k if half else v.numerator//v.denominator)
    need(a['lower']<=input_rank<=a['upper'],'Nominated increment failed exact input preimage')
    return a


def increment_preimage_partition(weight, lower, upper, exponent):
    """Eliminate the stored product, keeping BOTH actual prefix parities.

    Jump over complete product-preimage intervals; no native word scan. The
    caller must bind the output grid and prefix alignment using the owned
    aligned_variable_increment law. This function does not assume independent
    reachability of the two parities or its input carrier.
    """
    need(type(lower)is int and type(upper)is int and 0<=lower<=upper<=TOP,'Finite native input interval required')
    need(type(exponent)is int and -149<=exponent<=104,'Binary32 grid exponent required')
    w=np.float32(weight);atoms=[];current=lower
    while current<=upper:
        a=increment_cell_at(weight,lower,upper,exponent,current)
        a['lower']=current;atoms.append(a);current=a['upper']+1
    return dict(weight=str(Q(float(w))),lower=lower,upper=upper,exponent=exponent,atoms=atoms,
        native_words=upper-lower+1,enumerated_words=0,product_nominations=len(atoms),
        law='NativeSwitchPartition.aligned_variable_increment; exact product_preimage',
        premise='Actual output grid and aligned prefix; retain actual prefix parity at half cells',
        source_attainment=False)


def collective_increment_program(terms, lower, upper):
    """Exact piecewise affine contact field in ONE input and actual parities.

    Each term needs a unique source-prefix identity, complete signed coefficient,
    stored weight, grid exponent and proved parity domain. Other contributions
    are the enclosing consumer's responsibility. The supplied domains are not
    asserted jointly attainable by the original source.
    """
    from .topology_recovery_graph import digest
    need(type(terms)is list and terms and len({t['prefix'] for t in terms})==len(terms),
         'Distinct actual prefix identities and a nonempty shared field required')
    parts=[];events={};slope=Q(0)
    for i,t in enumerate(terms):
        need(set(t)=={'prefix','weight','coefficient','exponent','parities'},'Complete shared native field term required')
        need(t['parities'] in ([0],[1],[0,1]),'Actual proved prefix parity image required')
        q=rounding.number(t['coefficient']);need(q!=0,'Zero consumer terms remain outside this scalar field')
        part=increment_preimage_partition(t['weight'],lower,upper,t['exponent']);parts.append(part)
        slope-=q*Q(part['weight'])
        for a in part['atoms']:events.setdefault(a['lower'],[]).append((i,a))
    active={};atoms=[];bounds=sorted(set(events)|{upper+1});best=None
    for lo,after in zip(bounds,bounds[1:]):
        for i,a in events[lo]:active[i]=a
        need(len(active)==len(terms),'Incomplete shared increment overlay')
        constant=Q(0);parity={}
        for i,t in enumerate(terms):
            q=rounding.number(t['coefficient']);v0,v1=map(Q,active[i]['increments']);delta=q*(v1-v0)
            constant+=q*v0
            if len(t['parities'])==1:constant+=delta*t['parities'][0]
            elif delta:parity[t['prefix']]=str(delta)
        # This is an exact minimum on the explicitly relaxed parity product,
        # not an attained source extremum. The input stays common to ALL terms.
        price=constant+sum((min(Q(0),Q(v)) for v in parity.values()),Q(0))
        endpoints=[Q(float(at(r))) for r in (lo,after-1)]
        support=price+min(slope*x for x in endpoints)
        atoms.append(dict(lower=lo,upper=after-1,constant=str(constant),parity_coefficients=parity,
            lower_support=str(support)))
        best=support if best is None else min(best,support)
    result=dict(law='collective-native-increment-elimination/v1',terms=terms,lower=lower,upper=upper,
        input_slope=str(slope),atoms=atoms,product_partitions=parts,lower_support=str(best),
        complete_native_words=upper-lower+1,enumerated_words=0,
        product_nominations=sum(p['product_nominations'] for p in parts),
        exact_functional_law='A+B*x+sum C_i*epsilon_i; epsilon_i is the actual source-prefix parity',
        support_grade='Exact support on the explicit independent parity carrier; only a lower bound for jointly reachable source prefixes',
        source_attainment=False)
    result['id']='native-increment-program-'+digest(result);return result


def collective_increment_recipe(terms,lower,upper):
    """The parametric functional law; no enumerated table is required to use it."""
    from .topology_recovery_graph import digest
    need(type(terms)is list and terms and len({t['prefix'] for t in terms})==len(terms),'Unique source prefixes required')
    need(type(lower)is int and type(upper)is int and 0<=lower<=upper<=TOP,'Finite common input carrier required')
    slope=Q(0)
    for t in terms:
        need(set(t)=={'prefix','weight','coefficient','exponent','parities'},'Complete source-bound native term required')
        need(t['parities'] in ([0],[1],[0,1]),'Actual prefix parity domain required')
        w=np.float32(t['weight']);need(np.isfinite(w) and Q(float(w))==Q(float(t['weight'])),'Stored finite coefficient required')
        need(type(t['exponent'])is int and -149<=t['exponent']<=104,'Native grid exponent required')
        slope-=rounding.number(t['coefficient'])*Q(float(w))
    result=dict(law='collective-native-increment-elimination/v1',representation='parametric exact preimages',
        terms=terms,lower=lower,upper=upper,input_slope=str(slope),complete_native_words=upper-lower+1,
        cell_rule='increment_cell_preimage: strict (h*(c-1/2),h*(c+1/2)); half h*(k+1/2), retaining prefix parity',
        exact_functional_law='A+B*x+sum C_i*epsilon_i; epsilon_i is the actual source-prefix parity',
        support_grade='No independent-parity optimization is used by this executable conditional recipe',source_attainment=False)
    result['id']='native-increment-recipe-'+digest(result);return result


def increment_regime(program, choices):
    """Intersect chosen product/increment cells on the SAME source input.

    Empty intersection excludes the conjunction for every original admitted
    by the enclosing grid/source contract. Nonempty intersection is only a
    conditional input interval: it says nothing about upstream reachability
    or the joint attainability of the actual ordered prefix parities.
    """
    need(program.get('law')=='collective-native-increment-elimination/v1','Exact conditional increment program required')
    need(type(choices)is list,'Regime choices must be a list; empty means the complete conditional carrier')
    seen=set();lo=program['lower'];hi=program['upper'];limits=[]
    for request in choices:
        need(type(request)is dict and set(request)=={'term','kind','index'},'A regime choice names a source term and an increment threshold')
        i=request['term']
        need(type(i)is int and 0<=i<len(program['terms']) and i not in seen,'Distinct admitted source terms required')
        seen.add(i);t=program['terms'][i]
        a=increment_cell_preimage(t['weight'],program['lower'],program['upper'],t['exponent'],request['kind'],request['index'])
        lo=max(lo,a['lower']);hi=min(hi,a['upper'])
        limits.append(dict(term=i,kind=a['kind'],index=a['index'],prefix=t['prefix'],lower=a['lower'],upper=a['upper']))
    excluded=lo>hi
    result=dict(outcome='excluded' if excluded else 'unresolved',choices=choices,
        common_input_interval=None if excluded else [lo,hi],common_input_bounds=[lo,hi],
        local_constraints=limits,reason='Incompatible preimages of the SAME stored source input' if excluded else
        'Local increments share an input interval; upstream records and actual ordered prefixes are not yet jointly admitted',
        original_witness=None,remaining=[] if excluded else ['upstream source equations','actual prefix/grid/parity relationships','complete consumers and source continuation'],
        scope='Conditional original-source exclusion under the enclosing source/range contract; nonempty local preimages do not prove original feasibility')
    if excluded:
        result['separating_constraints']=[max(limits,key=lambda t:t['lower']),min(limits,key=lambda t:t['upper'])]
    return result


def read_increment_program(program, input_rank, parities):
    """Evaluate the exact conditional law, not the relaxed parity support."""
    need(type(input_rank)is int and program['lower']<=input_rank<=program['upper'],'Input outside conditional program')
    need(type(parities)is dict and set(parities)=={t['prefix'] for t in program['terms']},'Every actual prefix parity is required')
    for t in program['terms']:
        need(type(parities[t['prefix']])is int and parities[t['prefix']] in t['parities'],'Prefix parity is outside its admitted source image')
    if program.get('representation')=='parametric exact preimages':
        lo=program['lower'];hi=program['upper'];constant=Q(0);parity={};choices=[]
        for i,t in enumerate(program['terms']):
            z=increment_cell_at(t['weight'],program['lower'],program['upper'],t['exponent'],input_rank)
            lo=max(lo,z['lower']);hi=min(hi,z['upper']);q=rounding.number(t['coefficient']);v0,v1=map(Q,z['increments'])
            constant+=q*v0;delta=q*(v1-v0)
            if len(t['parities'])==1:constant+=delta*t['parities'][0]
            elif delta:parity[t['prefix']]=str(delta)
            choices.append(dict(term=i,kind=z['kind'],index=z['index']))
        a=dict(lower=lo,upper=hi,constant=str(constant),parity_coefficients=parity)
    else:
        a=next(a for a in program['atoms'] if a['lower']<=input_rank<=a['upper']);choices=None
    response=Q(a['constant'])+sum((Q(v)*parities[k] for k,v in a['parity_coefficients'].items()),Q(0))
    contact=response+Q(program['input_slope'])*Q(float(at(input_rank)))
    return dict(increment_read=str(response),combined_contact=str(contact),atom=[a['lower'],a['upper']],
        active_parity_dependencies=list(a['parity_coefficients']),choices=choices,
        original_witness=False,scope='Exact conditional scalar read; the supplied input/parities must still come from one admitted original')


def apply_increment_term(term, partition, input_value, prefix):
    """Execute the recovered increment in its original ordered source slot.

    Admission uses the stored input, actual prefix, and proved native grid.
    The return equals the original two-store numerical return. Outside this
    interface the enclosing source must keep its original operations/guards.
    No product is evaluated here: its exact preimage selected the increment.
    """
    need(partition['weight']==str(Q(float(term['weight']))) and partition['exponent']==term['exponent'],
         'Native increment partition lost its learned coefficient or output grid')
    x=np.float32(input_value);s=np.float32(prefix)
    need(np.isfinite(x) and np.isfinite(s) and float(x)==float(input_value) and float(s)==float(prefix),
         'Exactly stored finite input and actual prefix required')
    r=rank_of(x);need(partition['lower']<=r<=partition['upper'],'Input outside exact product preimage partition')
    h=rounding.power2(term['exponent']);units=Q(float(s))/h
    need(units.denominator==1,'Actual prefix is not aligned on the admitted output grid')
    parity=units.numerator%2;need(parity in term['parities'],'Actual prefix parity outside source admission')
    atom=increment_cell_at(term['weight'],partition['lower'],partition['upper'],term['exponent'],r) if 'atoms' not in partition else next(a for a in partition['atoms'] if a['lower']<=r<=a['upper'])
    v=Q(atom['increments'][parity]);target=Q(float(s))+v
    with np.errstate(over='ignore'):y=np.float32(float(target))
    need(np.isfinite(y) and Q(float(y))==target,'Increment return is not exactly stored on the admitted grid')
    # The source grid proof includes both neighbouring return cells. Recheck
    # its concrete premises before executing the exact conditional replacement.
    cell=rounding.cell('binary32',int(y.view('u4')))
    need(Q(cell['lower'])==target-h/2 and Q(cell['upper'])==target+h/2,
         'Returned word does not have the admitted uniform native cell')
    need(atom['kind']!='half' or (target/h).numerator%2==0,'Half-cell return lost the native even tie')
    return y


def increment_component_datasheet(component):
    """Carry the conditional vector replacement separately from scalar support."""
    from ..recovered import datasheet as D
    from .topology_recovery_graph import digest
    binding=component['binding'];program=binding['program']
    # Issuing commit and exact formal bytes are pinned during publication.
    pin=component['formal']
    certs=[D.ref_lean('increment-law',['AtlasMechanics.Recovered.NativeSwitchPartition.'+n for n in
        ('aligned_variable_increment','aligned_next_parity','common_input_parity_field','common_input_increment_read',
         'increment_boundary_relation','silent_written_state')],
        pin['commit'],pin['path'],pin['sha256'],'iff',
        role='Conditional exact increment and signed aggregate under source grid/alignment/RNE premises; not a theorem that all parity tuples are reachable.'),
        D.ref_record('source',component['id'],digest(component),'Source-bound common input, signed reader, complete cell partition and enclosing obligations')]
    return D.issue(D.entry(name=component['id'],kind='collective-native-increment',grain='functional',
        partition='Shared-source product preimages, native ordered increments, and their complete signed aggregate',
        subject=dict(source=component['source'],writer=binding['context']['node'],input=binding['input_coordinate'],
                     enclosing_comparison=component['enclosing']['comparison']),
        source=dict(domain=component['original_guard'],semantics='Original native numerical domain and fixed other inlets; complete guarded source retained'),
        admission=dict(grade='sufficient',statement='Carried source ranges establish output grids and prefix alignment. Exact preimages partition the common input; actual prefix parity remains a source record.',
            certificates=['increment-law','source'],refusal_meaning='Outside this conditional component use the unchanged source; nonempty local cells do not establish original reachability.'),
        observable_state=[dict(consumer_class='complete signed comparison',consumer_kind='value',grade='exact',certificates=['increment-law','source'],
            required_state='Common input cell and the actual nonzero parity dependencies; numerical input also required for the combined contact account.'),
            dict(consumer_class='complete source writer and its successors',consumer_kind='interface',grade='exact',certificates=['increment-law','source'],
            required_state='Actual ordered prefixes, common input, all other row operands/stores, source clock and original guards. No source state is discarded.')],
        update_law=dict(kind='conditional-native-vector-replacement',statement='Each selected store returns Y=S+v_cell(parity(S/h)). The signed increment is A+sum C_i*epsilon_i; its contact is that value minus the SAME learned linear product read.',
            expansion=dict(component=component['id'],action='native-regime-expand',
                common_input=binding['input_coordinate'],
                rows=sorted({t['output_index'] for t in binding['terms']}),
                source_rows='originals/native-relation: same source, writer and row address'),
            execute='ordered_native_return.apply_increment_term',
            query='joint_correction_support.increment_component_query',
            support=program['support_grade']),
        future_contract=dict(statement='Exact conditional returns preserve the enclosing row, every other consumer and the unchanged successor under complete context. The component does not replace that context by its scalar read.',
            scope='Native source-clock composition; no new smaller-state, full-domain or external history warranty'),
        premises=[dict(id='source-incidence',status='discharged',statement='Every selected term has the same source input, its own actual prefix, learned weight and complete signed coefficient'),
            dict(id='grid-and-original-range',status='carried',statement='Existing uniform source enclosures and native operation-order assumptions establish the grid contracts'),
            dict(id='preimage-and-parity',status='discharged',statement='Exact finite RNE preimages preserve the common input and both actual tie parities; disjoint interval constraints exclude all originals in scope'),
            dict(id='joint-original-feasibility',status='open',statement='Surviving local combinations require all actual upstream and prefix equations; an authenticated original witnesses only its own combination'),
            dict(id='protected-future',status='carried',statement='Retain all1857 rivals/ties, both value observations, all other outputs, first refusal and actual complete updates')],
        certificates=certs,arithmetic=dict(semantics='Exact rational identities and native word preimages. Conditional finite binary32 return equality; independent parity support is explicitly relaxed.'),
        nonclaims=['No new constant-winner box, complete atlas, global feasibility solver or scalar-state quotient.',
            'A conditional parity distinction is not an authenticated original separating pair.'],
        provenance=dict(producer='source_increment_program',owner='atlas_tools.construct.ordered_native_return',date='2026-11-06')))


def rank_of(x):
    return int(rank(np.asarray([x], dtype='f4'))[0])


def at(i):
    return word([i])[0]


@lru_cache(maxsize=32768)
def edge(i, upper):
    """Exact precursor boundary and ties-to-even grade of one stored numerical word."""
    value = np.asarray([at(i)], dtype='f4')
    row = rounding.cell('binary32', int(value.view('u4')[0]))
    side = 'upper' if upper else 'lower'
    return Q(row[side]), row[side+'_closed']


@lru_cache(maxsize=65536)
def first_word(q, closed):
    """Use the instrument's exact search of the finite native input carrier."""
    candidate=rounding.least_native('binary32',q,strict=not closed)['candidate']
    return TOP+1 if candidate is None else candidate['rank']


def pull_upper(cap, addend):
    if cap == -1:return -1
    q, closed = edge(cap, True)
    return TOP-first_word(-(q-Q(float(addend))), closed)


def ceiling(output_rank, suffix):
    """Largest finite accumulator returning at most the specified numerical response."""
    if output_rank < MAXMAG:return -1
    bound = output_rank
    for term in reversed(suffix):
        bound = pull_upper(bound, term)
    return bound


@lru_cache(maxsize=65536)
def product_preimage(factor, low, high):
    """Exact finite numerical inputs whose one RNE product lies in [low,high].

Bounds are stored-product ranks. Signed zero is a single numerical word.
Both product finiteness and open/closed ties are retained; no source preimage
or independently variable factor is asserted.
"""
    if low>high or high<0 or low>TOP:return (1,0)
    low=max(0,low);high=min(TOP,high);p=Q(float(factor))
    if p==0:return (0,TOP) if low<=MAXMAG<=high else (1,0)
    l,lc=edge(low,False);h,hc=edge(high,True)
    if p<0:l,h,lc,hc=h/p,l/p,hc,lc
    else:l,h=l/p,h/p
    return first_word(l,lc),TOP-first_word(-h,hc)


@lru_cache(maxsize=65536)
def add_preimage(addend, low, high):
    """Finite numerical inputs mapping into a stored-word interval by one add."""
    if low>high or high<0 or low>TOP:return (1,0)
    low=max(0,low);high=min(TOP,high)
    # Retraction on a native numerical word, with zero signs quotiented.
    if float(addend)==0:return (low,high)
    return TOP-pull_upper(TOP-low,-float(addend)),pull_upper(high,float(addend))


@lru_cache(maxsize=32768)
def quotient_preimage(divisor, low, high):
    """Invert RN(x/d) for a positive STORED divisor, without a rounded reciprocal."""
    d=Q(float(divisor));need(d>0,'A positive stored normalization divisor is required')
    if low>high or high<0 or low>TOP:return (1,0)
    low=max(0,low);high=min(TOP,high)
    l,lc=edge(low,False);h,hc=edge(high,True)
    return first_word(l*d,lc),TOP-first_word(-h*d,hc)


def native_return_exclusion(graph,node,address,target):
    """Source-bound empty preimage of a complete returned native word.

    This fact can be independent of every upstream range: no finite prefix
    can produce the requested word at the actual fixed final store. It remains
    a successful-source exclusion, not a changed execution or future quotient.
    """
    from .topology_recovery_graph import digest
    need(type(target)is int and 0<=target<=TOP,'Finite native requested return required')
    r=native_row_relation(graph,node,address);s=r['stores'][-1]
    if s['kind']=='add':inverse=add_preimage
    elif s['kind']=='mul':inverse=product_preimage
    elif s['kind']=='div':inverse=quotient_preimage
    else:return None
    if 'constant' not in s['right'] or 'variable' not in s['left']:return None
    q=Q(s['right']['constant']);fixed=float(q)
    if Q(fixed)!=q or not np.isfinite(np.float32(fixed)) or Q(float(np.float32(fixed)))!=q:return None
    if s['kind']=='div' and fixed<=0:return None
    a,b=inverse(fixed,target,target)
    if a<=b:return None
    result=dict(law=STORE_EXCLUSION_LAW,status='excluded-component-condition',source=r['source'],
        input_guard={},forbidden_return={r['output']:target},row=r,
        certificate=dict(store=len(r['stores'])-1,inverse= inverse.__name__,preimage=[a,b]),
        arithmetic=r['arithmetic_premise'],
        scope='No successful complete source can return this word: its actual final fixed native store has no finite prefix preimage. No original range restriction or independent error is used.',
        source_attainment=False,new_future_warranty=False)
    result['id']='native-store-exclusion-'+digest(result);return result


def prepared_row_preimages(weights, products, prefixes, target, terms=None):
    """Exact one-occurrence preimages, whether or not the anchor meets target.

Other products keep their actual values. The result is a collection of
conditional fibers, NOT an independently variable product of intervals.
The caller retains original addresses and handles any final bias beforehand.
"""
    need(len(weights)==len(products) and len(prefixes)==len(products)+1,
         'Complete aligned source weights, actual products and prefix states required')
    chosen=set(range(len(products))) if terms is None else set(terms)
    need(all(type(j)is int and 0<=j<len(products) for j in chosen),'Invalid original row term')
    low,high=target;result=[None]*len(products)
    for j in reversed(range(len(products))):
        if j in chosen:
            a,b=add_preimage(float(prefixes[j]),low,high)
            result[j]=product_preimage(float(weights[j]),a,b)
        low,high=add_preimage(float(products[j]),low,high)
    return result, (low, high)


def prepared_row_fibers(weights, products, prefixes, target, terms=None):
    """The constancy interface additionally requires the anchor in its target."""
    result, (low, high)=prepared_row_preimages(weights,products,prefixes,target,terms)
    need(low<=rank_of(prefixes[0])<=high,'The prepared source prefix does not attain its target')
    return result


def prepared_coordinate_interval(weight,prefix,suffix,target):
    """One variable product between its actual fixed prefix and suffix.

No current value or successful anchor for that variable is used. The caller
binds finite fixed operands and the source's ordered stores.
"""
    low,high=target
    for term in reversed(suffix):low,high=add_preimage(float(term),low,high)
    low,high=add_preimage(float(prefix),low,high)
    return product_preimage(float(weight),low,high)


def response_gain_preimage(prior, proposal, offset, lower, upper):
    """Exact numerical-return inverse of RN(x+RN(RN(p*g)+b)), then ReLU.

    x,p,b are ONE fixed source context. Numerical rank intervals preserve the
    complete response rather than only its sign. Every named store is finite;
    the caller must retain the controller equations and original realization.
    """
    need(all(np.isfinite(v) and float(np.float32(v))==float(v)
             for v in (prior,proposal,offset)), 'Exactly stored finite source context required')
    need(type(lower)is int and type(upper)is int and
         0<=lower<=upper<=TOP,'Ordered finite response rank interval required')
    if upper<MAXMAG:return (1,0)
    low=0 if lower<=MAXMAG else lower
    high=upper
    low,high=add_preimage(float(prior),low,high)
    low,high=add_preimage(float(offset),low,high)
    return product_preimage(float(proposal),low,high)


def gain_site(prior, proposal, offset):
    """Pull a complete ordered product/add/add/response back to its gain.

The three supplied words are fixed at this conditional boundary. Their
source assignment is retained by the caller. Intersecting these intervals
across sites keeps ONE common gain, including finite intermediate stores.
"""
    x,b=float(prior),float(offset)
    upper=min(TOP,pull_upper(TOP,b),pull_upper(pull_upper(TOP,x),b))
    lower=max(0,TOP-pull_upper(TOP,-b),TOP-pull_upper(pull_upper(TOP,-x),-b))
    cap=ceiling(MAXMAG,(b,x))
    return dict(finite=product_preimage(proposal,lower,upper),
                inactive=product_preimage(proposal,lower,min(upper,cap)),
                active=product_preimage(proposal,max(lower,cap+1),upper),
                product_domain=(lower,upper),nonpositive_product_cut=cap)


def accumulation(values, start=np.float32(0)):
    value = np.float32(start)
    for term in values:
        value = np.add(value, term, dtype='f4')
    return value


def signed_suffix_interval(suffix, lower, upper):
    """Exact finite predecessor interval for an unrectified ordered sum.

    The whole suffix, every native addition and both overflow boundaries stay
    in this preimage. Signed zero is one numerical word. Unlike ceiling/read,
    this function admits negative targets and has no terminal rectifier.
    """
    need(type(lower) is int and type(upper) is int, 'Native target ranks must be integers')
    terms=np.asarray(suffix,dtype='f4')
    need(terms.ndim==1 and np.isfinite(terms).all() and np.array_equal(terms,np.asarray(suffix)),
         'A complete finite exactly stored binary32 suffix is required')
    lo,hi=max(0,lower),min(TOP,upper)
    if lo>hi:return (1,0)
    for term in reversed(terms):
        lo,hi=add_preimage(float(term),lo,hi)
        lo,hi=max(0,lo),min(TOP,hi)
        if lo>hi:return (1,0)
    return lo,hi


def paired_suffix_condition(left, right, left_suffix, right_suffix, *, strict):
    """An exact signed comparison cut on two SAME-source prepared rows.

    The numerical law accepts arbitrary prepared operands; source custody,
    common assignments and actual-prefix construction belong to its caller.
    It evaluates the right suffix and inverts the left, without executing the
    left suffix. All native contacts before the cut remain in each prefix.
    """
    need(type(strict) is bool,'Declare strict or non-strict tie ownership')
    prefixes=np.asarray([left,right],dtype='f4')
    need(np.isfinite(prefixes).all() and np.array_equal(prefixes,np.asarray([left,right])),
         'Exactly stored finite native prefixes required')
    tails=[]
    for supplied in (left_suffix,right_suffix):
        a=np.asarray(supplied,dtype='f4')
        need(a.ndim==1 and np.isfinite(a).all() and np.array_equal(a,np.asarray(supplied)),
             'Exactly stored finite source suffixes required')
        tails.append(a)
    other=prefixes[1]
    for term in tails[1]:
        with np.errstate(over='ignore',invalid='ignore'):other=np.add(other,term,dtype='f4')
        need(np.isfinite(other),'Right source suffix has a nonfinite return')
    finite=signed_suffix_interval(tails[0],0,TOP);prefix=rank_of(prefixes[0])
    need(finite[0]<=prefix<=finite[1],'Left source suffix has a nonfinite return')
    target=rank_of(other)+int(strict)
    cell=signed_suffix_interval(tails[0],target,TOP)
    return dict(holds=cell[0]<=prefix<=cell[1],strict=strict,
        prefix_rank=prefix,right_return_rank=rank_of(other),right_return=float(other),
        admissible_prefix=list(finite),comparison_prefix=list(cell),
        left_suffix=[float(v) for v in tails[0]],right_suffix=[float(v) for v in tails[1]],
        right_suffix_additions=len(tails[1]),left_suffix_executions=0,
        law='left suffix return > right return if strict, otherwise >=; exact inverse native cell on the same prepared left prefix',
        declaration='AtlasMechanics.Recovered.OrderedNativeReturn.shared_suffix_comparison',
        scope='Uniform conditional numerical-word comparison; source realizability and successor state are separate. Signed zero is numerically quotiented, not bitwise identified for other consumers.')


def source_readouts(graph):
    """Find signed ordered affine readouts from output incidence, without cases."""
    from . import spatial_program as S
    from .topology_recovery_graph import Source
    S.validate(graph);source=Source(graph);components=[];refusals=[]
    for port,root in source.outputs.items():
        at=root;views=[]
        while at in source.by and source.by[at]['kind'] in ('gather','reshape','slice'):
            n=source.by[at];need(len(n['inputs'])==1,'A source readout view lost its input')
            views.append(at);at=n['inputs'][0]
        node=source.by.get(at)
        if node is None or node['kind'] not in ('linear','conv2d'):
            refusals.append(dict(output=port,reason='This observer requires its separate nonlinear or roster law.'));continue
        addresses=np.arange(int(np.prod(node['shape'])),dtype='i8').reshape(node['shape'])
        for key in reversed(views):
            v=source.by[key];kind=v['kind']
            if kind=='gather':addresses=addresses.ravel()[v['attrs']['indices']]
            elif kind=='slice':addresses=addresses.ravel()[v['attrs']['start']:v['attrs']['start']+v['attrs']['length']]
            addresses=addresses.reshape(v['shape'])
        proof=dict(output_port=port,addresses=addresses.ravel().tolist(),views=list(reversed(views)),
            accumulation='Separately rounded binary32 products, sequential input-channel/kernel additions, then the declared bias. No reassociation or FMA.',
            boundary='Before the final input channel for convolution, or final input coordinate for a vector row. This is a source-layout boundary, not an outcome-selected split.',
            law='Compare the two actual source prefixes by an exact inverse suffix interval. Both prefixes, all suffix products and learned biases are functions of one original.',
            declarations=['AtlasMechanics.Recovered.OrderedNativeReturn.shared_suffix_comparison',
                          'AtlasMechanics.Recovered.OrderedNativeReturn.pullback_suffix'],
            arithmetic='Exact RNE numerical-word inverse; finite predecessor intervals preserve overflow refusal. Signed zero is quotiented only for ordered comparison.',
            applicability='Complete admitted SAME-source preparation, exact learned rows and original source schedule. Conditional prefix intervals are not independently reachable original regions.',
            observation='Strict/non-strict ordered comparison or declared native return interval. Complete numeric/probability/value outputs and actual successor writes retain their own source contracts.')
        components.append(source.component('signed-native-source-condition/v1',source.cone([root]),
            dict(output=root,producer=at,prepared=node['inputs'][0]),proof))
    return dict(source=source.identity,components=components,refusals=refusals,source_evaluations=0,
        scope='Source-bound conditional native comparison law; no complete original-domain atlas or reduced future-state claim.')


def source_rows(graph, prepared, output, indices, *, expanded=False):
    """Bind both native read rows to one authenticated preparation.

    This internal function is an account reader. Public callers authenticate
    the complete original/source run; retained-data callers keep their custody.
    Neither complete output value is read to construct the condition.
    """
    from . import spatial_program as S
    from .rectified_source_rows import patches
    from .topology_recovery_graph import Source
    source=Source(graph);bindings=source_readouts(graph)
    found=[c for c in bindings['components'] if c['proof']['output_port']==output]
    need(len(found)==1,'Choose a declared signed affine numerical output')
    c=found[0];n=source.by[c['roles']['producer']];ids=c['proof']['addresses']
    need(isinstance(indices,list) and len(indices)>0 and all(type(i)is int and 0<=i<len(ids) for i in indices)
         and len(set(indices))==len(indices),'Distinct declared output addresses required')
    need(type(expanded) is bool,'An explicit Boolean expansion flag is required')
    field=np.asarray(prepared[c['roles']['prepared']],dtype='f4')
    need(list(field.shape)==source.shape(c['roles']['prepared']) and np.isfinite(field).all()
         and np.array_equal(field,np.asarray(prepared[c['roles']['prepared']])),
         'Exactly stored finite shared source preparation required')
    pars=[S.array(source.parameters[k]).reshape(source.parameters[k]['shape']) for k in n['parameters']]
    books=[]
    for index in indices:
        address=ids[index];a=n['attrs']
        if n['kind']=='conv2d':
            channel,site=divmod(address,a['rows']*a['cols']);y,x=divmod(site,a['cols'])
            argument=next(v for pos,v in patches(field,n,pars[0]) if pos==(y,x))
            numbering=np.arange(1,field.size+1,dtype='i8').reshape(field.shape)
            original_addresses=next(v-1 for pos,v in patches(numbering,n,pars[0]) if pos==(y,x))
            weights=pars[0][channel].ravel();cut=len(weights)-a['kernel']**2
            bias=pars[1][channel] if len(pars)>1 else None
        else:
            row,channel=divmod(address,a['out']);argument=field.reshape(a['rows'],a['cols'])[row]
            original_addresses=np.arange(row*a['cols'],(row+1)*a['cols'],dtype='i8')
            weights=pars[0].reshape(a['out'],a['cols'])[channel];cut=len(weights)-1
            bias=pars[1].ravel()[channel]
        with np.errstate(over='ignore',invalid='ignore'):products=np.multiply(weights,argument,dtype='f4')
        need(np.isfinite(products).all(),'Nonfinite source readout product')
        prefix=accumulation(products[:cut]);need(np.isfinite(prefix),'Nonfinite source readout prefix')
        suffix=[*map(float,products[cut:]),*([float(bias)] if bias is not None else [])]
        book=dict(output_address=index,producer_address=address,shared_prepared=c['roles']['prepared'],
            learned_parameters=n['parameters'],prefix=float(prefix),prefix_products=cut,suffix=suffix,
            source_addresses=original_addresses.tolist(),products=S.stamp(products),
            full_product_extent=len(products),contacts='Every actual product and preceding sum store is retained; no independent error variable replaces the source prefix.')
        if expanded:book.update(weights=weights.tolist(),arguments=argument.tolist(),stored_products=products.tolist())
        books.append(book)
    return source,c,books,field


def source_comparisons(graph, prepared, output, pairs, *, strict, expanded=False):
    from . import spatial_program as S
    need(isinstance(pairs,list) and bool(pairs) and all(isinstance(p,list) and len(p)==2 and p[0]!=p[1] for p in pairs),
         'Complete distinct-address comparison pairs required')
    need(isinstance(strict,list) and len(strict)==len(pairs) and all(type(v) is bool for v in strict),
         'One Boolean tie requirement per comparison required')
    indices=list(dict.fromkeys(i for pair in pairs for i in pair))
    source,c,books,field=source_rows(graph,prepared,output,indices,expanded=expanded)
    by={b['output_address']:b for b in books};comparisons=[]
    for pair,tie in zip(pairs,strict,strict=True):
        left,right=[by[k] for k in pair]
        condition=paired_suffix_condition(left['prefix'],right['prefix'],left['suffix'],right['suffix'],strict=tie)
        comparisons.append(dict(pair=pair,condition=condition))
    return dict(source=source.identity,component=c['id'],output=output,comparisons=comparisons,rows=books,
        complete_output_values_used=False,prepared_identity=S.stamp(field),
        source_condition='Every prefix and suffix product is bound to the SAME prepared source and actual original. Conditional inverse intervals cannot be recombined independently.',
        reconstruction='Exact native-order conditions; source outputs are separate scoring/co-observations, never fitted threshold constants.',
        costs=dict(source_executions=0,products=sum(b['full_product_extent'] for b in books),
            prefix_additions=sum(b['prefix_products'] for b in books),
            right_suffix_additions=sum(v['condition']['right_suffix_additions'] for v in comparisons),left_suffix_executions=0),
        scope=c['proof']['observation'])


def source_comparison(graph, prepared, output, pair, *, strict, expanded=False):
    result=source_comparisons(graph,prepared,output,[pair],strict=[strict],expanded=expanded)
    condition=result.pop('comparisons')[0]
    return dict(result,**condition)


def source_return_condition(graph, prepared, output, address, lower, upper, *, expanded=False):
    from . import spatial_program as S
    target=np.asarray([lower,upper],dtype='f4')
    need(np.isfinite(target).all() and np.array_equal(target,np.asarray([lower,upper])) and target[0]<=target[1],
         'Ordered exactly stored finite native target endpoints required')
    source,c,books,field=source_rows(graph,prepared,output,[address],expanded=expanded)
    row=books[0];prefix=rank_of(row['prefix']);finite=signed_suffix_interval(row['suffix'],0,TOP)
    need(finite[0]<=prefix<=finite[1],'Source readout has a nonfinite return')
    ranks=[rank_of(v) for v in target];cell=signed_suffix_interval(row['suffix'],*ranks)
    return dict(source=source.identity,component=c['id'],output=output,address=address,
        target=[float(v) for v in target],target_ranks=ranks,condition=dict(holds=cell[0]<=prefix<=cell[1],
            prefix_rank=prefix,return_prefix=list(cell),admissible_prefix=list(finite)),rows=books,
        complete_output_values_used=False,prepared_identity=S.stamp(field),
        costs=dict(source_executions=0,products=row['full_product_extent'],prefix_additions=row['prefix_products'],suffix_executions=0),
        declaration='AtlasMechanics.Recovered.OrderedNativeReturn.pullback_suffix',
        scope='Exact conditional native return-interval predicate on the SAME source prefix/suffix. This does not establish original reachability of other prefix words, bitwise equality at signed zero, or future state equivalence.')


def source_selectors(graph):
    """Compose discovered native row conditions with their actual ordered consumer.

    The complete source cone is evidence, not a claim to replace each of its
    operations. Only the named selection node is replaced; numeric observers
    and first-nonfinite admission still consume their original source values.
    """
    from .topology_recovery_graph import Source
    source=Source(graph);readouts=source_readouts(graph);components=[];refusals=[]
    for node in graph['nodes']:
        if node['kind']!='ordered_argmax':continue
        scores,roster=node['inputs']
        choices=[c for c in readouts['components'] if c['roles']['output']==scores]
        if not choices:
            refusals.append(dict(node=node['id'],reason='The selector score input has no admitted declared signed numerical readout.'));continue
        # Several public names for the same wire have the same source binding.
        readout=choices[0];r=readout['roles']
        proof=dict(readout=readout['id'],output_port=readout['proof']['output_port'],
            replacement_nodes=[node['id']],execution_inputs=[r['prepared'],roster],
            declarations=readout['proof']['declarations']+[
                'AtlasMechanics.Recovered.ScoreOrderObservation.pairFirst',
                'AtlasMechanics.Recovered.ThresholdComponentDiscovery.ordered_roster_replacement',
                'AtlasMechanics.Recovered.ThresholdComponentDiscovery.feedback_lift',
                'AtlasMechanics.Recovered.ReachableWireMatch.on_carrier'],
            rule='First roster member initializes the incumbent; replace it exactly when the challenger prefix lies in the strict native suffix preimage. Keep the earlier member on a tie; empty roster returns -1.',
            derivation='The source-bound suffix theorem equates each update with pairFirst; feedback_lift substitutes every update in the complete fold. on_carrier carries the substitution through the actual finite source schedule.',
            source_assignment='Every row, prefix, suffix, learned bias and roster comes from ONE complete original assignment. Repeated addresses keep that assignment.',
            preservation='Identical numerical chosen index for every admitted roster, including ties and empty. Numeric scores, probability, value and subsequent state are separate preserved source observations.',
            applicability='Source-ordered finite binary32 readout with the declared first-roster selector; same runtime and complete original schedule. No source-independent prefix reachability is asserted.',
            expansion='Only replacement_nodes have a new execution owner. The remaining source cone is the exact retained dependency expansion, not a second execution owner.',
            future='All other numerical stores are unchanged. Future preparation is rebound from the actual carried state; no reduced-state or global termination theorem is introduced.')
        components.append(source.component('signed-native-roster-selection/v1',source.cone([node['id']]),
            dict(selector=node['id'],scores=scores,roster=roster,prepared=r['prepared'],producer=r['producer']),proof))
    return dict(source=source.identity,components=components,refusals=refusals,
        source_evaluations=0,scope='Uniform conditional complete roster substitution, not a full original-input atlas.')


def source_selection(graph, prepared, component, roster, *, expanded=False):
    """Select from complete source rows without reading their returned score bank."""
    from . import spatial_program as S
    from .topology_recovery_graph import Source
    source=Source(graph);source.authenticate(component)
    need(component in source_selectors(graph)['components'],'Unadmitted native selector binding')
    need(type(expanded) is bool,'An explicit Boolean expansion flag is required')
    roles=component['roles'];size=int(np.prod(source.shape(roles['scores'])))
    supplied=np.asarray(roster)
    need(list(supplied.shape)==source.shape(roles['roster']),'Complete declared roster shape required')
    menu=S.ordered(supplied,size);steps=[];books=[]
    if menu:
        _,_,books,field=source_rows(graph,prepared,component['proof']['output_port'],menu,expanded=expanded)
        by={b['output_address']:b for b in books};incumbent=menu[0]
        for challenger in menu[1:]:
            left,right=by[challenger],by[incumbent]
            condition=paired_suffix_condition(left['prefix'],right['prefix'],left['suffix'],right['suffix'],strict=True)
            prior=incumbent
            if condition['holds']:incumbent=challenger
            steps.append(dict(incumbent=prior,challenger=challenger,chosen=incumbent,condition=condition))
    else:
        incumbent=-1;field=np.asarray(prepared[roles['prepared']],dtype='f4')
    result=dict(component=component['id'],source=source.identity,chosen=incumbent,
        roster=menu,comparisons=steps,prepared_rows=len(books),prepared_identity=S.stamp(field),
        complete_output_values_used=False,replaced_nodes=component['proof']['replacement_nodes'],
        costs=dict(products=sum(b['full_product_extent'] for b in books),
            prefix_additions=sum(b['prefix_products'] for b in books),
            right_suffix_additions=sum(s['condition']['right_suffix_additions'] for s in steps),
            left_suffix_executions=0,original_selector_executions=0),
        contract=component['proof']['preservation'],future=component['proof']['future'])
    if expanded:result['rows']=books
    return np.asarray([incumbent],dtype='i4').reshape(source.shape(roles['selector'])),result


def source_probabilities(graph):
    """Join a source-declared probability observer to its recovered shared anchor."""
    from .topology_recovery_graph import Source
    source=Source(graph);selectors=source_selectors(graph)['components'];components=[];refusals=[]
    for node in graph['nodes']:
        if node['kind']!='ordered_probabilities':continue
        matches=[c for c in selectors if [c['roles']['scores'],c['roles']['roster']]==node['inputs']
                 and source.index[c['roles']['selector']]<source.index[node['id']]]
        if not matches:
            refusals.append(dict(node=node['id'],reason='No preceding admitted selector on the identical score bank and roster.'));continue
        child=matches[0];roles=dict(child['roles'],probability=node['id'])
        proof=dict(selector=child['id'],temperature=node['attrs']['temperature'],
            replacement_nodes=[roles['selector'],node['id']],
            declarations=child['proof']['declarations']+[
                'AtlasMechanics.Recovered.query_split',
                'AtlasMechanics.Recovered.ThreeWeightPolicy.finite_probability_contact',
                'AtlasMechanics.Recovered.ThreeWeightPolicy.finite_probability_transport'],
            law='The recovered first maximum anchors every native relative gap. Complete native exponential weights share one actual stored mass; final division contacts remain separate.',
            interface='Same source score bank, roster and proved preceding selector. Empty roster returns the all-zero field. Caller-supplied anchors are not public inputs.',
            arithmetic='Preserve binary32 subtraction, Python float temperature division, math.exp, Python built-in sum on the original roster order, and Python float final divisions. The actual sum implementation is part of the native runtime, not assumed to be a simple left fold.',
            nonfinite='Negative-infinite gaps/arguments and underflowed zero weights are explicit native branches. No finite real error is assigned to an infinite word.',
            identity='Z=sum_exact(e_i)+dZ; p_i=e_i/Z+dp_i; sum_exact(p_i)-1=-dZ/Z+sum_exact(dp_i). No native sum-one premise.',
            observation='Complete choice and probability field, with the original scores and raw/bounded value retained. Source-declared primitive recognition is credited separately from the derived shared-anchor composition.',
            source_assignment='All prepared rows, anchor, scores, eligibility, relative weights and mass use ONE original and its actual roster.',
            future='The complete source stores remain unchanged. Conditional local identities do not grant an external successor, free-field reachability or global source chart.')
        components.append(source.component('native-common-mass-observer/v1',source.cone([node['id'],roles['selector']]),roles,proof))
    return dict(source=source.identity,components=components,refusals=refusals,source_evaluations=0)


def probability_field(scores, menu, anchor, temperature):
    """Complete native mass field under the source-bound maximum premise.

    This internal account's caller proves the anchor. Public execution binds it
    to source_selection, never a supplied output or a second argmax pass.
    """
    import math,platform,sys
    from . import spatial_program as S
    values=np.asarray(scores,dtype='f4').ravel()
    need(np.isfinite(values).all() and np.array_equal(values,np.asarray(scores).ravel()),'Finite exactly stored source score bank required')
    need(isinstance(menu,list) and len(set(menu))==len(menu) and all(type(i)is int and 0<=i<len(values) for i in menu),'Complete ordered source roster required')
    need(type(anchor)is int and (anchor in menu if menu else anchor==-1),'Anchor must belong to the actual roster, or be its empty sentinel')
    need(type(temperature) in (int,float) and math.isfinite(temperature) and temperature>0,'Positive finite source temperature required')
    output=np.zeros(len(values),dtype='f8');rows=[];weights=[]
    def number(v):return float(v) if math.isfinite(float(v)) else 'negative-infinity' if v<0 else 'positive-infinity'
    for i in menu:
        with np.errstate(over='ignore',invalid='ignore'):gap=np.subtract(values[i],values[anchor],dtype='f4')
        argument=float(gap)/temperature;weight=math.exp(argument)
        need(math.isfinite(weight) and weight>=0,'Nonfinite source relative weight')
        weights.append(weight)
        rows.append(dict(index=i,gap=number(gap),argument=number(argument),weight=weight,
            exact_score_difference=str(Q(float(values[i]))-Q(float(values[anchor]))),
            gap_contact=str(Q(float(gap))-(Q(float(values[i]))-Q(float(values[anchor])))) if np.isfinite(gap) else None,
            argument_contact=str(Q(argument)-Q(float(gap))/Q(temperature)) if math.isfinite(argument) else None))
    # This is deliberately the source's built-in sum, including the pinned
    # interpreter's compensated implementation, NOT a newly written fold.
    mass=sum(weights)
    if menu:
        need(math.isfinite(mass) and mass>0,'Positive finite source common mass required')
        z=Q(mass);dz=z-sum(map(Q,weights),Q(0));contacts=[]
        for row,weight in zip(rows,weights,strict=True):
            value=weight/mass;output[row['index']]=value;contact=Q(value)-Q(weight)/z
            row.update(probability=value,division_contact=str(contact));contacts.append(contact)
        total=sum((Q(float(v)) for v in output),Q(0))-1
        account=dict(mass=mass,mass_contact=str(dz),division_contact_total=str(sum(contacts,Q(0))),
            exact_probability_total=str(total+1),unit_mass_discrepancy=str(total),
            identity_residual=str(total-(-dz/z+sum(contacts,Q(0)))))
        need(account['identity_residual']=='0','Complete common-mass identity failed')
    else:account=dict(mass=0.0,empty=True,exact_probability_total='0',identity='Empty source branch; no division by zero or unit-mass claim.')
    result=dict(anchor=anchor,roster=menu,rows=rows,normalization=account,size=len(values),
        scores=S.stamp(values),probabilities=S.stamp(output),
        runtime=dict(python=platform.python_version(),implementation=sys.implementation.name,
            sum='builtins.sum on Python float list',exponential='math.exp',subtraction='numpy binary32'),
        costs=dict(native_gap_operations=len(menu),native_exponentials=len(menu),source_sum_calls=int(bool(menu)),final_divisions=len(menu),original_probability_primitive_executions=0),
        scope='Exact account of finite stored native weights/mass/divisions under the source maximum premise. Same runtime calls, no universal ideal-exp accuracy or exact unit-mass claim.')
    return output,result


def source_probability(graph, component, values, selection):
    from . import spatial_program as S
    from .topology_recovery_graph import Source
    source=Source(graph);source.authenticate(component)
    need(component in source_probabilities(graph)['components'],'Unadmitted joint probability binding')
    r=component['roles'];menu=S.ordered(values[r['roster']],int(np.prod(source.shape(r['scores']))))
    need(selection['source']==source.identity and selection['component']==component['proof']['selector']
         and selection['roster']==menu and selection['prepared_identity']==S.stamp(values[r['prepared']]),
         'The probability consumer needs its actual same-source selector preparation')
    output,result=probability_field(values[r['scores']],menu,selection['chosen'],component['proof']['temperature'])
    result.update(source=source.identity,component=component['id'],selector=selection['component'],
        original_score_bank_used_for_weights=True,original_score_bank_used_for_choice=False,
        source_condition=component['proof']['source_assignment'])
    return output.reshape(source.shape(r['probability'])),result


def probability_transport(left,right):
    """RC-Q3 on complete supplied normalized fields; all members share dZ."""
    need(left['source']==right['source'] and left['component']==right['component'] and left['size']==right['size'],
         'Complete same-source normalized observer fields required')
    fields=[{r['index']:r for r in v['rows']} for v in (left,right)];rows=[]
    both=bool(left['roster']) and bool(right['roster'])
    if both:z0,z1=Q(left['normalization']['mass']),Q(right['normalization']['mass']);dz=z1-z0
    for i in range(left['size']):
        a,b=[field.get(i,dict(weight=0.0,probability=0.0,division_contact='0')) for field in fields]
        actual=Q(b['probability'])-Q(a['probability'])
        if both:
            w0,w1=Q(a['weight']),Q(b['weight']);dc=Q(b['division_contact'])-Q(a['division_contact'])
            numerator=(w1-w0)/z1;denominator=-(w0/z0)*dz/z1;predicted=numerator+denominator+dc
            need(predicted==actual,'Native common-mass finite transport failed')
            row=dict(index=i,weight_change=str(numerator),shared_mass_change=str(denominator),division_contact_change=str(dc),change=str(predicted),residual='0')
        else:row=dict(index=i,change=str(actual),law='Separate empty-roster branch; retained nonempty field supplies its complete value.')
        rows.append(row)
    return dict(source=left['source'],component=left['component'],rows=rows,
        shared_mass_change=str(dz) if both else None,complete_outputs=len(rows),
        exact_residual='0',scope='Exact supplied-field transport, with all shared contributions retained. No independent causal interventions, original-family coverage or universal libm-width claim.')


def read(products0, products1, bias, *, recover_word=True, target_rank=None):
    """Predict the changed native response. The changed accumulator never executes the common tail."""
    a,b = np.asarray(products0),np.asarray(products1)
    need(a.ndim==1 and a.shape==b.shape and a.dtype==b.dtype==np.float32, 'Two complete native product rows required')
    need(np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(bias), 'Finite row inputs required')
    # An outward magnitude sum bounds all partials on both actual trajectories, including the final bias.
    with np.errstate(over='ignore'):
        cap=accumulation(np.maximum(np.abs(a),np.abs(b)))
        cap=np.add(cap,abs(np.float32(bias)),dtype='f4')
    need(np.isfinite(cap),'Unproved finite ordered native sums')
    if target_rank is not None:
        need(type(target_rank) is int and MAXMAG<=target_rank<=TOP,'A finite nonnegative return rank is required')
    ref=rank_of(max(np.float32(0),np.add(accumulation(a),bias,dtype='f4')))
    changed=np.flatnonzero(a!=b)
    if not len(changed):
        if target_rank is not None:
            return dict(matches=ref==target_rank,target_rank=target_rank,reference_rank=ref,
                        side=(ref>target_rank)-(ref<target_rank),proof='identical complete numerical product row')
        return dict(direction=0,actual_rank=ref,reference_rank=ref,changed_columns=[],common_suffix=len(a),
                    nonzero_common_suffix=int(np.count_nonzero(a)),proof='identical complete numerical product row')
    first,last=int(changed[0]),int(changed[-1])
    shared=accumulation(a[:first])
    h0=rank_of(accumulation(a[first:last+1],shared))
    h1=rank_of(accumulation(b[first:last+1],shared))
    suffix=tuple(float(x) for x in a[last+1:])+(float(bias),)
    def upper(r):
        return ceiling(r,suffix)
    if target_rank is not None:
        low,high=upper(target_rank-1)+1,upper(target_rank)
        return dict(matches=low<=h1<=high,target_rank=target_rank,reference_rank=ref,accumulator=h1,
                    cell=[low,high],side=0 if low<=h1<=high else -1 if h1<low else 1,
                    changed_columns=changed.tolist(),common_suffix_terms=list(suffix))
    low,high=upper(ref-1)+1,upper(ref)
    need(low<=h0<=high,'The reference accumulator failed its own pulled-back return cell')
    sign=-1 if h1<low else 1 if high<h1 else 0
    result=dict(reference_rank=ref,direction=sign,changed_columns=changed.tolist(),first=first,last=last,
                reference_accumulator=h0,changed_accumulator=h1,reference_cell=[low,high],
                common_suffix=len(suffix)-1,nonzero_common_suffix=int(np.count_nonzero(a[last+1:])),
                common_suffix_terms=list(suffix),common_prefix=first,proof='exact RNE upper-cell pullback, including bias and rectification')
    if sign==0:
        result['actual_rank']=ref
    elif recover_word:
        # Locate the entire output word using only pulled-back thresholds. Small native changes usually close on the first neighbor.
        limit=TOP if sign==1 else MAXMAG
        bound=ref
        distance=1
        while bound!=limit:
            test=min(TOP,ref+distance) if sign==1 else max(MAXMAG,ref-distance)
            if (h1<=upper(test)) == (sign==1):
                bound=test
                break
            bound=test
            distance*=2
        l,r=(ref+1,bound) if sign==1 else (bound,ref-1)
        while l<r:
            mid=(l+r)//2
            if h1<=upper(mid):r=mid
            else:l=mid+1
        lbound,ubound=upper(l-1)+1,upper(l)
        need(lbound<=h1<=ubound,'The recovered word has no actual native accumulator witness')
        result.update(actual_rank=l,predicted_cell=[lbound,ubound])
    return result
