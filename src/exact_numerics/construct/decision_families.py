"""Original-source family contracts over the owned common-symbol calculus.

Bindings are derived from the anonymous spatial program, never model/node names.
The unchanged complete numerical program remains the execution reference.
"""
from collections import deque
from fractions import Fraction
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace
import numpy as np

try:
    from . import spatial_program as S
except ImportError:
    S = None  # type: ignore[assignment]
try:
    from . import network_discovery as N
except ImportError:
    N = None  # type: ignore[assignment]
try:
    from .topology_recovery_graph import Source, digest, need
except ImportError:
    Source = None  # type: ignore[assignment]
    digest = None  # type: ignore[assignment]
    need = None  # type: ignore[assignment]
try:
    from .whole_component_agenda import interval_op
except ImportError:
    interval_op = None  # type: ignore[assignment]
from ..recovered import native_bounds as NB
try:
    from ..recovered import convnet as C
except ImportError:
    C = None  # type: ignore[assignment]
try:
    from ..recovered import affine as AF
except ImportError:
    AF = None  # type: ignore[assignment]
from ..recovered import native_premises as NP
from verification_kernel.certificates.core import Refusal

VERSION = 'source-decision-families/v2'


class Binding:
    """Primitive-for-primitive admission to the owned convolutional composer."""
    def __init__(self, graph, *, native_order=None):
        S.validate(graph)
        self.g, self.source = graph, Source(graph)
        self.p = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}
        self.choices = [n for n in graph['nodes'] if n['kind'] == 'ordered_argmax']
        need(self.choices, 'No declared ordered selector')
        self.roster_ids = {n['inputs'][1] for n in self.choices}
        data = [i for i in graph['inputs'] if i['id'] not in self.roster_ids]
        need(len(data) == 1 and self.roster_ids <= self.source.inputs.keys(),
             'Family admission requires one numerical carrier and original ordered rosters')
        self.input = data[0]
        p = C.ConvProgram(); p.input(self.input['id'], self.input['shape'])
        self.binding = []
        for n in graph['nodes']:
            k, name, a, s = n['kind'], n['id'], n['inputs'], n['attrs']
            w = [self.p[z] for z in n['parameters']]
            before = len(p.nodes)
            if k == 'conv2d': p.conv(name, a[0], *w)
            elif k == 'linear':
                need(s['rows'] == 1, 'Family linear admission requires a single complete row')
                p.linear(name, a[0], *w)
            elif k == 'eval_batch_norm': p.batchnorm(name, a[0], *w, s['epsilon'])
            elif k == 'spatial_mean': p.mean(name, a[0])
            elif k in ('relu', 'sigmoid', 'tanh_f32'):
                getattr(p, {'sigmoid': 'logistic', 'tanh_f32': 'tanh'}.get(k, k))(name, a[0])
            elif k == 'add': p.add(name, *a)
            elif k in ('broadcast_add', 'broadcast_multiply'):
                ix = np.repeat(np.arange(s['channels']), s['rows'] * s['cols'])
                aux = name + ':shared-channel-read'
                p.select(aux, a[1], ix, n['shape'])
                getattr(p, 'add' if k == 'broadcast_add' else 'mul')(name, a[0], aux)
            elif k in ('slice', 'reshape', 'gather'):
                ix = (np.arange(s['start'], s['start']+s['length']) if k == 'slice' else
                      s['indices'] if k == 'gather' else np.arange(np.prod(n['shape'])))
                p.select(name, a[0], ix, n['shape'])
            elif k not in ('ordered_argmax', 'ordered_probabilities'):
                raise ValueError('Unsupported family primitive: '+k)
            self.binding.append(dict(source=name, kind=k, arguments=list(a), parameters=list(n['parameters']),
                extent=list(n['shape']), implementation=[z.name for z in p.nodes[before:]],
                account='complete ordered consumer' if len(p.nodes)==before else 'owned primitive law'))
        self.program = p
        self.net = SimpleNamespace(params=self.p, primitive=S.primitive)
        self.native, vs = NP.discharged_f32()
        self.premises = dict(native=self.native.notes(), host_checks={k: bool(v and v.holds) for k,v in vs.items()},
            checker='IEEE binary64 tree arithmetic (Z0); no overflow; outward bounds',
            source='IEEE binary32 source stores, gradual underflow, actual order retained by standalone execution')
        self.native_order = native_order
        if native_order is not None:
            native_order.context()
            self.premises['sigmoid_order'] = native_order.contract
            self.premises['sigmoid_call_path'] = ('The source call must belong to the pinned binary32 exp implementation. '
                'The complete receipt covers its issuing contiguous path; short/strided correspondence remains a premise.')
        self.outputs = [v for v in graph['outputs'].values() if v in p.by_name]

    def endpoint(self, n, ins, be):
        k=n['kind']
        if k=='sigmoid' and self.native_order is not None:
            return self.native_order.sigmoid_array(*ins[0])
        if k in ('sigmoid','tanh_f32'):
            lo,hi=ins[0]; exact=lo==hi
            point=S.primitive(n,[lo],[])
            if np.all(exact):return point,point
            if k=='sigmoid':
                need(np.all(lo>=NB.LOGISTIC_FLOOR),'Logistic interval outside admitted finite exp class')
                a,b=C.logistic_interval(lo.astype(float),hi.astype(float),be.C)
                e=NB.logistic_contact_f32(NB.FLOAT,self.native,b)
            else:
                a,b=C.tanh_interval(lo.astype(float),hi.astype(float),be.C)
                e=NB.tanh_contact_f32(NB.FLOAT,self.native,np.maximum(abs(a),abs(b)))
            a=C._dn(a-e).astype('float32');b=C._up(b+e).astype('float32')
            return np.where(exact,point,a),np.where(exact,point,b)
        return interval_op(self.net,n,ins)

    def form(self, direction, lo, hi):
        # The released carrier is x(t)=t*d, d in {-1,0,1}, native t.
        # Its midpoint and radius are exact dyadics; one symbol is shared everywhere.
        lo, hi = Fraction(lo), Fraction(hi)
        need(lo <= hi, 'Empty original interval')
        mid, rad = (lo+hi)/2, (hi-lo)/2
        need(Fraction(float(mid)) == mid and Fraction(float(rad)) == rad, 'Nonbinary carrier endpoints')
        d = np.asarray(direction, np.float64).ravel()
        need(d.size == int(np.prod(self.input['shape'])) and np.isin(d, [-1,0,1]).all() and np.any(d),
             'Carrier must be a nonzero signed original direction')
        return AF.Form(float(mid)*d, (float(rad)*d)[None], np.zeros(d.size))

    def enclose(self, direction, lo, hi, *, K=32768, promote=('relu','logistic','mul','add'), source_order=False):
        form=self.form(direction,lo,hi)
        images=tuple(z.astype('float32').reshape(self.input['shape']) for z in form.hull())
        return self._enclose(form,images,dict(interval=[str(Fraction(lo)),str(Fraction(hi))]),
            K=K,promote=promote,source_order=source_order)

    def box_form(self, lower, upper):
        """Original native box as shared coordinates, using the owned outward form."""
        raw=[np.asarray(v) for v in (lower,upper)]
        with np.errstate(over='ignore',invalid='ignore'):
            endpoints=[np.asarray(v,dtype='f4') for v in (lower,upper)]
        need(all(v.shape==tuple(self.input['shape']) and np.isfinite(v).all() and
                 np.array_equal(a,v) for a,v in zip(raw,endpoints)),
             'Complete exactly represented finite binary32 original endpoints required')
        need(np.all(endpoints[0]<=endpoints[1]),'Reversed original box')
        base=AF.Form.box(*(v.ravel().astype(float) for v in endpoints))
        indices=np.flatnonzero(base.e)
        G=np.zeros((len(indices),base.n))
        G[np.arange(len(indices)),indices]=base.e[indices]
        form=AF.Form(base.c,G,np.zeros(base.n),base.e)
        return form,tuple(endpoints)

    def enclose_box(self, lower, upper, *, K=None, on_node=None,on_frontier=None,native_increments=False):
        """Same complete composer, with one source symbol per varying original."""
        form,images=self.box_form(lower,upper)
        promote=C.PROMOTE_DEFAULT
        # No order reduction is needed at this source-derived finite budget.
        maximum=form.k+sum(int(np.prod(n.shape)) for n in self.program.nodes if n.op in promote)
        if K is None:K=max(1,maximum)
        need(type(K) is int and K>0,'Positive integer shared-symbol budget required')
        guard=dict(source=self.source.identity,input=self.input['id'],shape=list(self.input['shape']),
            lower=S.pack(images[0]),upper=S.pack(images[1]),varying_coordinates=form.k,
            law='x=c+diag(r)*epsilon; abs(epsilon)<=1, one shared original assignment',
            observation='All source scores and protected numerical outputs; complete full-roster first-max guard. Other rosters and external futures are not certified by this guard.')
        guard['id']='source-box-'+digest(guard)
        result=self._enclose(form,images,dict(original_guard=guard),K=K,promote=promote,
            source_order=True,on_node=on_node,on_frontier=on_frontier,native_increments=native_increments)
        result['symbol_budget']=dict(selected=K,source_derived_no_reduction=maximum)
        result['scope']=('Uniform conditional native-source bounds on these original endpoints. Shared symbols '
            'preserve repeated reads; different nonlinear/native remainder relations can still be relaxed. '
            'Failed support is unresolved, not an attained source counterexample or a whole-domain atlas.')
        return result

    def _enclose(self, form, input_images, domain, *, K, promote, source_order, on_node=None,on_frontier=None,native_increments=False):
        t0 = perf_counter()
        if source_order:
            from .ordered_contacts import Affine
        else: Affine=C.Affine
        need(type(native_increments) is bool and (source_order or not native_increments),
             'Native increments require the admitted ordered-source binding')
        be = Affine(native=self.native, K=K, promote=promote,**(dict(increment_mode=True) if native_increments else {}))
        records = {}; images={}; graph_only=[]
        def observe(n, f):
            l, h = f.hull()
            records[n.name] = dict(kind=n.op, extent=int(f.n), symbols=int(f.k),
                maximum_radius=float(f.rad().max()), maximum_remainder=float(f.e.max()),
                varying=int(np.count_nonzero(h>l)), lower=l.tolist(), upper=h.tolist())
        key=self.input['id']; env={key:be.take(form)}
        images[key]=input_images
        if on_frontier is not None:on_frontier(key,env)
        keep=set(self.outputs);last=self.program.last_use(); original=self.source.by
        for ni,n in enumerate(self.program.nodes[1:],1):
            # Source-ordered endpoint image and common-symbol image enclose the same assignment.
            ep=None
            if n.name in original:
                sn=original[n.name]
                ep=self.endpoint(sn,[images[a] for a in sn['inputs']],be)
                if source_order:be.prepare(sn,[images[a] for a in sn['inputs']],[self.p[p] for p in sn['parameters']])
            if ep is not None and np.array_equal(*ep):
                f=AF.Form.box(ep[0].ravel().astype(float),ep[1].ravel().astype(float))
            elif n.op=='logistic' and self.native_order is not None and np.any(env[n.src[0]].hull()[0]<NB.LOGISTIC_FLOOR):
                # The owned central accuracy class does not cover these arguments.
                # Retain the full pinned native image rather than dropping its premise.
                f=AF.Form.box(ep[0].ravel().astype(float),ep[1].ravel().astype(float))
                graph_only.append(n.name)
            else:
                f=getattr(be,n.op)(n,*[env[a] for a in n.src])
                if ep is not None:
                    fl,fh=f.hull(); l=np.maximum(fl,ep[0].ravel());h=np.minimum(fh,ep[1].ravel())
                    need(np.all(l<=h),'Disjoint source/affine images: implementation or premise failure')
                    # Endpoints are stored words. RN32 is monotone; retain the intersection for the next read.
                    ep=(l.astype('float32').reshape(ep[0].shape),h.astype('float32').reshape(ep[1].shape))
                    f=AF.hull_choice(f,ep[0].ravel().astype(float),ep[1].ravel().astype(float))
            env[n.name]=f
            if ep is not None:images[n.name]=ep
            for a in set(n.src):
                if last.get(a)==ni and a not in keep:del env[a]
            env=be.after(n,env);f=env[n.name];observe(n,f)
            if ep is not None:
                need(np.isfinite(ep[0]).all() and np.isfinite(ep[1]).all(), 'Nonfinite source enclosure')
                records[n.name]['lower']=ep[0].ravel().astype(float).tolist()
                records[n.name]['upper']=ep[1].ravel().astype(float).tolist()
                records[n.name]['stored_image_varying']=int(np.count_nonzero(ep[0]!=ep[1]))
                if n.op=='relu':
                    pl,ph=images[original[n.name]['inputs'][0]]
                    records[n.name]['response_guards']=dict(inactive=int(np.count_nonzero(ph<=0)),
                        active=int(np.count_nonzero(pl>0)), unresolved=int(np.count_nonzero((pl<=0)&(ph>0))))
                records[n.name]['form_sha256']=digest({k:dict(shape=list(a.shape),
                    sha256=sha256(memoryview(np.ascontiguousarray(a)).cast('B') if a.size else b'').hexdigest())
                    for k,a in (('c',f.c),('G',f.G),('e',f.e))})
            if on_node is not None:on_node(n.name,records[n.name])
            if on_frontier is not None:on_frontier(n.name,env)
        vals={o:env[o] for o in self.outputs}
        need(not be.led.failed, 'A numerical component premise failed')
        decisions = []
        for n in self.choices:
            v = vals[n['inputs'][0]]
            # Source roster order: every source score is eligible by default.
            winner = int(np.argmax(v.c))
            il,ih=[z.ravel().astype(float) for z in images[n['inputs'][0]]]
            margins = [[max(C.diff_bounds(v,winner,j)[0],float(C._dn(il[winner]-ih[j]))),
                        min(C.diff_bounds(v,winner,j)[1],float(C._up(ih[winner]-il[j])))]
                       if j!=winner else [0.,0.] for j in range(v.n)]
            good = all((b[0]>0 if j<winner else b[0]>=0) for j,b in enumerate(margins) if j!=winner)
            decisions.append(dict(node=n['id'], scores=n['inputs'][0], winner=winner,
                accepted=good, complete_rivals=v.n-1, margins=margins,
                failed=[j for j,b in enumerate(margins) if j!=winner and not (b[0]>0 if j<winner else b[0]>=0)]))
        return dict(schema=VERSION, source=self.source.identity, **domain,
            accepted=all(x['accepted'] for x in decisions), decisions=decisions,
            outputs={k: records[v] for k,v in self.g['outputs'].items() if v in records},
            cuts=records, premises=self.premises, reductions=be.reductions,
            **(dict(graph_only_sigmoids=graph_only) if self.native_order is not None else {}),
            **(dict(ordered_contacts=be.accounts) if source_order else {}),
            **(dict(native_linear_method='fixed-increments') if native_increments else {}),seconds=perf_counter()-t0)


def box_response_read(graph, report, decision):
    """Bind the owned complete signed response law to a derived original box.

    Only the construction, its constants and the issued enclosure are read.
    Empty finite-pair records supply its existing *affine* adjoints; no
    nonlinear secant, native state, outcome label or reference is supplied.
    This is a current read, not a replacement of the numerical source state.
    """
    from . import joint_correction_support as U
    Q=Fraction;source=Source(graph)
    need(report['source']==source.identity,'Original enclosure belongs to another source')
    need(decision in report['decisions'],'Choose a comparison from this complete enclosure')
    w=decision['winner'];j=min((i for i in range(len(decision['margins'])) if i!=w),
                              key=lambda i:(decision['margins'][i][0],i))
    root=decision['scores'];key=root;back=[]
    while key in source.by and source.by[key]['kind'] in U.CollectiveResponseCone.allowed:
        n=source.by[key];need(len(n['inputs'])==1,'Affine consumer has another supplier')
        back.append(key);key=n['inputs'][0]
    need(back and key in source.by and source.by[key]['kind']=='relu',
         'No admitted complete rectified field/affine consumer')
    response=key;prepared=source.by[key]['inputs'][0];pair=U.J.FinitePair(graph,{}, {})
    params={k:S.array(p).reshape(p['shape']) for k,p in source.parameters.items()}
    images={k:tuple(np.asarray(v[t],dtype='f4').reshape(source.shape(k)) for t in ('lower','upper'))
            for k,v in report['cuts'].items() if k in source.by}
    row=np.full(tuple(source.shape(root)),Q(0),dtype=object);row.ravel()[w]=Q(1);row.ravel()[j]=-Q(1)
    bias=Q(0);low=Q(0);high=Q(0);contacts=[]
    sparse=lambda a:{str(i):U.scalar_text(v) for i,v in enumerate(a.ravel()) if v}
    for key in back:
        n=source.by[key];kind=n['kind'];ps=[pair.params[k] for k in n['parameters']]
        b=np.full(tuple(n['shape']),Q(0),dtype=object)
        if kind=='conv2d' and len(ps)>1:b+=ps[1].reshape(-1,1,1)
        elif kind=='linear':b+=ps[1]
        elif kind=='eval_batch_norm':
            b=pair.linear(key)(-np.broadcast_to(ps[0].reshape(-1,1,1),source.shape(n['inputs'][0])))+ps[3].reshape(-1,1,1)
        c=U.native_contact(n,images,params);a,z=U.interval(row,*c)
        contacts.append(dict(node=key,row=sparse(row),lower=str(a),upper=str(z)))
        low+=a;high+=z;bias+=U.J._read(row,b);row=pair.adjoint(key,row)
    lo,hi=[U.J._exact(v) for v in images[prepared]]
    # A selector nominee is unnecessary when every relevant sign is fixed.
    alpha,beta,law=U.response_envelope(row,lo,hi)
    crossings=int(np.count_nonzero((row!=0)&(lo<0)&(hi>0)))
    proof=dict(original_guard=report['original_guard']['id'],output=root,left=w,right=j,
        selection='Least certified lower comparison in source roster order; no outcome label supplied.',
        signed_response_row=sparse(row),affine_row=sparse(alpha),functional_bias=str(bias),envelope_bias=str(beta),
        native_contact=dict(lower=str(low),upper=str(high),complete_tail=contacts),
        prepared_guard=dict(lower=S.pack(images[prepared][0]),upper=S.pack(images[prepared][1]),shape=source.shape(prepared)),
        cases=law['cases'],nonzero_read_crossings=crossings,exact_functional_response=crossings==0,
        identity='score[left]-score[right] = functional_bias + sum(q[i]*max(z[i],0)) + delta_native; z is the SAME original source preparation, delta_native contains every listed tail contact.',
        minorant='sum(q[i]*max(z[i],0)) >= envelope_bias + sum(alpha[i]*z[i]); equality on the entire bound original region when exact_functional_response is true.',
        shared_lower=decision['margins'][j][0],shared_upper=decision['margins'][j][1],
        independent_prepared_lower=str(bias+beta+low+U.lower(alpha,lo,hi)),
        scope='The common-symbol whole-source certificate supplies shared_lower/upper. The independent prepared bound is a separate diagnostic and may lose shared relationships. Zero read coefficients authorize no native/state/other-consumer deletion.',
        future='Current directed read only. Retain all source stores, other outputs and actual source-clock continuation.',
        declarations=['AtlasMechanics.Recovered.NativeContactCertificate.positive_chord',
                      'AtlasMechanics.Recovered.NativeContactCertificate.positive_lower_selector',
                      'AtlasMechanics.Recovered.NativeContactCertificate.joined_affine_minorant'])
    return source.component('original-box-complete-response-read/v1',[response,*reversed(back)],
        dict(prepared=prepared,response=response,scores=root),proof,grain='conditional-consumer-law')


def admit_source_box(graph, publication, inputs):
    """Execute an issued original-region contract by membership alone.

    Native and publication custody are checked by the public dispatcher.
    This preserves the complete ascending roster and makes no score read.
    """
    from .shared_offset_field import native_array
    source=Source(graph);report=publication['certificate'];guard=report['original_guard']
    need(publication['id']=='source-box-proof-'+digest({k:v for k,v in publication.items() if k!='id'}),
         'Changed issued original-box publication')
    need(publication['source']==report['source']==guard['source']==source.identity and report['accepted'],
         'A closed original-box certificate for this source is required')
    need(isinstance(inputs,dict) and set(inputs)==set(source.inputs),'All and only original source inputs required')
    values={k:native_array(v,source.shape(k)) for k,v in inputs.items()}
    key=guard['input'];need(guard['shape']==source.shape(key),'Original box shape differs')
    lo,hi=[S.array(guard[t]).reshape(guard['shape']) for t in ('lower','upper')]
    need(np.all(lo<=values[key]) and np.all(values[key]<=hi),'Original is outside the issued box')
    roster_ids=set();decisions=[]
    for d in report['decisions']:
        n=source.by[d['node']];need(n['kind']=='ordered_argmax' and n['inputs'][0]==d['scores'],'Selector binding differs')
        menu=n['inputs'][1];roster_ids.add(menu);size=int(np.prod(source.shape(d['scores'])))
        need(S.ordered(values[menu],size)==list(range(size)),
             'This complete-decision contract requires the full ascending roster')
        w=d['winner'];need(d['accepted'] and len(d['margins'])==size and d['complete_rivals']==size-1,
                          'Incomplete all-rival certificate')
        need(all((a>0 if i<w else a>=0) for i,(a,_) in enumerate(d['margins']) if i!=w),
             'Ordered tie contract is not certified')
        decisions.append(dict(node=d['node'],scores=d['scores'],winner=w,complete_rivals=size-1,
                              minimum_lower=min(a for i,(a,_) in enumerate(d['margins']) if i!=w)))
    need(set(source.inputs)==roster_ids|{key},'An additional original inlet is unbound')
    return dict(source=source.identity,publication=publication['id'],original_guard=guard['id'],
        originals={k:S.stamp(v) for k,v in values.items()},decisions=decisions,
        output_bounds={p:dict(lower=v['lower'],upper=v['upper']) for p,v in report['outputs'].items()},
        functional_reads=[c['id'] for c in publication.get('functional_reads',[])],premises=report['premises'],
        status='certified original-region observations',source_evaluations=0,original_model_queries=0,
        observation='Uniform policy choice and stated numerical bounds. No equality of scores, values, probabilities or native states is asserted.',
        future='No state is removed. A decision-region label alone is not a sufficient successor state; retain the complete source and its typed guards.')


def score_groups(graph, publication):
    """Source-bound order groups from an authenticated issued box certificate.

    The public caller obtains the publication from the immutable manifest,
    never from user-supplied intervals. Overlap does not prove source equality.
    """
    source=Source(graph);body={k:v for k,v in publication.items() if k!='id'}
    need(publication['id']=='source-box-proof-'+digest(body),'Changed box-proof publication')
    report=publication['certificate'];guard=report['original_guard']
    need(report['source']==source.identity==guard['source'],'Box proof belongs to another source')
    need(report['accepted'],'The issued box lacks its complete decision certificate')
    views=[]
    for decision in report['decisions']:
        node=source.by[decision['node']]
        need(node['kind']=='ordered_argmax' and node['inputs'][0]==decision['scores'],
             'Complete selector incidence differs')
        root,menu=node['inputs'];row=report['cuts'][root]
        lo,hi=[np.asarray(row[k],dtype=float) for k in ('lower','upper')]
        n=int(np.prod(source.shape(root)))
        need(lo.shape==hi.shape==(n,) and np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo<=hi),
             'Complete finite score intervals required')
        groups=[];rank=[-1]*n
        for i in sorted(range(n),key=lambda i:(lo[i],hi[i],i)):
            if not groups or lo[i]>groups[-1]['upper']:
                groups.append(dict(members=[],lower=float(lo[i]),upper=float(hi[i])))
            g=groups[-1];g['members'].append(i);g['upper']=max(g['upper'],float(hi[i]));rank[i]=len(groups)-1
        need(all(a['upper']<b['lower'] for a,b in zip(groups,groups[1:])),
             'Group boundaries lost strict separation')
        retained=sum(len(g['members'])*(len(g['members'])-1)//2 for g in groups)
        proof=dict(publication=publication['id'],original_guard=guard['id'],groups=groups,rank=rank,
            score_intervals=dict(lower=lo.tolist(),upper=hi.tolist()),
            declarations=['AtlasMechanics.Recovered.ScoreOrderObservation.interval_group_order',
                          'AtlasMechanics.Recovered.ScoreOrderObservation.grouped_first_max'],
            uniform_law='Every score in a higher group strictly exceeds every score in a lower group on the SAME original domain. The source first maximum is its ordered first maximum in the highest occupied group.',
            complete_scores=n,cross_group_pairs=n*(n-1)//2-retained,retained_pairs=retained,
            numerical_observation='Numerical scores, probabilities and value retain their own complete source laws and bounds. Group labels are a decision interface only.',
            history='No source state is replaced or discarded. No new successor equivalence or external future warranty.',
            unresolved='Within-group order remains conditional; interval overlap does not certify equivalence, attainability of all combinations or maximality of this grouping.',
            credit='Source supplies complete score/selector incidence and certified endpoints. The library supplies interval separation and ordered selection. The generic grouping recipe is a human-selected method.')
        roles=dict(original=guard['input'],scores=root,selector=node['id'],roster=menu)
        component=source.component('source-separated-score-groups/v1',source.cone([node['id']]),roles,proof)
        views.append(component)
    return dict(source=source.identity,publication=publication['id'],original_guard=guard,
        components=views,protected_outputs=report['outputs'],premises=report['premises'],
        runtime=publication['runtime'],source_evaluations=0,original_model_queries=0,
        scope='Uniform conditional all-roster reduction on the issued original box; unresolved within-group comparisons remain explicit. No full-domain atlas or numerical-state quotient.')


def admit_score_group(graph, account, component, original, menu):
    """Eliminate complete lower groups without evaluating any model score."""
    source=Source(graph);need(account['source']==source.identity,'Wrong order-group source')
    matches=[c for c in account['components'] if c['id']==component]
    need(len(matches)==1,'Choose an issued source order-group component')
    comp=matches[0];source.authenticate(comp)
    guard=account['original_guard'];shape=tuple(guard['shape']);a=np.asarray(original)
    with np.errstate(over='ignore',invalid='ignore'):x=np.asarray(original,dtype='f4')
    need(x.shape==shape and np.isfinite(x).all() and np.array_equal(a,x),
         'Exactly stored complete finite original required')
    lo,hi=[S.array(guard[k]).reshape(shape) for k in ('lower','upper')]
    need(np.all(lo<=x) and np.all(x<=hi),'Original is outside the issued box')
    n=comp['proof']['complete_scores'];extent=int(np.prod(source.shape(comp['roles']['roster'])))
    need(isinstance(menu,list) and len(menu)<=extent and all(type(i) is int and 0<=i<n for i in menu),
         'Supply an ordered list of admitted score addresses')
    order=np.full(extent,-1,dtype='f4');order[:len(menu)]=menu
    roster=S.ordered(order,n);rank=comp['proof']['rank']
    top=max((rank[i] for i in roster),default=None)
    keep=[i for i in roster if rank[i]==top];excluded=[i for i in roster if rank[i]!=top]
    chosen=-1 if not keep else keep[0] if len(keep)==1 else None
    return dict(source=source.identity,component=component,publication=account['publication'],
        original_guard=guard['id'],original=S.stamp(x),menu=roster,highest_group=top,
        retained=keep,excluded=excluded,chosen=chosen,
        status='certified decision' if chosen is not None else 'conditional within-group decision',
        condition='Choose the first maximum among retained addresses in this SAME roster order. Every excluded competitor is strictly lower than every retained competitor.',
        pending_comparisons=len(keep)*(len(keep)-1)//2,
        no_score_read=True,source_evaluations=0,original_model_queries=0,
        obligations='A non-singleton retained set requires its source-bound comparison law. No numerical/probability/value equality or future-state substitution is inferred.')


REGIONAL_LAW = 'original-box-conditional-response-program/v1'


def regional_program(graph, bundle):
    """Consolidate issued source-uniform ranges, without reading a point outcome.

    A failed complete winner bound does not invalidate its constituent ranges.
    Only the immutable public dispatcher may supply this issued bundle. This
    compiler neither accepts caller ranges nor claims every remaining regime
    is attainable. Continuous controllers and native contacts stay coupled.
    """
    from . import shared_offset_field as J
    source=Source(graph);report=bundle['report'];guard=report['original_guard']
    need(bundle['id']=='original-box-repair-'+digest({k:v for k,v in bundle.items() if k!='id'}),
         'Changed issued original-range bundle')
    need(bundle['source']==report['source']==guard['source']==source.identity,
         'Original-range source differs')
    need(guard['id']=='source-box-'+digest({k:v for k,v in guard.items() if k!='id'}),
         'Changed original guard')
    account=J.recover(graph);stages=sorted(account['finite_stages'],key=lambda c:source.index[c['roles']['response']])
    need(stages and not account['finite_stage_obligations'],'Complete joined controller stages required')
    need(all(a['roles']['response']==b['roles']['prior'] for a,b in zip(stages,stages[1:])),
         'Controller stages do not share ONE causal returned field')
    masks=[];totals=dict(positive=0,zero=0,unresolved=0)
    for node in graph['nodes']:
        if node['kind']!='relu':continue
        argument=node['inputs'][0];row=report['cuts'][argument]
        lower,upper=[np.asarray(row[k],dtype='f8') for k in ('lower','upper')]
        size=int(np.prod(source.shape(argument)))
        need(lower.shape==upper.shape==(size,) and np.isfinite(lower).all() and
             np.isfinite(upper).all() and np.all(lower<=upper),'Complete finite source argument bounds required')
        groups=dict(positive=np.flatnonzero(lower>0).tolist(),zero=np.flatnonzero(upper<=0).tolist(),
                    unresolved=np.flatnonzero((lower<=0)&(upper>0)).tolist())
        need(sum(map(len,groups.values()))==size,'Response partition is incomplete')
        for k,ids in groups.items():totals[k]+=len(ids)
        masks.append(dict(node=node['id'],argument=argument,shape=node['shape'],**groups,
            unresolved_bounds=[dict(coordinate=i,lower=float(lower[i]),upper=float(upper[i])) for i in groups['unresolved']]))
    selectors={c['roles']['selector']:c for c in account['native_selectors']};decisions=[]
    for d in report['decisions']:
        need(d['node'] in selectors,'Missing complete source selector law')
        c=selectors[d['node']];n=int(np.prod(source.shape(d['scores'])));a=d['winner']
        margins=np.asarray(d['margins'],dtype='f8')
        need(c['roles']['scores']==d['scores'] and type(a)is int and 0<=a<n and
             d['complete_rivals']==n-1 and margins.shape==(n,2) and np.isfinite(margins).all() and
             np.all(margins[:,0]<=margins[:,1]),'Incomplete original all-rival premise')
        # Strict dominance is sufficient for all tie positions. Weak margins
        # remain in the candidate set even where a later tie might be dropped.
        excluded=[i for i in range(n) if i!=a and margins[i,0]>0]
        outside=set(excluded);keep=[i for i in range(n) if i not in outside]
        decisions.append(dict(node=d['node'],scores=d['scores'],anchor=a,retained=keep,
            excluded=excluded,excluded_lower=[float(margins[i,0]) for i in excluded],
            complete_rivals=n-1,selector=c['id'],roster=c['roles']['roster'],prepared=c['roles']['prepared'],
            rule='First maximum among retained addresses in the ORIGINAL roster order, using their same-source inverse suffix conditions',
            exclusion='Every excluded score is strictly below the SAME retained anchor on this original box'))
    need(set(selectors)=={d['node'] for d in decisions},'An ordered consumer lacks its original-region premise')
    roster_ids={d['roster'] for d in decisions}
    need(set(source.inputs)=={guard['input']}|roster_ids,'An original boundary condition is unbound')
    bymask={m['node']:m for m in masks}
    controls=[]
    for c in stages:
        r=c['roles'];h=bymask[r['hidden']]
        controls.append(dict(component=c['id'],roles=r,proposal_path=c['proof']['proposal_path'],
            hidden_path=c['proof']['hidden_path'],positive=h['positive'],zero=h['zero'],unresolved=h['unresolved'],
            law='P=P(X); z=H*mean(P)+bH+eH; h=regionalResponse(z); (t,b)=the SAME ordered learned bank(h); g=native_sigmoid(t); Xnext=regionalResponse(RN(X+RN(RN(P*g)+b)))',
            collective_preparation='The owned actual_mean_read expands mean(P) into overlapping source spatial sums, stored normalization and signed convolution/mean/row contacts',
            native='Every displayed contact is the actual source-store discrepancy, never a freely chosen interval variable'))
    program=dict(law=REGIONAL_LAW,source=source.identity,bundle=bundle['id'],original_guard=guard,
        response_fields=masks,response_counts=totals,controllers=controls,decisions=decisions,
        observations=source.outputs,source_nodes=list(source.by),
        source_uniform_bounds=digest(report['cuts']),premises=report['premises'],runtime=bundle['runtime'],
        applicability='SAME complete original in the issued box and full ascending rosters; pinned native call context and every issued enclosure premise',
        observation='Known response branches are exact numerical replacements; source-order native words and complete observers remain. Dominance removes decision tests only, not score/probability/value stores.',
        future='Complete source state, source clock and returned fields remain; every later controller is rebound on its actual predecessor. External future/arrival admission is still required.',
        unresolved='Joint original realizability of the remaining response tests, varying controllers, prefixes and signed contacts; a constant winner or complete original atlas is not inferred',
        credit='Issued source equations/ranges nominate every branch and candidate. Human-selected range specialization and native suffix proof recipe; no autonomous discovery or fresh source assessment.',
        declarations=['AtlasMechanics.Recovered.JoinedNativeReadout.regional_response_eq',
            'AtlasMechanics.Recovered.ScoreOrderObservation.dominated_first_max',
            'AtlasMechanics.Recovered.OrderedNativeReturn.shared_suffix_comparison',
            'AtlasMechanics.Recovered.ControllerReturnChart.coupled_tapes',
            'AtlasMechanics.Recovered.PreparedNormalRead.actual_mean_read',
            'AtlasMechanics.Recovered.BoundarySupport.contextual_original_region_eq'])
    program['id']='original-response-program-'+digest(program)
    comp=source.component(REGIONAL_LAW,program['source_nodes'],dict(original=guard['input']),
        dict(program=program,bundle=bundle['id'],replacement_nodes=program['source_nodes'],
             complete_outputs=source.outputs,applicability=program['applicability'],
             observation=program['observation'],future=program['future'],declarations=program['declarations']))
    result=dict(program=program,component=comp,status='compiled conditional original-box procedure',
        source_evaluations=0,original_model_queries=0)
    result['datasheet']=regional_datasheet(result)
    return result


def authenticate_regional_program(graph, bundle, component):
    Source(graph).authenticate(component)
    expected=regional_program(graph,bundle)
    need(component==expected['component'],'Changed original family, response law or required consumer contract')
    return expected


DECISION_FRONTIER_LAW = 'source-returned-deciding-frontier/v1'


def decision_frontier_program(graph,bundle,publication):
    """Derive guards from an issued suffix proof and recovered source grains.

    No point outcomes or internal labels nominate a cut. A positive cut read
    commits the ordered policy; a failed guard carries the existing selector.
    The complete source state and all other observations remain required.
    """
    from . import attained_patch_return as A, joint_correction_support as U, shared_offset_field as J
    A.joint_publication(graph,bundle,publication)
    base=regional_program(graph,bundle);p=base['program'];source=Source(graph)
    proof=publication['parent_consumer'];decisions=[d for d in p['decisions'] if d['scores']==proof['root']]
    need(len(decisions)==1 and len(decisions[0]['retained'])==2,'A complete two-candidate issued consumer is required')
    d=decisions[0];winner=d['anchor'];rival=next(i for i in d['retained'] if i!=winner)
    demanded=[(i,U.scalar_value(q)) for i,q in enumerate(proof['consumer']['values']) if U.scalar_value(q)]
    need(dict(demanded)=={winner:Fraction(1),rival:Fraction(-1)},'Suffix proof has a different complete directed comparison')
    hierarchy=J.recover(graph);stages=hierarchy['finite_stages']
    need(stages and not hierarchy['finite_stage_obligations'],'Unproved source refinement boundary')
    boundaries={c['roles'][r] for c in stages for r in ('prior','response')}
    guards=[]
    for f in U.signed_source_frontiers(graph,proof):
        if f['prefix'] not in boundaries:continue
        need(source.index[f['prefix']]<source.index[proof['root']],'Decision guard reads its final score')
        owners=[c['id'] for c in stages if f['prefix'] in (c['roles']['prior'],c['roles']['response'])]
        g=dict(prefix=f['prefix'],constant=U.scalar_text(f['constant']),
            rows={w:J._rational_record(q,True) for w,q in f['rows'].items()},
            suffix_after=f['after'],proof_steps=f['steps'],components=owners,
            rule='C + sum_w <q_w, actual returned w> > 0',
            original_region='The SAME admitted original executes to these fields; no free internal assignment')
        g['id']='source-decision-cut-'+digest(g);guards.append(g)
    guards.sort(key=lambda g:source.index[g['prefix']])
    need(guards and len({g['prefix'] for g in guards})==len(guards),'Missing or ambiguous complete refinement cut')
    program=dict(law=DECISION_FRONTIER_LAW,source=source.identity,publication=publication['id'],bundle=bundle['id'],
        original_guard=p['original_guard'],base_program=p['id'],selector=d['node'],winner=winner,rival=rival,
        complete_rivals=d['complete_rivals'],excluded=d['excluded'],roster=d['roster'],guards=guards,
        proof=proof['id'],proof_expansion='joint-image-publication/source_account/parent_consumer',
        law_account='margin = cut_read + sum of the inherited later nonnegative local slacks on ONE original',
        decision='Use the first positive cut certificate in source order; otherwise retain the issued two-candidate source selector. Zero does not pass the strict guard.',
        applicability=p['applicability'],premises=p['premises'],observations=p['observations'],
        future=p['future'],nomination='Every prior/response boundary of the recovered complete source refinements; no source outcome or hand-picked internal address',
        nonclaims='Guard failure does not imply a contrary answer. These are sufficient source preimages, not their full original cover, necessity, a state quotient or an external future theorem.')
    program['id']='source-decision-frontier-'+digest(program)
    component=source.component(DECISION_FRONTIER_LAW,list(source.by),dict(original=p['original_guard']['input']),
        dict(program=program,publication=publication['id'],bundle=bundle['id'],replacement_nodes=list(source.by),
            complete_outputs=source.outputs,observation='Complete regional procedure with a proved conditional policy selection',
            applicability=p['applicability'],future=p['future']))
    result=dict(program=program,component=component,base=base,status='compiled source-returned deciding frontiers',source_evaluations=0,original_model_queries=0)
    result['datasheet']=decision_frontier_datasheet(result)
    return result


def read_decision_cut(guard,values):
    """Internal read of a cut reached by the admitted source-clock executor."""
    from . import joint_correction_support as U, shared_offset_field as J
    value=U.scalar_value(guard['constant'])
    for w,row in guard['rows'].items():
        need(w in values and values[w].shape==tuple(row['shape']),'Missing actual shared cut operand')
        covector=np.asarray([U.scalar_value(q) for q in row['values']],dtype=object).reshape(row['shape'])
        value+=J._read(covector,J._exact(values[w]))
    return dict(cut=guard['id'],prefix=guard['prefix'],lower=U.scalar_text(value),accepted=value>0,
                operands={w:S.stamp(values[w]) for w in guard['rows']})


DECISION_FIBER_LAW='source-deciding-fiber-construction/v1'
_DECISION_FIBER_CHECKED=set()


def decision_fiber_plan(graph,bundle,publication,*,candidates=8,moves=2):
    from . import joint_correction_support as U,original_field_box as F
    from .component_agenda import Spatial
    source=Source(graph);compiled=decision_frontier_program(graph,bundle,publication)
    p=compiled['program'];guard=p['original_guard'];net=Spatial(graph)
    cuts=[c for c in F.separating_cuts(net)['components'] if c['roles']['original']==guard['input']]
    need(len(cuts)==1,'One proved complete original separating cut required')
    cut=cuts[0];need(cut['source_nodes']==list(source.by)[:3],'Complete original prefix clock required')
    lo,hi=[S.array(guard[k]).reshape(guard['shape']) for k in ('lower','upper')]
    row=publication['parent_consumer']['boundary_row']
    weights=[abs(U.scalar_value(q))*(Fraction(float(h))-Fraction(float(l))) for q,l,h in zip(row['values'],lo.ravel(),hi.ravel(),strict=True)]
    order=sorted((i for i,(l,h) in enumerate(zip(lo.ravel(),hi.ravel(),strict=True)) if l<h),key=lambda i:(-weights[i],i))
    need(type(candidates)is int and 0<candidates<=len(order) and type(moves)is int and 0<moves<=candidates,'Admitted source-coordinate investigation counts required')
    plan=dict(source=source.identity,publication=publication['id'],bundle=bundle['id'],program=p['id'],cut=cut,
        candidates=candidates,moves=moves,coordinates=order[:candidates],original_guard=guard,
        nomination='Descending absolute complete original covector times issued original width, then original address. No changed-original outcomes.',
        choice='Farthest exact contextual interval endpoint; upper endpoint on equal distance. Rebind after every accepted move.')
    plan['id']='source-deciding-fiber-plan-'+digest(plan)
    return plan,compiled,net


def decision_fiber(graph,bundle,publication,native,inputs=None,*,candidates=8,moves=2):
    from . import original_field_box as F,shared_offset_field as J
    plan,compiled,net=decision_fiber_plan(graph,bundle,publication,candidates=candidates,moves=moves)
    if inputs is None:return dict(plan=plan,source_evaluations=0,source_prefix_executions=0,original_model_queries=0)
    predicted=execute_regional_program(graph,bundle,inputs,native,expanded=False,deciding=compiled,prefix_only=True)
    if predicted['commitment'] is None:
        return dict(status='unresolved reference decision',plan=plan,prediction=predicted,source_evaluations=0,
                    source_prefix_executions=1,original_model_queries=0)
    source=net.source;port=plan['original_guard']['input'];values={port:J.native_array(inputs[port],source.shape(port))}
    for key in plan['cut']['source_nodes']:
        n=source.by[key];values[key]=net.primitive(n,[values[w] for w in n['inputs']],[net.params[p] for p in n['parameters']])
        need(np.isfinite(values[key]).all(),'Reference cut preparation failed')
    guard=plan['original_guard'];lo,hi=[S.array(guard[k]).reshape(guard['shape']) for k in ('lower','upper')]
    path=F.contextual_fiber_path(net,plan['cut'],{port:values[port]},values[plan['cut']['roles']['cut']],
        lo,hi,plan['coordinates'],moves)
    final={k:J.native_array(v,source.shape(k)).tolist() for k,v in inputs.items()}
    final[port]=S.array(path['constructed']).reshape(path['shape']).tolist()
    proof=dict(plan=plan,path=path,publication=publication['id'],bundle=bundle['id'],
        initial_inputs={k:J.native_array(v,source.shape(k)).tolist() for k,v in inputs.items()},constructed_inputs=final,
        decision_certificate=predicted['commitment'],reference_prefix=predicted['prefix'],
        replacement_nodes=[],complete_outputs=source.outputs,
        applicability='SAME original source box, full original rosters and native context. Every inverse uses the current complete shared original; first separating field preserved.',
        observation='All suffix numerical states and observations equal the starting procedure; source prefix and originals remain actual changed state.',
        future='Unchanged other inlets and no source bypass of the complete cut. All internal refinements/consumers preserved; no external future or state quotient.')
    c=source.component(DECISION_FIBER_LAW,list(source.by),dict(original=port,cut=plan['cut']['roles']['cut']),proof,grain='functional-construction')
    _DECISION_FIBER_CHECKED.add((source.identity,c['id']))
    result=dict(status='constructed source decision fiber',plan=plan,component=c,path=path,inputs=final,
        prediction=dict(winner=predicted['commitment']['winner'],deciding_cut=predicted['commitment']['cut'],
            complete_suffix_equal=True,all_observations_equal=True,earlier_prefix_may_differ=True),
        work=dict(source_prefix_executions=1,reference_prefix_writers=predicted['prefix_writers'],
            reference_cut_writers=3,**path['work']),source_evaluations=0,original_model_queries=0)
    result['datasheet']=decision_fiber_datasheet(result,compiled['datasheet'])
    return result


def authenticate_decision_fiber(graph,bundle,publication,native,component):
    source=Source(graph);source.authenticate(component);key=(source.identity,component['id'])
    need(component.get('law')==DECISION_FIBER_LAW,'Source-fiber constructor required')
    need(component['proof']['publication']==publication['id'] and component['proof']['bundle']==bundle['id'],'Different original family or consumer binding')
    if key not in _DECISION_FIBER_CHECKED:
        p=component['proof'];plan=p['plan']
        expected=decision_fiber(graph,bundle,publication,native,p['initial_inputs'],candidates=plan['candidates'],moves=plan['moves'])
        need(expected.get('component')==component,'Changed contextual inverse or consumer transport')
    return component


def decision_fiber_datasheet(result,base):
    from ..recovered import datasheet as D
    c=result['component'];p=c['proof'];path=result['path']
    refs=list(base['certificates'])+[D.ref_record('contextual-path',path['id'],digest(path),'Exact inverse intervals rebound to each actual preceding original'),
        D.ref_record('separating-cut',p['plan']['cut']['id'],digest(p['plan']['cut']),'Source incidence proves the complete original cut; no observer or refusal bypass'),
        D.ref_lean('original-inverse',['AtlasMechanics.Recovered.OrderedNativeReturn.prepared_coordinate_preimage',
            'AtlasMechanics.Recovered.OrderedNativeReturn.original_slice_iff','AtlasMechanics.Recovered.OrderedNativeReturn.contextual_original_region'],
            '86a23b10b9b49f6ec188b1c3a28f05c0b6cb710b','proofs/lean/AtlasKernel/Discovery/InternalCommunication.lean',
            '7902bf99397e6eb52fe2e0017ffb75fde6ed06f7c832cd60555d213ed6e45353','iff',role='Exact native inverse with the current shared original context'),
        D.ref_lean('suffix-preservation',['AtlasMechanics.Recovered.OrderedRoundingImage.constant_cut_region',
            'AtlasMechanics.Recovered.OrderedRoundingImage.prefix_preserves_determinacy'],
            '86a23b10b9b49f6ec188b1c3a28f05c0b6cb710b','proofs/lean/AtlasKernel/Consumer/NativeRegion.lean',
            '4f7a7489fc48734933cddf424b92a87f8858047b4801699d9208128b2de7c889','iff',role='Each exact shared-cut equality transports the complete suffix; transitivity composes the path')]
    return D.issue(D.entry(name=c['id'],kind='source-deciding-fiber-construction',grain='functional',
        partition='Contextual original preimage construction composed with a complete suffix and decision certificate',
        subject=dict(source=c['source'],program=p['plan']['program']),source=dict(domain=p['plan']['original_guard'],semantics=p['applicability']),
        admission=dict(grade='iff',statement='Each current-context interval exactly characterizes its coordinate replacements preserving the retained field within the original box; the chosen path is one admitted construction.',
            certificates=['contextual-path','original-inverse','separating-cut'],refusal_meaning='A singleton inverse permits no nontrivial change on that slice; it does not exclude a coupled original move.'),
        observable_state=[dict(consumer_class='complete source suffix',consumer_kind='interface',grade='exact',
            required_state='Entire separating numerical field and unchanged other inlets; earlier originals/prefix state remain actual',certificates=['separating-cut','suffix-preservation','contextual-path'])],
        update_law=dict(kind='context-rebound original substitution',statement=path['guarantee'],certificates=['contextual-path']),
        future_contract=dict(statement=p['future'],scope='Same enclosing source and internal successors'),
        premises=list(base['premises'])+[dict(id='source-inverse',status='discharged',statement='Owned prepared-coordinate/native-suffix inverse and common-context intersection; every later original is the preceding constructed state'),
            dict(id='other-inlets',status='carried',statement='The complete source suffix requires its unchanged original rosters and native call context')],
        certificates=refs,arithmetic=dict(semantics='Native finite-word inverse with RNE ties, actual ordered products/prefixes, stored normalization and canonical rectified zero'),
        nonclaims=[path['scope'],'No zero real/native discrepancy, full box winner, external future or smallest sufficient state.'],
        provenance=dict(producer='decision_fiber',owner='atlas_tools.construct.decision_families',date='2026-11-06')))


def decision_frontier_datasheet(result):
    from ..recovered import datasheet as D
    p=result['program'];base=result['base']['datasheet']
    certs=list(base['certificates'])+[D.ref_lean('complete-cut',[
        'AtlasMechanics.Recovered.JoinedControllerPullback.telescope',
        'AtlasMechanics.Recovered.JoinedControllerPullback.complete_lower',
        'AtlasMechanics.Recovered.JoinedControllerConsumer.strict_observation',
        'AtlasMechanics.Recovered.JoinedControllerPullback.ordered_rival_condition'],
        '1e8eca40a9d07a91e5a5b41eb691af483ecb946c','proofs/lean/AtlasKernel/Consumer/SignedRead.lean',
        'bb9672d2a791b340f29a294038a41fc8f4786bd30880e5ed2694fea7f54d07fa','sufficient',
        role='Complete suffix telescope and strict ordered observation; local source-bound minorants and complete shared cut are binding premises'),
        D.ref_record('frontier-program',p['id'],digest(p),'Source-nominated complete refinement cuts and exact signed read coefficients')]
    return D.issue(D.entry(name=p['id'],kind='source-returned-deciding-procedure',grain='functional',
        partition='Whole recovered refinements followed by a source-certified policy commitment and complete retained observers',
        subject=dict(source=p['source'],publication=p['publication']),
        source=dict(domain=p['original_guard'],semantics='Actual original-clock prefix generates every guard operand; complete source continues for protected observations'),
        admission=dict(grade='sufficient',statement=p['decision'],certificates=['complete-cut','retained-rivals','issued-ranges','frontier-program'],
            refusal_meaning='A nonpositive cut read is unresolved and uses the original selector; outside the original/native/roster contract is unsupported.'),
        observable_state=[dict(consumer_class='complete ordered policy',consumer_kind='choice',grade='sufficient',
            required_state='One actual complete cut, original membership, full rival exclusions and original tie order',certificates=['complete-cut','retained-rivals']),
            dict(consumer_class='all other observations and successors',consumer_kind='interface',grade='exact',
            required_state='Entire inherited numerical source state and source clock; no guard scalar substitutes for it',certificates=['regional-response','retained-rivals'])],
        update_law=dict(kind='ordered source deciding guards',statement=p['law_account']+'; '+p['decision'],certificates=['complete-cut','frontier-program']),
        future_contract=dict(statement=p['future'],scope='Complete same-procedure execution; no early external emission, reduced state or global history warranty'),
        premises=list(base['premises'])+[dict(id='complete-cut-proof',status='discharged',statement='Every issued shared use is joined and the exact cut covectors telescope to the inherited original proof'),
            dict(id='actual-cut-realization',status='carried',statement='Only the original-input executor may supply cut values; conditional cut predicates alone do not enumerate their original preimages')],
        certificates=certs,arithmetic=dict(semantics='Exact rational guard reads of actual stored source values; all inherited native and nonlinear allowances retained'),
        nonclaims=[p['nonclaims'],'No new mathematical theorem: source-specific assembly of owned Lean implications.'],
        provenance=dict(producer='decision_frontier_program',owner='atlas_tools.construct.decision_families',date='2026-11-06')))


def execute_regional_program(graph, bundle, inputs, native, *, expanded=False, deciding=None, prefix_only=False):
    """Execute the derived procedure from ONE original, never free profiles.

    The complete source clock is retained. Constant response branches only
    replace their own max operation. All upstream products, sums, nonlinear
    calls and observers retain their native context and their exact expansion.
    """
    from . import shared_offset_field as J, ordered_native_return as O
    result=regional_program(graph,bundle);p=result['program'];source=Source(graph)
    need(type(expanded)is bool,'Explicit Boolean expansion required')
    need(type(prefix_only)is bool and (not prefix_only or deciding is not None),'Prefix mode requires a deciding program')
    if deciding is not None:
        dp=deciding['program']
        need(dp['source']==source.identity and dp['base_program']==p['id'] and dp['bundle']==bundle['id']
             and dp['id']=='source-decision-frontier-'+digest({k:v for k,v in dp.items() if k!='id'}),'Different source deciding contract')
        guard_at={g['prefix']:g for g in dp['guards']};last_guard=dp['guards'][-1]['prefix']
    else:guard_at={};last_guard=None
    cut_reads=[];committed=None
    need(isinstance(inputs,dict) and set(inputs)==set(source.inputs),'All and only complete originals required')
    values={k:J.native_array(v,source.shape(k)) for k,v in inputs.items()}
    guard=p['original_guard'];lo,hi=[S.array(guard[k]).reshape(guard['shape']) for k in ('lower','upper')]
    need(np.all(lo<=values[guard['input']]) and np.all(values[guard['input']]<=hi),'Original is outside the issued box')
    for d in p['decisions']:
        need(S.ordered(values[d['roster']],d['complete_rivals']+1)==list(range(d['complete_rivals']+1)),
             'The issued original family requires its full ascending roster')
    native.context();need(NP.host_matches(bundle['runtime']['key']),'Issued original-range runtime differs')
    account=J.recover(graph);params={k:S.array(v).reshape(v['shape']) for k,v in source.parameters.items()}
    installed=J.NativeInstallation(graph,account,native,expanded)
    responses={m['node']:m for m in p['response_fields']};choices={d['node']:d for d in p['decisions']}
    stages={c['roles']['hidden']:c for c in account['finite_stages']};controls=[];tests=[];preparations=[]
    costs=dict(source_writer_returns=0,original_model_queries=0,new_original_acquisitions=0,
               positive_response_copies=0,zero_response_writes=0,unresolved_response_tests=0,
               retained_sigmoid_values=0,preparation_parameter_values=0)
    for node in graph['nodes']:
        key=node['id']
        if key in responses:
            m=responses[key];z=values[m['argument']].ravel()
            out=np.zeros(z.size,dtype='f4');out[m['positive']]=z[m['positive']]
            out[m['unresolved']]=np.maximum(z[m['unresolved']],np.float32(0))
            values[key]=out.reshape(m['shape'])
            costs['positive_response_copies']+=len(m['positive']);costs['zero_response_writes']+=len(m['zero'])
            costs['unresolved_response_tests']+=len(m['unresolved'])
            tests.extend(dict(node=key,argument=m['argument'],coordinate=i,value=float(z[i]),positive=bool(z[i]>0),
                              returned=float(out[i])) for i in m['unresolved'])
            if key in stages and expanded:
                law=J.pooled_preparation(graph,stages[key],values);preparations.append(law)
                costs['preparation_parameter_values']+=law['parameter_preparation_values']
        elif key in choices:
            d=choices[key];c=installed.selectors[key]
            retained=[committed['winner']] if committed is not None and key==dp['selector'] else d['retained']
            reduced=np.full(source.shape(d['roster']),-1,dtype='f4');reduced.ravel()[:len(retained)]=retained
            values[key],selection=O.source_selection(graph,{d['prepared']:values[d['prepared']]},c,reduced,expanded=expanded)
            # dominated_first_max transports this SAME selected index to the
            # original complete roster. Probability still consumes every row.
            selection['retained_roster']=selection['roster'];selection['roster']=list(range(d['complete_rivals']+1))
            selection['original_region_transport']=dict(program=p['id'],original_guard=guard['id'],
                anchor=d['anchor'],excluded=d['excluded'],source_bound='strict shared-source margins in issued bundle',
                declaration='AtlasMechanics.Recovered.ScoreOrderObservation.dominated_first_max')
            if committed is not None and key==dp['selector']:
                selection['source_cut_certificate']=dict(committed)
                selection['original_region_transport']['deciding_program']=dp['id']
            installed.selected.append(selection);installed.selection_records[key]=selection
        else:
            with np.errstate(all='ignore'):installed.step(node,values,params)
        need(np.isfinite(values[key]).all(),'Regional source nonfinite return at '+key)
        costs['source_writer_returns']+=1
        if node['kind']=='sigmoid':costs['retained_sigmoid_values']+=int(values[key].size)
        if key in guard_at and committed is None:
            cut=read_decision_cut(guard_at[key],values);cut_reads.append(cut)
            if cut['accepted']:committed=dict(cut,winner=dp['winner'],program=dp['id'])
        for c in account['finite_stages']:
            r=c['roles']
            if key==r['response']:
                controls.append(dict(component=c['id'],prior=S.stamp(values[r['prior']]),returned=S.stamp(values[key]),
                    hidden=S.pack(values[r['hidden']]),gain=S.pack(values[r['gain']]),offset=S.pack(values[r['offset']]),
                    shared_bank=S.stamp(values[r['bank']]),proposal=S.stamp(values[r['proposal']])))
        if prefix_only and (committed is not None or key==last_guard):
            return dict(status='certified source-prefix policy' if committed else 'unresolved source-prefix policy',
                program=dp,component=deciding['component'],datasheet=deciding['datasheet'],cuts=cut_reads,commitment=committed,
                prefix=key,prefix_writers=costs['source_writer_returns'],source_prefix_executions=1,source_evaluations=0,
                original_model_queries=0,final_scores_read=False,complete_observations=False,costs=costs,
                scope='Actual original prefix plus issued complete suffix proof; no complete state/value return or external future claim')
    result.update(status='executed conditional original-box procedure',originals={k:S.stamp(values[k]) for k in source.inputs},
        outputs={p:S.pack(values[w]) for p,w in source.outputs.items()},remaining_tests=tests,
        controllers=controls,preparation=preparations,selection=installed.selected,probabilities=installed.normalized,
        trace={k:(S.pack(values[k]) if expanded else S.stamp(values[k])) for k in source.by},costs=costs,
        source_evaluations=1,source_refusal=False,
        scope='One execution checks the implementation; the conditional uniform law comes from the issued source ranges and proofs. No new original regime or full box winner is certified.')
    result['datasheet']=regional_datasheet(result)
    if deciding is not None:
        result.update(program=dp,component=deciding['component'],datasheet=deciding['datasheet'],
            cuts=cut_reads,commitment=committed,status='executed source-returned deciding procedure',
            scope='Source-derived sufficient policy condition composed with the complete numerical procedure. '
                  'Both value outputs, all probabilities, full source state and refusal clock remain; no full box cover or external future claim.')
    return result


def regional_datasheet(result):
    from ..recovered import datasheet as D
    p=result['program']
    certs=[D.ref_lean('regional-response',['AtlasMechanics.Recovered.JoinedNativeReadout.regional_response_eq'],
        '345bee01077b323155eb729003ffb622d8ea0530','proofs/lean/AtlasKernel/Consumer/ControllerResponse.lean','9655ed9ab4bacd6ebc0a35657bcaf795878b6913f0f88e352b6d31ca5eb89788','iff',
        role='Known response branches agree under the source-uniform range premises; native words need the separate primitive contract'),
        D.ref_lean('retained-rivals',['AtlasMechanics.Recovered.ScoreOrderObservation.dominated_first_max'],
        '345bee01077b323155eb729003ffb622d8ea0530','proofs/lean/AtlasKernel/Decisions/NormalizedObservation.lean','48efc8f446bc908f6d146003e94590b67d048707835e0f9a3d1c0d48f9280f34','iff',
        role='Complete first-maximum from retained comparisons and original-domain strict exclusions'),
        D.ref_record('issued-ranges',p['bundle'],p['bundle'].removeprefix('original-box-repair-'),
                     'Immutable source-uniform bounds with their original source/runtime premises; failed aggregate winner is not promoted'),
        D.ref_record('regional-program',p['id'],digest(p),'Source-nominated response partition, shared controllers and complete consumer expansion')]
    return D.issue(D.entry(name=p['id'],kind='conditional-original-source-program',grain='functional',
        partition='Original preparation, source-connected controller chain and complete policy/value observers',
        subject=dict(source=p['source'],program=p['id']),
        source=dict(domain=p['original_guard'],semantics='ONE original generates all controls, products, prefixes and consumers on the retained source clock',
                    bindings=dict(source_nodes=p['source_nodes'],observations=p['observations'])),
        admission=dict(grade='iff',statement=p['observation'],certificates=['regional-response','retained-rivals','issued-ranges'],
            refusal_meaning='Outside this original box/roster/native contract is unsupported by this component; it is not a claim that the source refuses. Preserve the first source guard within its execution.'),
        observable_state=[dict(consumer_class=k,consumer_kind='interface',required_state='Complete ordered numerical state and original context',
            grade='exact',certificates=['regional-response','retained-rivals']) for k in p['observations']],
        update_law=dict(kind='causal conditional response procedure',statement='; '.join(c['law'] for c in p['controllers']),
                       certificates=['regional-response','regional-program']),
        future_contract=dict(statement=p['future'],scope='Same-parent numerical procedure; no reduced-state or global external future theorem'),
        premises=[dict(id='source-ranges',status='carried',statement='Issued source-uniform ranges and every numerical enclosure premise; not established by the finite replay'),
            dict(id='original-membership',status='discharged' if 'outputs' in result else 'carried',statement=p['applicability']),
            dict(id='native-context',status='carried',statement='Exact primitive order, full reduction extent, elementary calls and inherited short/strided call-context obligations'),
            dict(id='joint-regime-realization',status='open',statement=p['unresolved']),
            dict(id='external-history',status='carried',statement=p['future'])],
        certificates=certs,arithmetic=dict(semantics='Native source stores unchanged except exact canonical-zero/positive response substitutions; real equalities and native bit correspondence remain distinct'),
        nonclaims=['Three unresolved response signs alone do not determine the decision.',
            'No independent assignment or attainability of controls, prefix cells or native contact intervals.',
            'No new original witness, constant box winner, complete atlas, cross-source discovery or global stopping claim.'],
        provenance=dict(producer='regional_program',owner='atlas_tools.construct.decision_families',date='2026-11-06')))


def nominate(graph, record):
    N.verify(graph, record)
    source = Source(graph)
    # This reuses the exact full-inlet obstruction, and requires its inlet to be original.
    for law in record['coefficient_reads'].values():
        if law.get('inlet') in source.inputs and law.get('witness'):
            return law
    raise ValueError('No paid source-origin coefficient obstruction supplies an original carrier')


def carrier(graph, record):
    law=nominate(graph,record);w=law['witness']
    d=np.zeros(law['input_shape']);d.reshape(law['groups'],-1)[w['group'],w['sites']]=w['displacement']
    body=dict(source=Source(graph).identity, original=law['inlet'], shape=law['input_shape'],
        direction=d.tolist(), coefficients=law['complete_columns_sha256'], witness=w,
        parameter='t is a finite binary32 word; original x=t*direction exactly; all other entries zero',
        nomination='first source-origin exact mean-factorization obstruction in the canonical record')
    return dict(id='source-carrier-'+digest(body),**body)


def derive(graph,record,*,domain=('0','2'),depth=6,K=32768,on_cell=None):
    """A finite full queue: accepted cells or explicitly unresolved terminal cells.

    Splits restrict the original variable. They never vary lifted controls independently.
    """
    need(type(depth)is int and 0<=depth<=12 and type(K)is int and 1<=K<=131072,'Invalid finite family budget')
    need(len(domain)==2,'Expected one original interval')
    low,high=map(Fraction,domain);need(low<high,'Nontrivial original domain required')
    binding=Binding(graph); c=carrier(graph,record)
    queue=deque([(low,high,0)]);accepted=[];unresolved=[];attempts=[]
    t0=perf_counter()
    while queue:
        lo,hi,level=queue.pop()
        try:r=binding.enclose(c['direction'],lo,hi,K=K)
        except (ValueError,FloatingPointError) as e:
            need(isinstance(e,Refusal) or str(e) in ('Nonfinite source enclosure',
                'Logistic interval outside admitted finite exp class'),
                'Unexpected family implementation failure: '+str(e))
            r=dict(source=binding.source.identity,interval=[str(lo),str(hi)],accepted=False,
                   refusal=dict(type=type(e).__name__,message=str(e)),cuts={},decisions=[])
        r.update(level=level,carrier=c['id'],method=VERSION)
        r['id']='source-family-'+digest({k:v for k,v in r.items() if k!='seconds'})
        summary=dict(id=r['id'],interval=r['interval'],level=level,accepted=r['accepted'],
            winners=[d['winner'] for d in r['decisions']],seconds=r.get('seconds',0),refusal=r.get('refusal'))
        attempts.append(summary)
        if r['accepted']:accepted.append(r)
        elif level==depth:unresolved.append(r)
        else:
            mid=(lo+hi)/2;queue.append((mid,hi,level+1));queue.append((lo,mid,level+1))
        if on_cell:on_cell(r,summary,len(queue))
    width=sum((Fraction(r['interval'][1])-Fraction(r['interval'][0]) for r in accepted),Fraction(0))
    body=dict(schema=VERSION,source=binding.source.identity,map=record['id'],carrier=c,domain=[str(low),str(high)],
        depth=depth,K=K,accepted=accepted,unresolved=unresolved,attempts=attempts,
        coverage=dict(parameter_width=str(width),declared_width=str(high-low),fraction=str(width/(high-low)),
                      source_domain_measure='none; length only in this explicitly declared one-dimensional carrier'),
        binding=binding.binding,premises=binding.premises,queue='complete',
        observations=dict(decision='all ordered rivals',scores='complete interval coordinates',
            raw_and_bounded_value='same original family, separate ranges',probabilities='exact source execution retained; no regional probability accuracy claim'),
        future='all source-internal updates retained; no external game-transition or reduced-state future warranty')
    body['id']='source-family-atlas-'+digest(body)
    body['seconds']=perf_counter()-t0
    return body


def hierarchy(graph, network, atlas):
    """Compose admitted family views using existing source incidence and field chains."""
    N.verify(graph,network);s=Source(graph)
    need(atlas['source']==s.identity and atlas['map']==network['id'],'Source/map family mismatch')
    base={c['id']:c for c in network['components']}; views=[];seen=set()
    def add(label,nodes,constituents):
        order=s.ordered(nodes);key=tuple(order)
        if key in seen:return
        seen.add(key)
        proof=dict(family_atlas=atlas['id'],carrier=atlas['carrier']['id'],
            families=[x['id'] for x in atlas['accepted']],
            law='One shared original and source-ordered native images through complete controller/proposal/read composition',
            interfaces='Incoming and outgoing cut values are restrictions of the SAME original trajectory and family',
            free_port_reuse=False, exact_expansion=True,
            observation='Complete numerical execution retained; regional decision/value guarantees only as recorded',
            future=atlas['future'],constituents=constituents,
            owners=['AtlasMechanics.Recovered.SourceField.source_field',
                'AtlasMechanics.Recovered.SourceDecisionFamily.shared_affine_gap',
                'AtlasMechanics.Recovered.SourceDecisionFamily.joined_observations',
                'AtlasMechanics.Recovered.OrderedRoundingImage.ordered_sum_enclosure',
                'T2-T4 binary32 contacts, affine forms and native interval intersection'])
        c=s.component('functional-law/source-family-composition/v1',order,{},proof,grain='family-composition')
        views.append(dict(label=label,component=c))
    for ci,ch in enumerate(network['field_chains']):
        prefix=[]
        for j,identity in enumerate(ch['components']):
            c=base[identity];prefix.append(identity)
            add(f'chain {ci+1}, refinement {j+1}',c['source_nodes'],[identity])
            root=c['boundary']['outputs'][-1]
            add(f'chain {ci+1}, original through refinement {j+1}',s.cone([root]),list(prefix))
        add(f'chain {ci+1}, complete internal field',ch['source_nodes'],ch['components'])
        tail=s.cone(list(s.outputs.values()),[ch['output']])
        add(f'chain {ci+1}, joined complete consumers',tail,ch['components'])
    add('complete original-to-policy/value family',list(s.by),[v['component']['id'] for v in views])
    return dict(source=s.identity,atlas=atlas['id'],views=views,
        coverage=dict(source_operations=len(s.by),enclosed_operations=len(atlas['binding'])-sum(
            b['account']=='complete ordered consumer' for b in atlas['binding']),
            ordered_consumers=sum(b['account']=='complete ordered consumer' for b in atlas['binding']),
            higher_grain_views=len(views),internal_refinements=sum(c['rounds'] for c in network['field_chains']),
            original_family_coverage=atlas['coverage']),
        law='Family contracts compose by common-source restriction; arbitrary states in cut hulls are not admitted')


def _body(record):
    return {k:v for k,v in record.items() if k not in ('id','seconds')}


def authenticate(graph, atlas):
    s=Source(graph)
    need(atlas.get('source')==s.identity,'Family source identity differs')
    need(atlas.get('schema')==VERSION and atlas.get('id')=='source-family-atlas-'+digest(_body(atlas)),
         'Family atlas content or method changed')
    for c in atlas['accepted']+atlas['unresolved']:
        need(c['id']=='source-family-'+digest(_body(c)),'Family certificate content changed')
    return s


def family(graph,atlas,key):
    authenticate(graph,atlas)
    matches=[r for r in atlas['accepted'] if r['id']==key]
    need(len(matches)==1,'Choose an admitted family identity; an unresolved interval is not a certificate')
    return matches[0]


def verify_cell(graph,atlas,key):
    """Re-derive a supplied certificate. Self hashes are never mathematical proof."""
    old=family(graph,atlas,key);b=Binding(graph)
    if old.get('proof_grade')=='complete finite native-word cover':
        from .family_repair import native_cover
        proof=native_cover(b,atlas['carrier']['direction'],*old['interval'])
        need(len(proof['accepted'])==1,'Replayed native cover has a different decision partition')
        now=proof['accepted'][0]
        now['seconds']=proof['seconds']
        need(now['native_stream_sha256']==old['native_stream_sha256'],'Native source/transition stream differs')
    else:
        now=b.enclose(atlas['carrier']['direction'],*old['interval'],K=atlas['K'],
            source_order=old.get('repair')=='ordered-linear-contacts/v1')
    need(now['accepted'],'Family decision proof did not replay')
    need([d['winner'] for d in now['decisions']]==[d['winner'] for d in old['decisions']],
         'Replayed source decisions differ')
    # Permit another compliant reduction order to produce a different enclosure;
    # it must still imply every claimed bound. No tolerance silently weakens it.
    for port,x in old['outputs'].items():
        y=now['outputs'][port]
        need(np.all(np.asarray(y['lower'])>=x['lower']) and np.all(np.asarray(y['upper'])<=x['upper']),
             'Replayed output enclosure does not imply the issued interval')
    return dict(status='verified',family=key,source=atlas['source'],seconds=now['seconds'],
        proof_grade=old.get('proof_grade','uniform common-source enclosure'),
        complete_rivals=[d['complete_rivals'] for d in now['decisions']],premises=now['premises'])


def admit(graph,atlas,key,parameter):
    r=family(graph,atlas,key); t=Fraction(parameter)
    need(Fraction(float(np.float32(float(t))))==t,'Parameter must be an exact finite binary32 word')
    lo,hi=map(Fraction,r['interval']);need(lo<=t<=hi,'Original outside the admitted family')
    s=Source(graph);c=atlas['carrier'];need(c['source']==s.identity,'Carrier/source mismatch')
    d=np.asarray(c['direction'],dtype='float32');x=np.multiply(d,np.float32(float(t)),dtype='float32')
    original={c['original']:x.tolist()}
    for n in graph['nodes']:
        if n['kind']=='ordered_argmax':
            i=n['inputs'][1];need(i in s.inputs,'Non-original roster unsupported')
            count=int(np.prod(s.shape(n['inputs'][0])))
            need(s.shape(i)==[count],'Roster extent mismatch')
            original[i]=list(range(count))
    need(set(original)==set(s.inputs),'Unbound original family input')
    return original


def compose_family(graph,atlas,plan,keys,family_id):
    r=family(graph,atlas,family_id);s=Source(graph)
    need(plan['atlas']==atlas['id'] and plan['source']==s.identity,'Family plan belongs to another source/atlas')
    by={v['component']['id']:v['component'] for v in plan['views']}
    need(isinstance(keys,list) and keys and len(keys)==len(set(keys)) and set(keys)<=by.keys(),'Unknown/repeated family component')
    components=[s.authenticate(by[k]) for k in keys]
    for c in components:
        need(c['proof']['family_atlas']==atlas['id'] and family_id in c['proof']['families'],
             'Components do not share the admitted original family')
    used=set()
    for c in components:
        need(not used.intersection(c['source_nodes']),'Overlapping family views; select an executable frontier')
        used.update(c['source_nodes'])
    components += [N.R.elementary(s,w) for w in s.by if w not in used]
    # Existing frontier rejects overlapping executable replacements and retains every other source node.
    frontier=s.frontier(components)
    return dict(source=s.identity,atlas=atlas['id'],family=family_id,frontier=frontier,
        native='unchanged source primitive expansion',shared_assignment=atlas['carrier']['id'],
        premise='Every incoming cut is the actual shared original trajectory; independent cut hull states refused',
        observation=[dict(winner=d['winner'],rivals=d['complete_rivals']) for d in r['decisions']],future=atlas['future'])


def execute_family(graph,atlas,key,parameter):
    inputs=admit(graph,atlas,key,parameter);r=family(graph,atlas,key)
    case=dict(id='family-original-'+digest(inputs),inputs={k:S.T.packed(np.asarray(v).ravel().tolist(),'f32') for k,v in inputs.items()})
    out=S.native(graph,[case]);actual=out['cases'][0]['outputs']
    for port,wire in graph['outputs'].items():
        v=S.array(actual[port]).astype(float)
        if port in r['outputs']:
            box=r['outputs'][port]
            need(np.all(v>=box['lower']) and np.all(v<=box['upper']),'Native execution left the certified output image')
        for decision in r['decisions']:
            if wire==decision['node']:need(int(v[0])==decision['winner'],'Native selection contradicted the family')
    return dict(source=atlas['source'],family=key,parameter=str(Fraction(parameter)),inputs=inputs,
        execution=out,guarantee='Present complete decision and value ranges; unchanged actual internal state',future=atlas['future'])


def compare_families(graph,atlas,left,right):
    """Compare two original assignments; regional evidence remains separate from point evaluation."""
    need(isinstance(left,dict) and set(left)=={'family','parameter'} and
         isinstance(right,dict) and set(right)=={'family','parameter'},'Two family/parameter requests required')
    a=admit(graph,atlas,left['family'],left['parameter'])
    b=admit(graph,atlas,right['family'],right['parameter'])
    account=N.compare(graph,N.recover(graph),a,b)
    need(not account['unaccounted_decision_reads'],'Incomplete finite consumer account')
    for request,side in ((left,'left'),(right,'right')):
        cert=family(graph,atlas,request['family'])
        for port,box in cert['outputs'].items():
            v=S.array(account[side]['outputs'][port]).astype(float)
            need(np.all(v>=box['lower']) and np.all(v<=box['upper']),'Finite account outside issued family')
        need([x['winner'] for x in account[side]['complete_decisions']]==[x['winner'] for x in cert['decisions']],
             'Finite account contradicts issued family')
    return dict(source=atlas['source'],left=left,right=right,complete_account=account,
        scope='Regional family conditions plus complete owned finite change; mixed contributions retain their shared source')


def inspect_atlas(atlas,plan):
    regions=[]
    for c in sorted(atlas['accepted'],key=lambda c:Fraction(c['interval'][0])):
        decision=[d['winner'] for d in c['decisions']]
        if regions and regions[-1]['decisions']==decision and Fraction(regions[-1]['interval'][1])==Fraction(c['interval'][0]):
            regions[-1]['interval'][1]=c['interval'][1];regions[-1]['members'].append(c['id'])
        else:regions.append(dict(interval=list(c['interval']),decisions=decision,members=[c['id']]))
    if atlas.get('repair'):
        from .family_repair import parameter
        regions=[dict(interval=[str(parameter(r['low'])),str(parameter(r['high']))],
            decisions=r['winners'],members=r['certificates'],word_interval=[r['low'],r['high']])
            for r in atlas['guard']['regions']]
    return dict(source=atlas['source'],id=atlas['id'],carrier=atlas['carrier'],domain=atlas['domain'],
        **(dict(condition=atlas['guard'],repair=atlas['repair']) if atlas.get('repair') else {}),
        regions=regions,region_scope=('Complete admitted native-word cover; no real-interval extension of atoms'
            if atlas.get('repair') else 'Unions of adjacent proved cells, not maximal connected regions'),
        families=[dict(id=c['id'],interval=c['interval'],decisions=[d['winner'] for d in c['decisions']],
            weakest_margin=min(m[0] for d in c['decisions'] for i,m in enumerate(d['margins']) if i!=d['winner']),
            unresolved_response_tests=sum(x.get('response_guards',{}).get('unresolved',0) for x in c['cuts'].values()),
            proof_grade=c.get('proof_grade','uniform common-source enclosure'))
            for c in atlas['accepted']],
        unresolved=[dict(id=c['id'],interval=c['interval'],refusal=c.get('refusal'),
            open_comparisons=[len(d['failed']) for d in c['decisions']]) for c in atlas['unresolved']],
        components=[dict(id=v['component']['id'],label=v['label'],operations=len(v['component']['source_nodes']),
            boundary=v['component']['boundary']) for v in plan['views']],
        coverage=plan['coverage'],queue=atlas['queue'],observations=atlas['observations'],premises=atlas['premises'],
        future=atlas['future'])


# ---------------------------------------------------------------- the fiber-guard atlas of a cut along a slice
# A2 lane SLICE (2026-11-08). New entry points only; every function above is unchanged.
FIBER_ATLAS_LAW = 'source-cut-fiber-atlas/v1'
FIBER_ATLAS_PROOF = [
    'AtlasMechanics.Recovered.SliceFiberAtlas.row_oriented',
    'AtlasMechanics.Recovered.SliceFiberAtlas.cut_ends_const',
    'AtlasMechanics.Recovered.SliceFiberAtlas.chart_read',
    'AtlasMechanics.Recovered.SliceFiberAtlas.atlas_read',
    'AtlasMechanics.Recovered.SliceFiberAtlas.atlas_overlap',
    'AtlasMechanics.Recovered.SliceFiberAtlas.atlas_guard_iff',
    'AtlasMechanics.Recovered.SeparatingCutFibers.guard_iff',
    'AtlasMechanics.Recovered.SeparatingCutFibers.regime_change_changes_cut',
    'AtlasMechanics.Recovered.SliceIncidence.unread_row_const',
    'AtlasMechanics.Recovered.CarrierStemChain.bnChain_monotone',
    'AtlasMechanics.Recovered.CarrierStemChain.bnChain_antitone',
    'AtlasMechanics.Recovered.OrderedNativeReturn.original_slice_iff',
    'AtlasMechanics.Recovered.NormalizedSetDecision.first_max_pair_iff']


def _column(a, dtype):
    from base64 import b64encode
    a = np.ascontiguousarray(np.asarray(a).astype(dtype))
    return dict(dtype=np.dtype(dtype).str, shape=list(a.shape), b64=b64encode(a.tobytes()).decode('ascii'))


def _uncolumn(c):
    from base64 import b64decode
    need(isinstance(c, dict) and set(c) == {'dtype', 'shape', 'b64'}, 'Packed atlas column required')
    return np.frombuffer(b64decode(c['b64']), dtype=np.dtype(c['dtype'])).reshape(c['shape']).copy()


def slice_stem(graph, original, coordinate):
    """The cut rows that read ONE original coordinate, read from the source at a context.

The separating cut is nominated by source incidence (`separating_cuts`). Each cut row
that reads the coordinate reads it once: a fixed native prefix, one variable product,
a fixed native suffix, then the stored normalization and the rectifier. Every other
cut word does not read it and is constant on the slice (`unread_row_const`). The
orientation of each row is the sign of its product weight times the sign of gamma
(`row_oriented`). The context is the supplied original; no task label is read.
"""
    from .original_field_box import separating_cuts
    from .native_preimages import rank as _rank
    S.validate(graph); source = Source(graph)
    cuts = separating_cuts(SimpleNamespace(g=graph, source=source))['components']
    need(len(cuts) == 1, 'One source-nominated complete separating cut required')
    comp = cuts[0]; roles = comp['roles']; port = roles['original']
    by = {n['id']: n for n in graph['nodes']}
    conv, norm, cut = by[roles['affine']], by[roles['normalization']], by[roles['cut']]
    need(conv['kind'] == 'conv2d' and conv['attrs']['dialect'] == 'f32-sequential' and len(conv['parameters']) == 1,
         'An unbiased sequential source convolution is required for this slice form')
    par = {k: S.array(graph['parameters'][k]).reshape(graph['parameters'][k]['shape']) for k in conv['parameters'] + norm['parameters']}
    need(isinstance(original, dict) and set(original) == set(source.inputs), 'Supply the complete original assignment')
    x = np.asarray(original[port], dtype='f4'); raw = np.asarray(original[port])
    need(x.shape == tuple(source.shape(port)) and np.isfinite(x).all() and np.array_equal(raw, x),
         'Exactly stored finite binary32 original required')
    a = conv['attrs']; ci, co, h, w, ker = a['in_channels'], a['out_channels'], a['rows'], a['cols'], a['kernel']; rk = ker // 2
    need(type(coordinate) is int and 0 <= coordinate < x.size, 'In-range flattened original coordinate required')
    plane, sq = divmod(coordinate, h * w); r0, c0 = divmod(sq, w)
    W = par[conv['parameters'][0]].reshape(co, ci, ker, ker)
    padded = np.pad(x.reshape(ci, h, w), ((0, 0), (rk, rk), (rk, rk)))
    order = [(q, u, v) for q in range(ci) for u in range(ker) for v in range(ker)]
    mean, var, gamma, beta = [par[k].reshape(-1) for k in norm['parameters']]
    divisor = np.sqrt(np.add(var, np.float32(norm['attrs']['epsilon']), dtype='f4'))
    need(np.isfinite(divisor).all() and np.all(divisor > 0), 'Positive finite stored normalization divisors required')
    squares = [(r, c) for r in range(h) for c in range(w) if abs(r - r0) <= rk and abs(c - c0) <= rk]
    rows = []
    for ch in range(co):
        for (r, c) in squares:
            terms = [i for i, (q, u, v) in enumerate(order) if q == plane and r + u - rk == r0 and c + v - rk == c0]
            need(len(terms) == 1, 'One occurrence of the coordinate per cut row required')
            j = terms[0]; q, u, v = order[j]
            xv = np.asarray([padded[q2, r + u2, c + v2] for (q2, u2, v2) in order], dtype='f4')
            prod = np.multiply(W[ch].reshape(-1), xv, dtype='f4'); acc = np.float32(0)
            for i in range(j):
                acc = np.add(acc, prod[i], dtype='f4')
            rows.append(dict(channel=ch, square=r * w + c, term=j, prefix=float(acc), weight=float(W[ch, q, u, v]),
                             suffix=[float(z) for z in prod[j + 1:]],
                             orientation=int(np.sign(W[ch, q, u, v]) * np.sign(gamma[ch]))))
    base = S.primitive(cut, [S.primitive(norm, [S.primitive(conv, [x], [par[conv['parameters'][0]]])], [par[k] for k in norm['parameters']])], [])
    flat = [r['channel'] * h * w + r['square'] for r in rows]
    stem = dict(law=FIBER_ATLAS_LAW + '/stem', source=source.identity, component=comp['id'], roles=roles,
                coordinate=coordinate, plane=plane, square=sq, original_shape=list(x.shape), cut_shape=list(base.shape),
                context=dict(port=port, digest=S.stamp(x)['sha256'], coordinate_rank=int(_rank(x.reshape(-1)[coordinate:coordinate + 1])[0]),
                             other_inputs={k: S.stamp(np.asarray(original[k], dtype='f4'))['sha256'] for k in sorted(source.inputs) if k != port}),
                rows=rows, cut_positions=flat, base_cut=_column(base.reshape(-1).view('u4'), '<u4'),
                normalization=dict(mean=[float(z) for z in mean], divisor=[float(z) for z in divisor],
                                   gamma=[float(z) for z in gamma], beta=[float(z) for z in beta]),
                proof=['AtlasMechanics.Recovered.SliceIncidence.unread_row_const', 'AtlasMechanics.Recovered.SliceFiberAtlas.row_oriented',
                       'AtlasMechanics.Recovered.OrderedNativeReturn.prepared_coordinate_preimage'],
                premises=['Actual source operation/order: sequential f32 products and sums, then RN(x-mean), RN(./stored divisor), RN(.*gamma), RN(.+beta), max(.,0)',
                          'RNE binary32 with gradual underflow is monotone; zero signs merged in the numerical rank',
                          'One occurrence of the coordinate per cut row; rows that do not read it are constant on the slice'],
                scope='One original coordinate with every other original coordinate and inlet fixed at the supplied context.')
    check = slice_rows(stem, np.asarray([x.reshape(-1)[coordinate]], dtype='f4'))[0]
    need(np.array_equal(check.view('u4'), base.reshape(-1)[flat].view('u4')), 'Slice rows differ from the authenticated source cut at the context')
    stem['id'] = 'source-slice-stem-' + digest(stem)
    return stem


def _stem_arrays(stem):
    key = stem.get('id')
    cached = _STEM_CACHE.get(key) if key else None
    if cached is None:
        rows = stem['rows']; nrm = stem['normalization']; ch = np.asarray([r['channel'] for r in rows])
        P = np.asarray([r['prefix'] for r in rows], dtype='f4'); A = np.asarray([r['weight'] for r in rows], dtype='f4')
        depth = max(len(r['suffix']) for r in rows)
        T = [(np.asarray([i for i, r in enumerate(rows) if len(r['suffix']) > k]),
              np.asarray([r['suffix'][k] for r in rows if len(r['suffix']) > k], dtype='f4')) for k in range(depth)]
        cached = (P, A, T, *(np.asarray(nrm[k], dtype='f4')[ch] for k in ('mean', 'divisor', 'gamma', 'beta')))
        if key:
            _STEM_CACHE[key] = cached
    return cached


_STEM_CACHE = {}


def slice_rows(stem, words):
    """Every slice row at each binary32 word, in the source's own store order."""
    P, A, T, mean, divisor, gamma, beta = _stem_arrays(stem)
    w = np.asarray(words, dtype='f4').reshape(-1, 1)
    acc = np.add(P[None, :], np.multiply(A[None, :], w, dtype='f4'), dtype='f4')
    for idx, terms in T:
        acc[:, idx] = np.add(acc[:, idx], terms[None, :], dtype='f4')
    y = np.add(np.multiply(np.divide(np.subtract(acc, mean, dtype='f4'), divisor, dtype='f4'), gamma, dtype='f4'), beta, dtype='f4')
    return np.maximum(y, np.float32(0))


def slice_fibers(stem, lower, upper, *, grid=1 << 18, scan=64, chunk=1024, block=1 << 18):
    """Every cut fiber of the slice on the rank interval [lower, upper], from the stem chain alone.

Equal complete row vectors at the two ends of a run make the run one fiber (`cut_ends_const`
over `row_oriented` rows); unequal ends are split until a run is at most `scan` words, which
is then read word by word, so every edge between consecutive ranks is found. No downstream
read and no label is used. Work is bounded by `chunk` grid runs and `block` scanned words.
"""
    from .native_preimages import word as _word
    need(type(lower) is int and type(upper) is int and 0 <= lower <= upper, 'Ordered finite integer rank interval required')
    def rows_at(r):
        return slice_rows(stem, _word(np.asarray(r, dtype='i8'))).view('u4')
    pts = np.unique(np.linspace(lower, upper, min(grid, upper - lower) + 1).astype('i8')); evals = 0; starts = []
    for c0 in range(0, max(1, len(pts) - 1), chunk):
        g = pts[c0:c0 + chunk + 1]; rg = rows_at(g); evals += len(g)
        if len(g) < 2:
            break
        d = np.any(rg[1:] != rg[:-1], axis=1)
        lo, hi, rl, rh = g[:-1][d], g[1:][d], rg[:-1][d], rg[1:][d]
        while len(lo):
            small = hi - lo <= scan
            sl, sh, sr = lo[small], hi[small], rl[small]
            n = (sh - sl).astype('i8'); ends = np.cumsum(n)
            q = 0
            while q < len(n):
                e = int(np.searchsorted(ends, (ends[q - 1] if q else 0) + block, side='right')); e = max(e, q + 1)
                m = n[q:e]; base = np.cumsum(m) - m
                ks = np.repeat(sl[q:e] + 1, m) + (np.arange(int(m.sum()), dtype='i8') - np.repeat(base, m))
                rk = rows_at(ks); evals += len(ks)
                prev = np.empty_like(rk); prev[1:] = rk[:-1]; prev[base] = sr[q:e]
                starts.extend(ks[np.any(rk != prev, axis=1)].tolist()); q = e
            big = ~small; lo, hi, rl, rh = lo[big], hi[big], rl[big], rh[big]
            if not len(lo):
                break
            mid = (lo + hi) // 2; rm = rows_at(mid); evals += len(mid)
            dl = np.any(rm != rl, axis=1); dr = np.any(rh != rm, axis=1)
            lo, hi = np.concatenate([lo[dl], mid[dr]]), np.concatenate([mid[dl], hi[dr]])
            rl, rh = np.concatenate([rl[dl], rm[dr]]), np.concatenate([rm[dl], rh[dr]])
    firsts = np.concatenate([[lower], np.unique(np.asarray(starts, dtype='i8'))]).astype('i8')
    return dict(firsts=firsts, lower=lower, upper=upper, chain_evaluations=evals)


def _consumer_nodes(graph):
    by = {n['id']: n for n in graph['nodes']}
    sel = [n for n in graph['nodes'] if n['kind'] == 'ordered_argmax']; prob = [n for n in graph['nodes'] if n['kind'] == 'ordered_probabilities']
    tanh = [n for n in graph['nodes'] if n['kind'] == 'tanh_f32']
    need(len(sel) == 1 and len(prob) == 1 and len(tanh) == 1 and prob[0]['inputs'] == sel[0]['inputs'],
         'One ordered selector, its probability field and one bounded value are required')
    readers = {}
    for n in graph['nodes']:
        for i in n['inputs']:
            readers.setdefault(i, []).append(n['id'])
    head = by[sel[0]['inputs'][0]]
    while head['kind'] != 'relu':
        head = by[head['inputs'][0]]
    returns = [r for a in graph['nodes'] if a['kind'] == 'add' for r in readers.get(a['id'], []) if by[r]['kind'] == 'relu']
    gains = [n['inputs'][1] for n in graph['nodes'] if n['kind'] == 'broadcast_multiply']
    offsets = [n['inputs'][1] for n in graph['nodes'] if n['kind'] == 'broadcast_add']
    return dict(scores=sel[0]['inputs'][0], roster=sel[0]['inputs'][1], choice=sel[0]['id'], probabilities=prob[0]['id'],
                temperature=prob[0]['attrs']['temperature'], bounded=tanh[0]['id'], raw=tanh[0]['inputs'][0],
                relus=[n['id'] for n in graph['nodes'] if n['kind'] == 'relu'], head=head['id'], returns=returns, gains=gains, offsets=offsets)


def _batched(n, a, p):
    """`spatial_program.primitive` op for op with a leading batch axis (same stores, same order)."""
    F = np.float32; k = n['kind']; s = n['attrs']; x = a[0]; B = x.shape[0]
    if k == 'conv2d':
        ci, co, h, w, ker = [s[z] for z in ('in_channels', 'out_channels', 'rows', 'cols', 'kernel')]; r = ker // 2
        pdl = np.ascontiguousarray(np.pad(x.reshape(B, ci, h, w), ((0, 0), (0, 0), (r, r), (r, r))).transpose(0, 2, 3, 1))
        wt = p[0].reshape(co, ci, ker, ker); y = np.zeros((B, h, w, co), F); tmp = np.empty_like(y)
        for channel in range(ci):
            for row in range(ker):
                for col in range(ker):
                    np.multiply(pdl[:, row:row + h, col:col + w, channel, None], wt[None, None, None, :, channel, row, col], out=tmp, dtype=F)
                    np.add(y, tmp, out=y)
        y = np.ascontiguousarray(y.transpose(0, 3, 1, 2))
        if len(p) > 1:
            y = np.add(y, p[1].reshape(1, co, 1, 1), dtype=F)
    elif k == 'eval_batch_norm':
        c, h, w = s['channels'], s['rows'], s['cols']; mu, vr, ga, be = [z.reshape(1, c, 1, 1) for z in p]
        y = np.add(np.multiply(np.divide(np.subtract(x.reshape(B, c, h, w), mu, dtype=F), np.sqrt(np.add(vr, F(s['epsilon']), dtype=F)), dtype=F), ga, dtype=F), be, dtype=F)
    elif k == 'relu':
        y = np.maximum(x, F(0))
    elif k == 'add':
        y = np.add(x, a[1], dtype=F)
    elif k == 'spatial_mean':
        x = x.reshape(B, s['channels'], -1); y = np.zeros((B, s['channels']), F)
        for i in range(x.shape[2]):
            y = np.add(y, np.ascontiguousarray(x[:, :, i]), dtype=F)
        y = np.divide(y, F(x.shape[2]), dtype=F)
    elif k == 'linear':
        rows, cols, out = s['rows'], s['cols'], s['out']
        x = x.reshape(B, rows, cols); w = p[0].reshape(out, cols); y = np.zeros((B, out, rows), F)
        for i in range(cols):
            y += np.multiply(w[None, :, i, None], x[:, None, :, i], dtype=F)
        y = np.add(y, p[1].reshape(1, -1, 1), dtype=F).transpose(0, 2, 1)
    elif k == 'slice':
        y = np.ascontiguousarray(x.reshape(B, -1)[:, s['start']:s['start'] + s['length']])
    elif k == 'sigmoid':
        with np.errstate(over='ignore'):
            y = np.divide(F(1), np.add(F(1), np.exp(-np.ascontiguousarray(x)), dtype=F), dtype=F)
    elif k == 'broadcast_multiply':
        y = np.multiply(x.reshape(B, *n['shape']), a[1].reshape(B, s['channels'], 1, 1), dtype=F)
    elif k == 'broadcast_add':
        y = np.add(x.reshape(B, *n['shape']), a[1].reshape(B, s['channels'], 1, 1), dtype=F)
    elif k == 'reshape':
        y = x.reshape(B, -1).copy()
    elif k == 'gather':
        y = x.reshape(B, -1)[:, s['indices']]
    elif k == 'tanh_f32':
        y = np.tanh(np.ascontiguousarray(x))
    else:
        raise ValueError(k)
    return np.ascontiguousarray(y.reshape(B, *n['shape']))


def _short(rows):
    return np.frombuffer(b''.join(sha256(np.ascontiguousarray(r).tobytes()).digest()[:8] for r in rows), dtype='<u8').copy()


def slice_programs(graph, stem, firsts, *, pair, roster, batch=256, previous=None):
    """The complete downstream program at each fiber's cut value: one read per fiber.

All scores, raw and bounded value, the first-max choice with its roster order, the
probability vector, the complete rectifier pattern, the four refinements' gains,
offsets and returns, and the native exits. The read runs the source's own downstream
operations from the cut (`separates`); it is tied to `spatial_program.native` by
the caller's finite correspondence check.
"""
    from .native_preimages import word as _word
    import math
    a, b = pair; need(type(a) is int and type(b) is int and a < b, 'An ordered score pair (a < b, a owns the tie) is required')
    cn = _consumer_nodes(graph); prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}
    skip = set(stem['roles'][k] for k in ('affine', 'normalization', 'cut')) | {cn['choice'], cn['probabilities']}
    R = np.asarray(roster, dtype='f4'); order = S.ordered(R, int(np.prod(Source(graph).shape(cn['scores']))))
    need(order == sorted(order), 'This read form requires an ascending roster (first max = least index)')
    base = _uncolumn(stem['base_cut']).view('f4'); pos = np.asarray(stem['cut_positions'])
    firsts = np.asarray(firsts, dtype='i8')
    if previous is not None:
        need(type(previous) is int and (not len(firsts) or previous < int(firsts[0])), 'The preceding fiber must precede the part')
        firsts = np.concatenate([[previous], firsts]).astype('i8')
    n = len(firsts)
    out = dict(rows=np.zeros((n, len(pos)), '<u4'), score_a=np.zeros(n, '<u4'), score_b=np.zeros(n, '<u4'), max_other=np.zeros(n, '<u4'),
               choice=np.zeros(n, '<i4'), raw=np.zeros(n, '<u4'), bounded=np.zeros(n, '<u4'), p_choice=np.zeros(n, '<f8'),
               probabilities=np.zeros(n, '<u8'), scores=np.zeros(n, '<u8'), pattern=np.zeros(n, '<u8'), head=np.zeros(n, '<u8'),
               nonfinite=np.zeros(n, '<i4'), prob_sha256=[], fields={k: np.zeros(n, '<u8') for k in cn['returns'] + cn['gains'] + cn['offsets']},
               edge_changes={k: np.zeros(n, '<i4') for k in ['cut', 'pattern', 'scores', *cn['returns'], *cn['gains'], *cn['offsets']]})
    prev = None; temp = cn['temperature']; rlist = np.asarray(order)
    for s0 in range(0, n, batch):
        rk = firsts[s0:s0 + batch]; B = len(rk)
        rows = slice_rows(stem, _word(rk)); cutv = np.repeat(base[None], B, 0); cutv[:, pos] = rows
        v = {cn['roster']: np.broadcast_to(R, (B, R.size)), stem['roles']['cut']: cutv.reshape(B, *stem['cut_shape'])}
        with np.errstate(over='ignore', invalid='ignore'):
            for nd in graph['nodes']:
                if nd['id'] in skip:
                    continue
                v[nd['id']] = _batched(nd, [v[k] for k in nd['inputs']], [prm[k] for k in nd['parameters']])
        sc = v[cn['scores']].reshape(B, -1); fin = np.isfinite(sc).all(1)
        bad = np.zeros(B, '<i4')
        for k, arr in v.items():
            if k != cn['roster']:
                bad += (~np.isfinite(np.asarray(arr, dtype='f4').reshape(B, -1))).sum(1).astype('<i4')
        ch = np.argmax(sc[:, rlist], axis=1); ch = rlist[ch]
        pr = np.zeros((B, sc.shape[1]), '<f8')
        for i in range(B):
            d = np.subtract(sc[i, rlist], sc[i, ch[i]], dtype='f4')
            ex = [math.exp(float(z) / temp) for z in d]; tot = sum(ex); pr[i, rlist] = np.asarray(ex, dtype='f8') / tot
        oth = sc.copy(); oth[:, [a, b]] = -np.inf; mo = oth.max(1)
        pat = np.concatenate([(v[r].reshape(B, -1) > 0) for r in cn['relus']], 1)
        sl = slice(s0, s0 + B)
        out['rows'][sl] = rows.view('<u4'); out['score_a'][sl] = sc[:, a].view('<u4'); out['score_b'][sl] = sc[:, b].view('<u4')
        out['max_other'][sl] = mo.astype('f4').view('<u4'); out['choice'][sl] = ch; out['nonfinite'][sl] = bad
        out['raw'][sl] = v[cn['raw']].reshape(B).view('<u4'); out['bounded'][sl] = v[cn['bounded']].reshape(B).view('<u4')
        out['p_choice'][sl] = pr[np.arange(B), ch]; out['probabilities'][sl] = _short(pr); out['scores'][sl] = _short(sc)
        out['prob_sha256'].extend(sha256(p.tobytes()).hexdigest() for p in pr)
        out['pattern'][sl] = _short(np.packbits(pat, axis=1)); out['head'][sl] = _short(np.packbits(v[cn['head']].reshape(B, -1) > 0, axis=1))
        cur = dict(cut=rows.view('<u4'), pattern=pat, scores=sc.view('<u4'), **{k: v[k].reshape(B, -1).view('<u4') for k in cn['returns'] + cn['gains'] + cn['offsets']})
        for k in cn['returns'] + cn['gains'] + cn['offsets']:
            out['fields'][k][sl] = _short(cur[k])
        for k, arr in cur.items():
            left = np.concatenate([prev[k][-1:], arr[:-1]]) if prev is not None else np.concatenate([arr[:1], arr[:-1]])
            out['edge_changes'][k][sl] = (arr != left).sum(1)
        prev = cur
    if previous is not None:
        for k, val in list(out.items()):
            if isinstance(val, dict):
                out[k] = {f: e[1:] for f, e in val.items()}
            elif isinstance(val, list):
                out[k] = val[1:]
            else:
                out[k] = val[1:]
    out['nodes'] = cn
    return out


_PROGRAM_COLUMNS = dict(score_a='<u4', score_b='<u4', max_other='<u4', choice='<i4', raw='<u4', bounded='<u4', p_choice='<f8',
                        probabilities='<u8', scores='<u8', pattern='<u8', head='<u8', nonfinite='<i4')


def _regimes(firsts, upper, index, prog, pair):
    """Exact regime account of the read fibers: the query by fibers and by words, ties, alternations."""
    from fractions import Fraction as Q
    a, b = pair; sizes = np.diff(np.concatenate([firsts, [upper + 1]]))[index]
    sa = prog['score_a'].view('f4'); sb = prog['score_b'].view('f4'); holds = sa >= sb; tie = sa == sb
    contiguous = np.concatenate([[False], np.diff(index) == 1])
    alternate = contiguous & np.concatenate([[False], holds[1:] != holds[:-1]])
    qv = sorted({Q(float(x)) - Q(float(y)) for x, y in zip(sa, sb)}) if len(sa) else []
    ch = prog['choice']; pairwise = (ch == a) | (ch == b)
    return dict(fibers=int(len(index)), words=int(sizes.sum()), fibers_holding=int(holds.sum()), fibers_failing=int((~holds).sum()),
                words_holding=int(sizes[holds].sum()), words_failing=int(sizes[~holds].sum()), tie_fibers=int(tie.sum()),
                tie_words=int(sizes[tie].sum()), tie_owner=a, alternations=int(alternate.sum()),
                Q_min=str(qv[0]) if qv else None, Q_max=str(qv[-1]) if qv else None, Q_values=len(qv),
                choice_is_pair_member=int(pairwise.sum()), choice_a_exactly_where_holds=bool(np.array_equal(ch[pairwise] == a, holds[pairwise])),
                pair_reduction_fibers=int((prog['max_other'].view('f4') < np.minimum(sa, sb)).sum()),
                nonfinite_fibers=int((prog['nonfinite'] > 0).sum()), patterns=int(len(np.unique(prog['pattern']))),
                head_cells=int(len(np.unique(prog['head']))), raw=[float(prog['raw'].view('f4').min()), float(prog['raw'].view('f4').max())] if len(index) else None,
                bounded=[float(prog['bounded'].view('f4').min()), float(prog['bounded'].view('f4').max())] if len(index) else None)


def assemble_fiber_atlas(graph, stem, chain, programs, *, pair, segments, nomination, context):
    """Bind a slice's fiber partition, its read programs and its declared segments into one atlas.

`chain` is `slice_fibers` over the whole declared slice; `programs` maps each read fiber
index range [i0, i1) to its `slice_programs` output; `segments` names fiber index ranges
in rank order. The guard of every fiber is its run of ranks; its program is present only
where it was read. Nothing is interpolated between read fibers.
"""
    need(stem.get('id') == 'source-slice-stem-' + digest({k: v for k, v in stem.items() if k != 'id'}), 'Changed slice stem')
    firsts = np.asarray(chain['firsts'], dtype='i8'); F = len(firsts); upper = chain['upper']
    need(np.all(np.diff(firsts) > 0) and firsts[0] == chain['lower'] and firsts[-1] <= upper, 'An ordered fiber partition is required')
    ranges = sorted(programs); index = []; cols = {k: [] for k in _PROGRAM_COLUMNS}; rows = []; fields = {}; changes = {}
    for (i0, i1) in ranges:
        p = programs[(i0, i1)]; need(0 <= i0 < i1 <= F and len(p['score_a']) == i1 - i0, 'Read range differs from its program')
        need(not index or i0 >= index[-1] + 1, 'Read ranges must be disjoint and ordered')
        index.extend(range(i0, i1)); rows.append(p['rows'])
        for k in cols:
            cols[k].append(p[k])
        for k, e in p['fields'].items():
            fields.setdefault(k, []).append(e)
        for k, e in p['edge_changes'].items():
            changes.setdefault(k, []).append(e)
    index = np.asarray(index, dtype='i8'); prog = {k: np.concatenate(v) if v else np.zeros(0, _PROGRAM_COLUMNS[k]) for k, v in cols.items()}
    rows = np.concatenate(rows) if rows else np.zeros((0, len(stem['rows'])), '<u4')
    # Cut vectors: a checkpoint every 4096 read fibers, then exact (row, word) deltas at each read fiber.
    delta_n = np.zeros(len(index), '<u1'); delta_row = []; delta_word = []; checkpoints = []
    for i in range(len(index)):
        if i % 4096 == 0:
            checkpoints.append(rows[i])
        else:
            d = np.flatnonzero(rows[i] != rows[i - 1]); delta_n[i] = len(d); delta_row.extend(d.tolist()); delta_word.extend(rows[i][d].tolist())
    seg = []
    for s in segments:
        i0, i1 = s['fibers']; need(0 <= i0 < i1 <= F, 'Segment outside the partition')
        lo = int(firsts[i0]); hi = int(firsts[i1] - 1) if i1 < F else upper
        read = np.isin(np.arange(i0, i1), index)
        part = (index >= i0) & (index < i1)
        sub = {k: v[part] for k, v in prog.items()}
        seg.append(dict(name=s['name'], fibers=[i0, i1], ranks=[lo, hi], words=hi - lo + 1, read_fibers=int(read.sum()),
                        program=('read' if read.all() else 'guard only' if not read.any() else 'partly read'),
                        regimes=_regimes(firsts, upper, index[part], sub, pair) if part.any() else None, rule=s.get('rule')))
    need(seg and seg[0]['fibers'][0] == 0 and seg[-1]['fibers'][1] == F and all(a['fibers'][1] == b['fibers'][0] for a, b in zip(seg, seg[1:])),
         'Segments must partition the fiber sequence in rank order')
    sizes = np.diff(np.concatenate([firsts, [upper + 1]]))
    ctx = np.asarray(context, dtype='f4').reshape(-1)
    need(S.stamp(ctx.reshape(stem['original_shape']))['sha256'] == stem['context']['digest'], 'The context differs from the stem context')
    body = dict(law=FIBER_ATLAS_LAW, source=stem['source'], component=stem['component'], stem=stem, pair=list(pair),
                context=_column(ctx.view('<u4'), '<u4'),
                query=f'score[{pair[0]}] >= score[{pair[1]}]: the first-max pair comparison, {pair[0]} owning the tie',
                slice=dict(coordinate=stem['coordinate'], lower=chain['lower'], upper=upper, words=int(upper - chain['lower'] + 1), fibers=F,
                           chain_evaluations=chain['chain_evaluations'], fiber_words_min=int(sizes.min()), fiber_words_max=int(sizes.max())),
                fibers=dict(first_delta=_column(np.diff(np.concatenate([[chain['lower']], firsts])), '<u4')),
                programs=dict(index=_column(index, '<u4'), **{k: _column(v, _PROGRAM_COLUMNS[k]) for k, v in prog.items()},
                              fields={k: _column(np.concatenate(v), '<u8') for k, v in fields.items()}),
                cuts=dict(checkpoints=_column(np.asarray(checkpoints, '<u4').reshape(-1, len(stem['rows'])), '<u4'),
                          delta_count=_column(delta_n, '<u1'), delta_row=_column(np.asarray(delta_row, '<u1'), '<u1'),
                          delta_word=_column(np.asarray(delta_word, '<u4'), '<u4'), every=4096),
                edges={k: _column(np.concatenate(v), '<u2') for k, v in changes.items()},
                segments=seg, regimes=_regimes(firsts, upper, index, prog, pair),
                coverage=dict(read_words=int(sizes[index].sum()) if len(index) else 0, slice_words=int(upper - chain['lower'] + 1),
                              read_fibers=int(len(index)), fibers=F),
                nomination=nomination, proof=FIBER_ATLAS_PROOF,
                premises=stem['premises'] + ['The complete downstream source reads the original only through the cut (source incidence)',
                                             'One read per fiber; the batched read is the source dialect op for op, tied to spatial_program.native on named cases'],
                guarantee='For every original on the declared slice: its rank lies in exactly one fiber; its complete cut equals the fiber cut; where the fiber was read, every downstream observation (all scores, raw and bounded value, choice, probability vector, refinement fields, native exits) equals the fiber program, and the query regime is the program regime.',
                scope='One original coordinate with every other original coordinate and inlet fixed at the context: one line of the original domain.',
                nonclaims=['No other slice, context, box or the full original domain', 'Guard-only fibers have no program claim',
                           'The context and the coordinate were supplied by the caller; automatic nomination is not claimed',
                           'No uniform consumer bound; no summary state smaller than the complete fields'])
    return dict(body, id='source-fiber-atlas-' + digest(body))


def _atlas_body(atlas):
    need(isinstance(atlas, dict) and atlas.get('law') == FIBER_ATLAS_LAW, 'A fiber atlas is required')
    body = {k: v for k, v in atlas.items() if k != 'id'}
    need(atlas.get('id') == 'source-fiber-atlas-' + digest(body), 'Changed fiber atlas')
    return body


def _atlas_arrays(atlas):
    firsts = atlas['slice']['lower'] + np.cumsum(_uncolumn(atlas['fibers']['first_delta']).astype('i8'))
    pr = {k: _uncolumn(v) for k, v in atlas['programs'].items() if k != 'fields'}
    cuts = atlas['cuts']; cp = _uncolumn(cuts['checkpoints']); dn = _uncolumn(cuts['delta_count']); dr = _uncolumn(cuts['delta_row']); dw = _uncolumn(cuts['delta_word'])
    rows = np.zeros((len(pr['index']), cp.shape[1] if cp.size else len(atlas['stem']['rows'])), '<u4'); k = 0
    for i in range(len(rows)):
        if i % cuts['every'] == 0:
            rows[i] = cp[i // cuts['every']]
        else:
            rows[i] = rows[i - 1]; m = int(dn[i]); rows[i][dr[k:k + m]] = dw[k:k + m]; k += m
    return firsts, pr, rows


def fiber_atlas(graph, original, coordinate, lower, upper, *, pair, read, segments=None, nomination, batch=256):
    """Derive a slice's fibers, guards and per-fiber programs from the source in one call.

`read` lists fiber index ranges [i0, i1) whose programs are read; `segments` defaults to
one segment. Each call executes the source's downstream operations once per read fiber.
"""
    stem = slice_stem(graph, original, coordinate); chain = slice_fibers(stem, lower, upper)
    roster = np.asarray(original[_consumer_nodes(graph)['roster']], dtype='f4'); progs = {}
    for (i0, i1) in read:
        progs[(i0, i1)] = slice_programs(graph, stem, chain['firsts'][i0:i1], pair=pair, roster=roster, batch=batch,
                                         previous=int(chain['firsts'][i0 - 1]) if i0 > 0 else None)
    segs = segments or [dict(name='slice', fibers=[0, len(chain['firsts'])])]
    return assemble_fiber_atlas(graph, stem, chain, progs, pair=pair, segments=segs, nomination=nomination,
                                context=np.asarray(original[stem['roles']['original']], dtype='f4'))


def verify_fiber_atlas(graph, atlas, original, *, sample=32, chain=True, batch=64):
    """Replay a saved atlas from the source: refuse a changed source, stem, guard, fiber, regime or program.

No optimizer and no stored certificate is trusted: the stem is rebuilt from the source at
the context, every fiber guard is re-derived from the chain (when `chain`), every read
fiber's cut is recomputed, the regime account is recomputed from the program columns, and
a sample of programs seeded by the atlas identity is re-read from the source.
"""
    from .native_preimages import word as _word
    body = _atlas_body(atlas); work = dict(chain_evaluations=0, program_reads=0)
    need(atlas['source'] == Source(graph).identity, 'The atlas belongs to a different source')
    stem = slice_stem(graph, original, atlas['stem']['coordinate'])
    need(stem == atlas['stem'], 'Changed slice stem: the source, context or derived rows differ')
    firsts, pr, rows = _atlas_arrays(atlas); lower, upper = atlas['slice']['lower'], atlas['slice']['upper']
    if chain:
        again = slice_fibers(stem, lower, upper); work['chain_evaluations'] = again['chain_evaluations']
        need(np.array_equal(again['firsts'], firsts), 'Changed fiber guard: the chain derives a different partition')
    idx = pr['index'].astype('i8')
    got = slice_rows(stem, _word(firsts[idx])).view('<u4') if len(idx) else rows
    need(np.array_equal(got, rows), 'Changed fiber: a stored cut vector differs from its guard')
    prog = {k: pr[k] for k in _PROGRAM_COLUMNS}
    need(_regimes(firsts, upper, idx, prog, atlas['pair']) == atlas['regimes'], 'Changed regime account')
    for s in atlas['segments']:
        part = (idx >= s['fibers'][0]) & (idx < s['fibers'][1])
        need(s['regimes'] == (_regimes(firsts, upper, idx[part], {k: v[part] for k, v in prog.items()}, atlas['pair']) if part.any() else None),
             'Changed segment regime account')
    pick = []
    if len(idx) and sample:
        seed = int(atlas['id'][-16:], 16); rng = np.random.default_rng(seed)
        pick = sorted(set(rng.choice(len(idx), size=min(sample, len(idx)), replace=False).tolist()))
    roster = np.asarray(original[_consumer_nodes(graph)['roster']], dtype='f4')
    for i in pick:
        p = slice_programs(graph, stem, firsts[idx[i:i + 1]], pair=atlas['pair'], roster=roster, batch=batch); work['program_reads'] += 1
        for k in _PROGRAM_COLUMNS:
            need(np.array_equal(p[k], prog[k][i:i + 1]), f'Changed program column {k} at fiber {int(idx[i])}')
    return dict(atlas=atlas['id'], source=atlas['source'], stem=stem['id'], fibers=len(firsts), read_fibers=int(len(idx)),
                guards_rederived=bool(chain), cut_vectors_checked=int(len(idx)), regimes_recomputed=True, programs_reread=len(pick),
                sampled_fibers=[int(idx[i]) for i in pick], work=work, status='verified')


def admit_fiber(graph, atlas, original, *, expanded=False):
    """Take a complete original on the slice and return its chart: guard, cut vector and predicted consumer.

The guard is checked on the ACTUAL original: its complete source cut (the source's own prefix
operations) must equal its fiber's. With `expanded`, the complete consumer is executed from
that cut by the source's own primitives and must equal the chart program.
"""
    from fractions import Fraction as Q
    from .native_preimages import rank as _rank
    _atlas_body(atlas); stem = atlas['stem']; roles = stem['roles']; port = roles['original']
    need(isinstance(original, dict) and set(original) == set(Source(graph).inputs), 'Supply the complete original assignment')
    need(atlas['source'] == Source(graph).identity, 'The atlas belongs to a different source')
    x = np.asarray(original[port], dtype='f4'); raw = np.asarray(original[port])
    need(x.shape == tuple(stem['original_shape']) and np.isfinite(x).all() and np.array_equal(raw, x), 'Exactly stored finite binary32 original required')
    j = stem['coordinate']; ctx = _uncolumn(atlas['context']).view('f4') if 'context' in atlas else None
    others = {k: S.stamp(np.asarray(original[k], dtype='f4'))['sha256'] for k in sorted(original) if k != port}
    flat = x.reshape(-1); rk = int(_rank(flat[j:j + 1])[0])
    base = dict(atlas=atlas['id'], coordinate=j, rank=rk, word=float(flat[j]))
    if others != stem['context']['other_inputs'] or (ctx is not None and not np.array_equal(np.delete(flat, j).view('u4'), np.delete(ctx, j).view('u4'))):
        return dict(base, status='not on this slice: the context differs')
    if not atlas['slice']['lower'] <= rk <= atlas['slice']['upper']:
        return dict(base, status='outside the declared slice')
    firsts, pr, rows = _atlas_arrays(atlas); i = int(np.searchsorted(firsts, rk, side='right') - 1)
    last = int(firsts[i + 1] - 1) if i + 1 < len(firsts) else atlas['slice']['upper']
    by = {n['id']: n for n in graph['nodes']}; prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}
    v = {port: x}
    for key in (roles['affine'], roles['normalization'], roles['cut']):
        n = by[key]; v[key] = S.primitive(n, [v[k] for k in n['inputs']], [prm[k] for k in n['parameters']])
    cut = v[roles['cut']].reshape(-1); pos = np.asarray(stem['cut_positions']); basecut = _uncolumn(stem['base_cut'])
    rest = np.ones(cut.size, bool); rest[pos] = False
    need(np.array_equal(cut.view('u4')[rest], basecut[rest]), 'An unread cut word changed on the slice: changed source or context')
    actual = cut.view('u4')[pos]; idx = pr['index'].astype('i8'); hit = np.flatnonzero(idx == i)
    from .native_preimages import word as _word
    fiber_rows = rows[hit[0]] if len(hit) else slice_rows(stem, _word(np.asarray([firsts[i]], 'i8'))).view('<u4')[0]
    need(np.array_equal(actual, fiber_rows), 'The original cut differs from its fiber guard: changed source or guard')
    chart = dict(base, status='chart' if len(hit) else 'guard only: program not read in this atlas', fiber=i,
                 guard=dict(ranks=[int(firsts[i]), last], words=[float(w) for w in _word(np.asarray([firsts[i], last], 'i8'))]),
                 cut=dict(positions=len(pos), words=actual.tolist(), unread_words_equal_context=True),
                 proof=['AtlasMechanics.Recovered.SliceFiberAtlas.chart_read', 'AtlasMechanics.Recovered.SliceFiberAtlas.atlas_guard_iff'])
    if len(hit):
        h = hit[0]; a, b = atlas['pair']; sa = pr['score_a'][h:h + 1].view('f4')[0]; sb = pr['score_b'][h:h + 1].view('f4')[0]
        chart['program'] = dict(score_a=float(sa), score_b=float(sb), Q=str(Q(float(sa)) - Q(float(sb))), holds=bool(sa >= sb), tie=bool(sa == sb),
                                choice=int(pr['choice'][h]), max_other=float(pr['max_other'][h:h + 1].view('f4')[0]),
                                raw=float(pr['raw'][h:h + 1].view('f4')[0]), bounded=float(pr['bounded'][h:h + 1].view('f4')[0]),
                                p_choice=float(pr['p_choice'][h]), probabilities_fingerprint=int(pr['probabilities'][h]),
                                scores_fingerprint=int(pr['scores'][h]), native_exits=int(pr['nonfinite'][h]))
    if expanded:
        cn = _consumer_nodes(graph); roster = np.asarray(original[cn['roster']], dtype='f4'); v2 = {cn['roster']: roster, roles['cut']: v[roles['cut']]}
        skip = {roles['affine'], roles['normalization'], roles['cut'], port}
        for n in graph['nodes']:
            if n['id'] in skip:
                continue
            v2[n['id']] = S.primitive(n, [v2[k] for k in n['inputs']], [prm[k] for k in n['parameters']])
        sc = v2[cn['scores']].reshape(-1); pv = v2[cn['probabilities']].reshape(-1)
        chart['expanded'] = dict(scores=S.pack(sc), probabilities=S.pack(pv), choice=int(v2[cn['choice']].reshape(-1)[0]),
                                 raw=float(v2[cn['raw']].reshape(-1)[0]), bounded=float(v2[cn['bounded']].reshape(-1)[0]),
                                 execution='the source primitives from the actual cut, unbatched')
        if len(hit):
            h = hit[0]
            need(int(_short(sc[None])[0]) == int(pr['scores'][h]) and int(_short(pv[None])[0]) == int(pr['probabilities'][h])
                 and chart['expanded']['choice'] == int(pr['choice'][h]), 'The expanded source consumer differs from the chart program')
            chart['expanded']['equals_chart_program'] = True
    return chart


def compact_fiber_atlas(atlas):
    """The publication form of an atlas: every guard, cut vector, program column, edge count and regime
account, without the per-fiber fingerprints of the refinement fields (their changed-word counts per edge
stay in `edges`). Its identity binds the full atlas identity; `verify_fiber_atlas` and `admit_fiber`
accept either form, and neither reads the dropped fingerprints."""
    body = _atlas_body(atlas)
    need('compact_of' not in body, 'Already a publication form')
    out = dict(body, programs={k: v for k, v in body['programs'].items() if k != 'fields'},
               compact_of=dict(id=atlas['id'], dropped=['programs.fields'], fields=sorted(body['programs'].get('fields', {}))))
    return dict(out, id='source-fiber-atlas-' + digest(out))


# ------------------------------------------------------------------------------------------------------------------
# The box query enclosure (A3 lane REDUCE, 2026-11-08): the consumer read over the product of a separating cut's exact
# per-word box images. New entry points only; every function above is unchanged.
BOX_QUERY_ENCLOSURE_LAW = 'source-box-query-enclosure/v1'
BOX_WORD_NOMINATION_LAW = 'source-box-word-nomination/v1'
_SIGMOID_WORDS = 1 << 22          # a sigmoid store is enclosed by enumerating every input word up to this many per element
_ENCLOSURE_DECLARATIONS = ['AtlasMechanics.Recovered.JointWordImage.image_eq_reach',
                           'AtlasMechanics.Recovered.JointWordImage.not_reach_excluded',
                           'AtlasMechanics.Recovered.CarrierStemChain.bnChain_monotone',
                           'AtlasMechanics.Recovered.CarrierStemChain.bnChain_antitone',
                           'AtlasMechanics.Recovered.NativeSwitchPartition.nested_grid_return']


def _query_chain(graph, component, cn):
    """The source nodes from the cut to the scores, in source order (the stem and every node the scores do not read excluded)."""
    by = {n['id']: n for n in graph['nodes']}; cut = component['roles']['cut']; stem = set(component['source_nodes'])
    need(cut in stem, 'The component lists its cut among its source nodes')
    seen = {cn['scores']}; stack = [cn['scores']]
    while stack:
        for i in by[stack.pop()]['inputs']:
            if i in by and i not in seen and i not in stem:
                seen.add(i); stack.append(i)
    nodes = [n for n in graph['nodes'] if n['id'] in seen]
    for n in nodes:
        need(all(i == cut or i in seen for i in n['inputs']), 'The scores read the original only through the separating cut')
    return nodes


def _interval_op(n, a, p, F=np.float32):
    """One source store over an input box, its exact binary32 endpoints: RN is monotone, so each endpoint is the source's own
store at an endpoint of the inputs (by the sign of the stored coefficient); a sigmoid store is enclosed by enumerating every
binary32 input word (no monotonicity of the runtime's exp is assumed), or by [0, 1] when the input box holds more words."""
    from .native_preimages import rank as _rank, word as _word
    k = n['kind']; s = n['attrs']; info = {}
    if k == 'conv2d':
        (xl, xh) = a[0]; ci, co, h, w, ker = [s[z] for z in ('in_channels', 'out_channels', 'rows', 'cols', 'kernel')]; r = ker // 2
        pl = np.pad(xl.reshape(ci, h, w), ((0, 0), (r, r), (r, r))); ph = np.pad(xh.reshape(ci, h, w), ((0, 0), (r, r), (r, r)))
        W = p[0].reshape(co, ci, ker, ker); yl = np.zeros((co, h, w), F); yh = np.zeros((co, h, w), F)
        for c in range(ci):
            for rr in range(ker):
                for cc in range(ker):
                    wv = W[:, c, rr, cc][:, None, None]; pos = wv >= 0
                    p1 = np.multiply(wv, pl[None, c, rr:rr + h, cc:cc + w], dtype=F); p2 = np.multiply(wv, ph[None, c, rr:rr + h, cc:cc + w], dtype=F)
                    yl = np.add(yl, np.where(pos, p1, p2), dtype=F); yh = np.add(yh, np.where(pos, p2, p1), dtype=F)
        if len(p) > 1:
            bb = p[1].reshape(co, 1, 1); yl = np.add(yl, bb, dtype=F); yh = np.add(yh, bb, dtype=F)
        return (yl, yh), info
    if k == 'eval_batch_norm':
        (xl, xh) = a[0]; c, h, w = s['channels'], s['rows'], s['cols']; mu, vr, ga, be = [z.reshape(c, 1, 1) for z in p]
        den = np.sqrt(np.add(vr, F(s['epsilon']), dtype=F)); need(np.all(den > 0) and np.isfinite(den).all(), 'Positive finite stored divisors required')
        ql = np.divide(np.subtract(xl.reshape(c, h, w), mu, dtype=F), den, dtype=F); qh = np.divide(np.subtract(xh.reshape(c, h, w), mu, dtype=F), den, dtype=F)
        t1 = np.multiply(ql, ga, dtype=F); t2 = np.multiply(qh, ga, dtype=F); pos = ga >= 0
        return (np.add(np.where(pos, t1, t2), be, dtype=F), np.add(np.where(pos, t2, t1), be, dtype=F)), info
    if k == 'relu':
        return (np.maximum(a[0][0], F(0)), np.maximum(a[0][1], F(0))), info
    if k == 'add':
        return (np.add(a[0][0], a[1][0], dtype=F), np.add(a[0][1], a[1][1], dtype=F)), info
    if k == 'spatial_mean':
        xl = a[0][0].reshape(s['channels'], -1); xh = a[0][1].reshape(s['channels'], -1)
        yl = np.zeros(s['channels'], F); yh = np.zeros(s['channels'], F)
        for i in range(xl.shape[1]):
            yl = np.add(yl, xl[:, i], dtype=F); yh = np.add(yh, xh[:, i], dtype=F)
        return (np.divide(yl, F(xl.shape[1]), dtype=F), np.divide(yh, F(xl.shape[1]), dtype=F)), info
    if k == 'linear':
        need(s['rows'] == 1, 'One-row linear stores only')
        xl = a[0][0].reshape(s['cols']); xh = a[0][1].reshape(s['cols']); W = p[0].reshape(s['out'], s['cols'])
        yl = np.zeros(s['out'], F); yh = np.zeros(s['out'], F)
        for i in range(s['cols']):
            p1 = np.multiply(W[:, i], xl[i], dtype=F); p2 = np.multiply(W[:, i], xh[i], dtype=F); pos = W[:, i] >= 0
            yl = np.add(yl, np.where(pos, p1, p2), dtype=F); yh = np.add(yh, np.where(pos, p2, p1), dtype=F)
        return (np.add(yl, p[1], dtype=F), np.add(yh, p[1], dtype=F)), info
    if k == 'slice':
        st, ln = s['start'], s['length']
        return (a[0][0].reshape(-1)[st:st + ln].copy(), a[0][1].reshape(-1)[st:st + ln].copy()), info
    if k == 'sigmoid':
        xl, xh = a[0]; yl = np.zeros_like(xl); yh = np.zeros_like(xh); enumerated = 0; words = 0
        r0 = _rank(xl.reshape(-1)); r1 = _rank(xh.reshape(-1))
        for i in range(xl.size):
            nwords = int(r1[i]) - int(r0[i]) + 1
            if nwords > _SIGMOID_WORDS:
                yl.reshape(-1)[i] = F(0); yh.reshape(-1)[i] = F(1); continue
            ws = _word(np.arange(int(r0[i]), int(r1[i]) + 1, dtype='int64')).astype(F)
            with np.errstate(over='ignore'):
                sg = np.divide(F(1), np.add(F(1), np.exp(-ws), dtype=F), dtype=F)
            yl.reshape(-1)[i] = sg.min(); yh.reshape(-1)[i] = sg.max(); enumerated += 1; words += ws.size
        info = dict(elements=int(xl.size), enumerated=enumerated, words=words, unit_interval=int(xl.size) - enumerated)
        return (yl, yh), info
    if k == 'broadcast_multiply':
        c = s['channels']; xl = a[0][0].reshape(n['shape']); xh = a[0][1].reshape(n['shape'])
        gl = a[1][0].reshape(c, 1, 1); gh = a[1][1].reshape(c, 1, 1)
        cs = [np.multiply(x, gg, dtype=F) for x in (xl, xh) for gg in (gl, gh)]
        return (np.minimum.reduce(cs), np.maximum.reduce(cs)), info
    if k == 'broadcast_add':
        c = s['channels']
        return (np.add(a[0][0].reshape(n['shape']), a[1][0].reshape(c, 1, 1), dtype=F),
                np.add(a[0][1].reshape(n['shape']), a[1][1].reshape(c, 1, 1), dtype=F)), info
    if k == 'reshape':
        return (a[0][0].reshape(-1).copy(), a[0][1].reshape(-1).copy()), info
    if k == 'gather':
        ix = s['indices']
        return (a[0][0].reshape(-1)[ix], a[0][1].reshape(-1)[ix]), info
    raise ValueError(k)


def _interval_program(graph, nodes, cut, lo, hi, cut_shape):
    """The source's stores over the box hull [lo, hi] of the cut, node by node; the rectifier status per node."""
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}
    iv = {cut: (np.asarray(lo, 'f4').reshape(cut_shape), np.asarray(hi, 'f4').reshape(cut_shape))}; widths = {}; status = {}; sig = {}
    for n in nodes:
        iv[n['id']], info = _interval_op(n, [iv[k] for k in n['inputs']], [prm[k] for k in n['parameters']])
        l, h = iv[n['id']]
        need(np.isfinite(l).all() and np.isfinite(h).all() and np.all(l <= h), 'A nonfinite or disordered store over the box')
        d = h.astype('f8') - l.astype('f8'); widths[n['id']] = dict(kind=n['kind'], max=float(d.max()), median=float(np.median(d)))
        if n['kind'] == 'sigmoid':
            sig[n['id']] = info
        if n['kind'] == 'relu':
            pl, ph = iv[n['inputs'][0]]; pl = pl.reshape(-1); ph = ph.reshape(-1)
            code = np.where(pl > 0, 'a', np.where(ph <= 0, 'i', 's'))
            status[n['id']] = dict(active=int((code == 'a').sum()), inactive=int((code == 'i').sum()), straddle=int((code == 's').sum()),
                                   elements=''.join(code.tolist()),
                                   least_active_margin=float(pl[pl > 0].min()) if (pl > 0).any() else None,
                                   least_inactive_margin=float(-ph[ph <= 0].max()) if (ph <= 0).any() else None)
    return iv, widths, status, sig


def _cut_values(graph, component, cn, cuts, roster, cut_shape, *, extra=False):
    """The source's own downstream stores from a batch of cut vectors (`_batched`, the source order): the query chain, or with
`extra` every node after the stem except the choice and the probabilities (computed by the caller)."""
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}; cut = component['roles']['cut']
    stem = set(component['source_nodes']); keep = None if extra else {n['id'] for n in _query_chain(graph, component, cn)}
    B = cuts.shape[0]; R = np.asarray(roster, 'f4')
    v = {cn['roster']: np.broadcast_to(R, (B, R.size)), cut: np.ascontiguousarray(cuts, 'f4').reshape(B, *cut_shape)}
    for nd in graph['nodes']:
        if nd['id'] in stem or nd['id'] in (cn['choice'], cn['probabilities']) or (keep is not None and nd['id'] not in keep):
            continue
        need(all(i in v for i in nd['inputs']), 'The downstream read reaches the original only through the cut')
        with np.errstate(over='ignore', invalid='ignore'):
            v[nd['id']] = _batched(nd, [v[k] for k in nd['inputs']], [prm[k] for k in nd['parameters']])
    return v


def _cut_reads(graph, component, cn, cuts, pair, roster, cut_shape):
    """The complete consumer read per cut vector: the pair's scores and exact difference, the first-max choice on the ascending
roster, the probability of the choice, the least gap of the other rivals to both pair scores, the rectifier pattern digest."""
    import math
    a, b = pair; v = _cut_values(graph, component, cn, cuts, roster, cut_shape, extra=True)
    B = cuts.shape[0]; sc = v[cn['scores']].reshape(B, -1); order = np.asarray(S.ordered(np.asarray(roster, 'f4'), sc.shape[1]))
    need(list(order) == sorted(order.tolist()), 'This read requires an ascending roster (first max = least index)')
    ch = order[np.argmax(sc[:, order], axis=1)]; out = []
    for i in range(B):
        d = np.subtract(sc[i, order], sc[i, ch[i]], dtype='f4'); ex = [math.exp(float(z) / cn['temperature']) for z in d]; tot = sum(ex)
        oth = sc[i].copy(); oth[[a, b]] = -np.inf; mo = Fraction(float(oth[order].max()))
        pat = np.concatenate([(v[r][i].reshape(-1) > 0) for r in cn['relus'] if r in v])
        out.append(dict(Q=Fraction(float(sc[i, a])) - Fraction(float(sc[i, b])), score_a=int(sc[i:i + 1, a].view('<u4')[0]),
                        score_b=int(sc[i:i + 1, b].view('<u4')[0]), choice=int(ch[i]),
                        p_choice=ex[int(np.flatnonzero(order == ch[i])[0])] / tot,
                        rival_gap=min(Fraction(float(sc[i, a])), Fraction(float(sc[i, b]))) - mo,
                        pattern=sha256(np.packbits(pat).tobytes()).hexdigest(), finite=bool(np.isfinite(sc[i]).all())))
    return out, v


def _query_adjoint(graph, nodes, cut, val, coef):
    """d(sum coef[i] * scores[i]) / d(every store) at one cut vector on its own cell, float64 reverse mode (nominates only)."""
    prm = {k: S.array(p).reshape(p['shape']).astype('f8') for k, p in graph['parameters'].items()}
    adj = {k: np.zeros(np.asarray(x).shape) for k, x in val.items()}; last = nodes[-1]
    for i, c in coef.items():
        adj[last['id']].reshape(-1)[i] += c
    for n in reversed(nodes):
        k = n['kind']; s = n['attrs']; ay = adj[n['id']]; ins = n['inputs']; p = [prm[i] for i in n['parameters']]
        if k == 'gather':
            np.add.at(adj[ins[0]].reshape(-1), np.asarray(s['indices']), ay.reshape(-1))
        elif k == 'conv2d':
            ci, co, ker = s['in_channels'], s['out_channels'], s['kernel']; r = ker // 2; h, w = s['rows'], s['cols']
            W = p[0].reshape(co, ci, ker, ker); pad = np.zeros((ci, h + 2 * r, w + 2 * r)); ay3 = ay.reshape(co, h, w)
            for rr in range(ker):
                for cc in range(ker):
                    pad[:, rr:rr + h, cc:cc + w] += np.einsum('oi,ohw->ihw', W[:, :, rr, cc], ay3)
            adj[ins[0]] += pad[:, r:r + h, r:r + w].reshape(adj[ins[0]].shape)
        elif k == 'eval_batch_norm':
            c = s['channels']; den = np.sqrt(np.add(S.array(graph['parameters'][n['parameters'][1]]), np.float32(s['epsilon']), dtype='f4')).astype('f8')
            adj[ins[0]] += (ay.reshape(c, -1) * (p[2] / den)[:, None]).reshape(adj[ins[0]].shape)
        elif k == 'relu':
            adj[ins[0]] += ay * (np.asarray(val[ins[0]]) > 0)
        elif k == 'add':
            adj[ins[0]] += ay; adj[ins[1]] += ay
        elif k == 'spatial_mean':
            m = adj[ins[0]].reshape(s['channels'], -1).shape[1]
            adj[ins[0]] += np.repeat(ay.reshape(-1, 1) / m, m, 1).reshape(adj[ins[0]].shape)
        elif k == 'linear':
            adj[ins[0]] += (p[0].reshape(s['out'], s['cols']).T @ ay.reshape(-1)).reshape(adj[ins[0]].shape)
        elif k == 'slice':
            adj[ins[0]].reshape(-1)[s['start']:s['start'] + s['length']] += ay.reshape(-1)
        elif k == 'sigmoid':
            sg = 1.0 / (1.0 + np.exp(-np.asarray(val[ins[0]], 'f8'))); adj[ins[0]] += ay * sg * (1 - sg)
        elif k == 'broadcast_multiply':
            c = s['channels']; x = np.asarray(val[ins[0]], 'f8').reshape(c, -1); gg = np.asarray(val[ins[1]], 'f8').reshape(c)
            adj[ins[0]] += (ay.reshape(c, -1) * gg[:, None]).reshape(adj[ins[0]].shape); adj[ins[1]] += (ay.reshape(c, -1) * x).sum(1).reshape(adj[ins[1]].shape)
        elif k == 'broadcast_add':
            c = s['channels']; adj[ins[0]] += ay; adj[ins[1]] += ay.reshape(c, -1).sum(1).reshape(adj[ins[1]].shape)
        elif k == 'reshape':
            adj[ins[0]] += ay.reshape(adj[ins[0]].shape)
        else:
            raise ValueError(k)
    return adj


def _rounding_budget(graph, nodes, cut, val):
    """Per store, the sum over its binary32 operations of the spacing at the operation's own result at one cut vector, carried
to the store by the operation's exact local factor. Two RN errors at two points differ by at most one spacing, so
sum |dQ/dstore| * budget is the first-order worst-case rounding term a remainder must pay (nominates; numpy's exp32 is not
owned: a sigmoid store is charged two spacings plus twice its distance to the real sigmoid). The replay is checked bit for
bit against the source's stores."""
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}; F = np.float32
    sp = lambda x: np.spacing(np.abs(np.asarray(x, F))).astype('f8')
    v = {cut: np.asarray(val[cut], F)}; out = {}
    for n in nodes:
        k = n['kind']; s = n['attrs']; a = [v[i] for i in n['inputs']]; p = [prm[i] for i in n['parameters']]
        if k == 'conv2d':
            ci, co, ker = s['in_channels'], s['out_channels'], s['kernel']; r = ker // 2; h, w = s['rows'], s['cols']
            pdd = np.pad(a[0].reshape(ci, h, w), ((0, 0), (r, r), (r, r))); W = p[0].reshape(co, ci, ker, ker)
            y = np.zeros((co, h, w), F); bud = np.zeros((co, h, w))
            for c in range(ci):
                for rr in range(ker):
                    for cc in range(ker):
                        t = np.multiply(W[:, c, rr, cc, None, None], pdd[None, c, rr:rr + h, cc:cc + w], dtype=F); y = np.add(y, t, dtype=F); bud += sp(t) + sp(y)
            if len(p) > 1:
                y = np.add(y, p[1].reshape(co, 1, 1), dtype=F); bud += sp(y)
        elif k == 'eval_batch_norm':
            c = s['channels']; mu, vr, ga, be = [z.reshape(c, 1, 1) for z in p]; den = np.sqrt(np.add(vr, F(s['epsilon']), dtype=F))
            t1 = np.subtract(a[0].reshape(c, s['rows'], s['cols']), mu, dtype=F); t2 = np.divide(t1, den, dtype=F); t3 = np.multiply(t2, ga, dtype=F); y = np.add(t3, be, dtype=F)
            bud = sp(t1) * np.abs(ga.astype('f8') / den.astype('f8')) + sp(t2) * np.abs(ga.astype('f8')) + sp(t3) + sp(y)
        elif k == 'relu':
            y = np.maximum(a[0], F(0)); bud = np.zeros(y.shape)
        elif k == 'add':
            y = np.add(a[0], a[1], dtype=F); bud = sp(y)
        elif k == 'spatial_mean':
            x = a[0].reshape(s['channels'], -1); acc = np.zeros(s['channels'], F); bud = np.zeros(s['channels'])
            for i in range(x.shape[1]):
                acc = np.add(acc, x[:, i], dtype=F); bud += sp(acc)
            y = np.divide(acc, F(x.shape[1]), dtype=F); bud = bud / x.shape[1] + sp(y)
        elif k == 'linear':
            x = a[0].reshape(s['cols']); W = p[0].reshape(s['out'], s['cols']); y = np.zeros(s['out'], F); bud = np.zeros(s['out'])
            for i in range(s['cols']):
                t = np.multiply(W[:, i], x[i], dtype=F); y = np.add(y, t, dtype=F); bud += sp(t) + sp(y)
            y = np.add(y, p[1], dtype=F); bud += sp(y)
        elif k == 'slice':
            y = a[0].reshape(-1)[s['start']:s['start'] + s['length']].copy(); bud = np.zeros(y.shape)
        elif k == 'sigmoid':
            with np.errstate(over='ignore'):
                y = np.divide(F(1), np.add(F(1), np.exp(-a[0]), dtype=F), dtype=F)
            bud = 2 * sp(y) + 2 * np.abs(1.0 / (1.0 + np.exp(-a[0].astype('f8'))) - y.astype('f8'))
        elif k == 'broadcast_multiply':
            y = np.multiply(a[0].reshape(n['shape']), a[1].reshape(s['channels'], 1, 1), dtype=F); bud = sp(y)
        elif k == 'broadcast_add':
            y = np.add(a[0].reshape(n['shape']), a[1].reshape(s['channels'], 1, 1), dtype=F); bud = sp(y)
        elif k == 'reshape':
            y = a[0].reshape(-1).copy(); bud = np.zeros(y.shape)
        elif k == 'gather':
            y = a[0].reshape(-1)[s['indices']]; bud = np.zeros(y.shape)
        else:
            raise ValueError(k)
        need(np.array_equal(np.asarray(y, F).reshape(-1).view('<u4'), np.asarray(val[n['id']], F).reshape(-1).view('<u4')),
             'The budget replay differs from the source store at ' + n['id'])
        v[n['id']] = y; out[n['id']] = bud
    return out


def _box_cut_images(net, component, box, images):
    """P: the product of the complete cut's exact per-word box images, every record authenticated against source, cut and box."""
    from .original_field_box import separating_cuts, _box_carrier, WORD_IMAGE_LAW
    source = net.source; source.authenticate(component)
    need(component in separating_cuts(net)['components'], 'Unproved complete source-separating cut')
    words, anchor, box_record = _box_carrier(net, component, box)
    cut_shape = tuple(source.shape(component['roles']['cut'])); ncut = int(np.prod(cut_shape)); recs = {}
    for rec in images:
        need(isinstance(rec, dict) and rec.get('law') == WORD_IMAGE_LAW and rec.get('id') == 'source-cut-word-image-' + digest({k: v for k, v in rec.items() if k != 'id'}),
             'An authenticated cut-word box image is required')
        need(rec['source'] == source.identity and rec['component'] == component['id'] and rec['box']['id'] == box_record['id'],
             'The image belongs to another source, cut or box')
        need(rec['cut_word'] not in recs, 'One image per cut word')
        recs[rec['cut_word']] = rec
    need(sorted(recs) == list(range(ncut)), 'Every cut word\'s exact box image is required: P is their product')
    bits = [np.asarray(sorted(int(e['bits']) for e in recs[w]['image']['words']), '<u4') for w in range(ncut)]
    vals = [b.view('f4') for b in bits]
    need(all(np.isfinite(v).all() and len(v) == len(set(v.tolist())) for v in vals), 'Finite distinct image words required')
    lo = np.asarray([v.min() for v in vals], 'f4'); hi = np.asarray([v.max() for v in vals], 'f4')
    ids = [recs[w]['id'] for w in range(ncut)]
    return dict(words=words, anchor=anchor, box_record=box_record, cut_shape=cut_shape, bits=bits, lo=lo, hi=hi,
                sizes=[len(b) for b in bits], images_digest=digest(ids))


def box_query_enclosure(net, component, box, images, pair, *, centre=None, roster=None, native_words=64):
    """A sound enclosure of the query `score[a] - score[b]` (a owns the tie) over every original of a declared box.

Every observation is `Phi(cut(x))` (`separating_cuts`). The realizable cut set C(B) lies in P, the product of the
2,048 exact per-word box images (`word_box_image`; `image_eq_reach`, `not_reach_excluded`), so a bound over P's hull
holds for every original of B. The plain enclosure is the source's own stores over the hull: each binary32 store is
monotone in each argument by the sign of its stored coefficient (RN monotone; `bnChain_monotone`/`bnChain_antitone`
for the stored normalization), so each endpoint is a source store at an endpoint; a sigmoid store is enclosed by
enumerating every input word. A rectifier straddling zero is enclosed, never assumed. `excluded` is returned only
when the enclosure's upper end is negative.

The decomposition is NOMINATING (float64, never a bound): per cut word the first-order swing of the difference row
`|dQ/dw| * range(Im(w))` at the centre's cut on its own cell, ranked; per score the same without the difference row;
the source's exact one-word swings over Im(w) (other words at the centre) on the top words; the source's Q at the
two vertices of P that extremize the linearization (points of P, NOT witnesses); and the first-order worst-case
rounding term by store, the contact a remainder bound must pay. The nominated set S is the cut words whose summed
upward first-order terms, plus that rounding term, reach the gap; when the rounding term alone reaches it S is empty
and the obstruction is the contact, not the words.
"""
    from .original_field_box import _source_cut
    from .source_carried_read import stamp
    from .shared_offset_field import native_array
    from .native_preimages import rank as _rank, word as _word
    graph = net.g; source = net.source
    a, b = pair; need(type(a) is int and type(b) is int and a < b, 'An ordered score pair (a < b, a owns the tie) is required')
    need(type(native_words) is int and native_words >= 0, 'A word count is required')
    PB = _box_cut_images(net, component, box, images); roles = component['roles']; cut = roles['cut']; cut_shape = PB['cut_shape']
    port = roles['original']; shape = tuple(source.shape(port)); lo_r = _rank(PB['anchor']).ravel()
    width = np.asarray([w.size for w in PB['words']], 'int64')
    if centre is None:
        x = _word(lo_r + (width - 1) // 2).astype('f4').reshape(shape); centre_rule = 'the middle admitted word of every coordinate'
    else:
        need(isinstance(centre, dict) and set(centre) == {port}, 'Supply exactly the centre original tensor inlet')
        x = native_array(centre[port], shape); r = _rank(x).ravel()
        need(np.all((r >= lo_r) & (r <= lo_r + width - 1)), 'The centre must be a box original'); centre_rule = 'declared'
    cb = _source_cut(net, component, x); need(cb is not None, 'The centre has a nonfinite source prefix')
    cbf = np.asarray(cb, 'f4').reshape(-1); cbits = cbf.view('<u4')
    need(all(int(cbits[w]) in set(PB['bits'][w].tolist()) for w in range(cbf.size)), 'The centre\'s cut lies outside a derived image: the image is refuted')
    cn = _consumer_nodes(graph); nscores = int(np.prod(source.shape(cn['scores'])))
    roster = np.arange(nscores, dtype='f4') if roster is None else np.asarray(roster, 'f4')
    nodes = _query_chain(graph, component, cn)
    need(nodes[-1]['id'] == cn['scores'], 'The chain ends at the scores')
    # 1. the sound enclosure: the source's stores over P's hull
    iv, widths, status, sig = _interval_program(graph, nodes, cut, PB['lo'], PB['hi'], cut_shape)
    sl, sh = iv[cn['scores']]; sl = sl.reshape(-1); sh = sh.reshape(-1)
    q_lo = Fraction(float(sl[a])) - Fraction(float(sh[b])); q_hi = Fraction(float(sh[a])) - Fraction(float(sl[b]))
    # 2. the centre's complete read
    reads, vals = _cut_reads(graph, component, cn, cbf[None], pair, roster, cut_shape); centre_read = reads[0]
    val = {k: np.asarray(v)[0] for k, v in vals.items() if k != cn['roster']}
    # 3. the nominating decomposition (float64)
    adj_a = _query_adjoint(graph, nodes, cut, val, {a: 1.0}); adj_b = _query_adjoint(graph, nodes, cut, val, {b: 1.0})
    ja = adj_a[cut].reshape(-1); jb = adj_b[cut].reshape(-1); J = ja - jb
    dlo = PB['lo'].astype('f8') - cbf.astype('f8'); dhi = PB['hi'].astype('f8') - cbf.astype('f8')
    up = np.maximum(J * dlo, J * dhi); dn = np.minimum(J * dlo, J * dhi); term = up - dn
    span = dhi - dlo; wid_a = float((np.abs(ja) * span).sum() / 2.0 ** -20); wid_b = float((np.abs(jb) * span).sum() / 2.0 ** -20)
    unit = 2.0 ** -20; ranked = [int(i) for i in np.argsort(-term, kind='stable')]
    cum = np.cumsum(term[ranked]) / unit; upr = [int(i) for i in np.argsort(-up, kind='stable')]; cum_up = np.cumsum(up[upr]) / unit
    hw, ww = cut_shape[1], cut_shape[2]
    decomposition = [dict(cut_word=w, channel=w // (hw * ww), square=w % (hw * ww), image_words=PB['sizes'][w], dQ_dw=float(J[w]),
                          below=float(dlo[w]), above=float(dhi[w]), up_units=float(up[w] / unit), down_units=float(dn[w] / unit),
                          term_units=float(term[w] / unit), cumulative_units=float(cum[k])) for k, w in enumerate(ranked)]
    # the source's exact one-word swings on the top words, and the linearization's extreme vertices of P
    top = ranked[:native_words]; batch = [cbf[None]]; owners = [None]
    for w in top:
        for v in PB['bits'][w].view('f4'):
            c = cbf.copy(); c[w] = v; batch.append(c[None]); owners.append(w)
    vup = np.where(J > 0, PB['hi'], np.where(J < 0, PB['lo'], cbf)).astype('f4'); vdn = np.where(J > 0, PB['lo'], np.where(J < 0, PB['hi'], cbf)).astype('f4')
    batch += [vup[None], vdn[None]]; owners += ['v_up', 'v_down']; cuts = np.concatenate(batch); qs = []
    for s0 in range(0, len(cuts), 256):
        rr, _ = _cut_reads(graph, component, cn, cuts[s0:s0 + 256], pair, roster, cut_shape); qs.extend(r_['Q'] for r_ in rr)
    one_word = []
    for w in top:
        q = [qs[i] for i, o in enumerate(owners) if o == w]
        one_word.append(dict(cut_word=w, values=len(q), Q_min=str(min(q)), Q_max=str(max(q)), swing_units=float((max(q) - min(q)) / Fraction(unit)),
                             first_order_term_units=float(term[w] / unit)))
    vert = {o: dict(Q=str(qs[i]), Q_units=float(qs[i] / Fraction(unit)), linear_units=float((centre_read['Q'] + Fraction(float((up if o == 'v_up' else dn).sum()))) / Fraction(unit)))
            for i, o in enumerate(owners) if o in ('v_up', 'v_down')}
    budget = _rounding_budget(graph, nodes, cut, val); adj_q = {k: adj_a[k] - adj_b[k] for k in adj_a}
    rows = [dict(node=n['id'], kind=n['kind'], units=float((np.abs(adj_q[n['id']]).reshape(-1) * budget[n['id']].reshape(-1)).sum() / unit),
                 sensitivity=float(np.abs(adj_q[n['id']]).sum())) for n in nodes]
    rows = [r_ for r_ in rows if r_['units'] > 0]; contact = float(sum(r_['units'] for r_ in rows))
    # 4. the verdict (the sound enclosure decides), and the nomination
    gap = -centre_read['Q']; gap_units = float(gap / Fraction(unit)); up_total = float(up.sum() / unit)
    if contact >= gap_units:
        S_words, S_reason = [], 'the first-order rounding term alone reaches the gap: no cut-word set carries the width; the obstruction is the contact'
    elif up_total + contact < gap_units:
        S_words, S_reason = [], 'the first-order account closes with its rounding term (nominating; a sound remainder is owed)'
    else:
        k = int(np.searchsorted(cum_up, gap_units - contact)) + 1; S_words = upr[:k]
        S_reason = 'the smallest set of cut words whose upward first-order terms plus the rounding term reach the gap'
    excluded = q_hi < 0
    result = dict(law=BOX_QUERY_ENCLOSURE_LAW, source=source.identity, component=component['id'], box=PB['box_record'],
        images=dict(digest=PB['images_digest'], words=len(PB['bits']), constant=int(sum(1 for s_ in PB['sizes'] if s_ == 1)),
                    product_log10=float(sum(np.log10(s_) for s_ in PB['sizes'])), hull='per cut word, the least and greatest attained word of its exact image'),
        pair=[a, b], query=f'score[{a}] - score[{b}] >= 0, {a} owns the tie', roster=dict(size=int(roster.size), ascending=True),
        centre=dict(rule=centre_rule, original=stamp(x), cut=stamp(cb), read=dict(centre_read, Q=str(centre_read['Q']), rival_gap=str(centre_read['rival_gap']))),
        chain=[dict(node=n['id'], kind=n['kind'], inputs=n['inputs'], parameters=n['parameters']) for n in nodes],
        enclosure=dict(Q=[str(q_lo), str(q_hi)], Q_units=[float(q_lo / Fraction(unit)), float(q_hi / Fraction(unit))],
                       scores={str(a): [int(sl[a:a + 1].view('<u4')[0]), int(sh[a:a + 1].view('<u4')[0])], str(b): [int(sl[b:b + 1].view('<u4')[0]), int(sh[b:b + 1].view('<u4')[0])]},
                       form='hi(score[a]) - lo(score[b]): the stores enclose each score; no native store holds their difference',
                       widths=widths, sigmoid=sig, rectifiers=status),
        decomposition=dict(at='the centre\'s cut on its own cell (float64 reverse mode over the source\'s stores; nominates)',
                           words=decomposition, up_units=up_total, down_units=float(dn.sum() / unit),
                           difference_row_units=float(term.sum() / unit),
                           per_score_units={str(a): wid_a, str(b): wid_b, 'sum': wid_a + wid_b,
                                            'form': 'first-order width of each score alone; their sum is the width without the difference row'},
                           one_word_native=one_word, vertices=vert,
                           contact=dict(first_order_units=contact, rows=sorted(rows, key=lambda r_: -r_['units']),
                                        form='sum over stores of |dQ/dstore| times the store\'s summed operation spacings at the centre (nominates)')),
        verdict=dict(status='excluded' if excluded else 'unresolved', margin_units=float(-q_hi / Fraction(unit)) if excluded else None,
                     gap_units=gap_units, nominated=S_words, nominated_reason=S_reason,
                     walk=dict(words=len(S_words), note='a joint walk replaces P by the joint image on its words; it shrinks only their first-order terms '
                                                       f'({up_total:.1f} units upward over all words) and never the rounding term')),
        proof=_ENCLOSURE_DECLARATIONS,
        grade='The enclosure is sound on P (hence on every original of the box) and claims nothing beyond it. `excluded` is a uniform '
              'result on the box through the superset; `unresolved` is not reachable. The decomposition, the vertices and the contact '
              'term are nominating reads; a point of P is not a witness; a nominated word is a word, never coverage.',
        source_executions=0, original_model_queries=0)
    result['id'] = 'source-box-query-enclosure-' + digest(result)
    return result


def _close(x, y, tol=1e-9):
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) == set(y) and all(_close(x[k], y[k], tol) for k in x)
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(_close(u, v, tol) for u, v in zip(x, y))
    if isinstance(x, float) and isinstance(y, (int, float)) and not isinstance(y, bool):
        return abs(x - y) <= tol * max(1.0, abs(x), abs(y))
    return x == y


def verify_box_query_enclosure(net, component, box, images, record):
    """Replay an enclosure from the saved images without any search: authenticate the record, re-read every store over P's hull
and the centre, and compare. The sound fields (images, box, pair, chain, endpoints, rectifier status, the source's reads,
the verdict) must be equal; the float64 nominating fields equal to 1e-9. A changed source, box, image set, pair,
coefficient or bound is refused."""
    need(isinstance(record, dict) and record.get('law') == BOX_QUERY_ENCLOSURE_LAW
         and record.get('id') == 'source-box-query-enclosure-' + digest({k: v for k, v in record.items() if k != 'id'}), 'An authenticated box query enclosure is required')
    need(record['source'] == net.source.identity and record['component'] == component['id'], 'The enclosure belongs to another source or cut')
    pair = tuple(record['pair']); top = len(record['decomposition']['one_word_native'])
    again = box_query_enclosure(net, component, box, images, (int(pair[0]), int(pair[1])), native_words=top)
    need(again['box']['id'] == record['box']['id'], 'The enclosure belongs to another box')
    need(again['images'] == record['images'], 'The image set differs')
    for key in ('pair', 'query', 'centre', 'chain', 'enclosure', 'verdict'):
        need(_close(again[key], record[key], 0.0) if key != 'centre' else _close(again[key], record[key]), 'The replay differs: ' + key)
    need(_close(again['decomposition'], record['decomposition']), 'The replay differs: decomposition')
    return dict(verified=True, id=record['id'], verdict=record['verdict']['status'], Q_units=record['enclosure']['Q_units'])


def nominate_box_words(record, *, supplied=None, limit=64):
    """FULL-4's nominator from an enclosure's decomposition: the cut words ranked by their first-order term, with their share of
the gap, what was supplied and what the reader found."""
    need(isinstance(record, dict) and record.get('law') == BOX_QUERY_ENCLOSURE_LAW
         and record.get('id') == 'source-box-query-enclosure-' + digest({k: v for k, v in record.items() if k != 'id'}), 'An authenticated box query enclosure is required')
    d = record['decomposition']; gap = record['verdict']['gap_units']; words = d['words'][:limit]
    out = dict(law=BOX_WORD_NOMINATION_LAW, enclosure=record['id'], source=record['source'], box=record['box']['id'], pair=record['pair'],
               supplied=supplied or dict(box=record['box']['id'], pair=record['pair'], cut=record['component']),
               found=dict(nominated=record['verdict']['nominated'], reason=record['verdict']['nominated_reason'], gap_units=gap,
                          up_units=d['up_units'], difference_row_units=d['difference_row_units'], contact_units=d['contact']['first_order_units'],
                          ranked=[dict(w, share_of_gap=w['term_units'] / gap) for w in words],
                          squares=sorted({w['square'] for w in words}), channels=sorted({w['channel'] for w in words})),
               grade='Nominating: first-order reads at the centre, never a bound and never coverage; a nominated word is a word.')
    out['id'] = 'source-box-word-nomination-' + digest(out)
    return out


# ------------------------------------------------------------------------------------------------------------------
# The box in the IDEAL (A3 lane IDEAL, 2026-11-08): the exact-arithmetic function the learned constants define on the
# continuum box, enclosed by a first-order Taylor model with derived second-order sources and frame constancy on every
# gating node; no rounding of the source is bounded here (the realization is the applied layer, carried as an annotation).
# New entry points only; every function above is unchanged.
BOX_IDEAL_ENCLOSURE_LAW = 'source-box-ideal-enclosure/v1'
BOX_IDEAL_CHART_LAW = 'source-box-ideal-chart/v1'
_IDEAL_P = 160                       # exact passes: integers at scale 2^-160, outward (floor / ceil) at every irrational store
_IDEAL_U = 2.0 ** -53                # float64 unit roundoff
_IDEAL_INFL = 1.0 + 2.0 ** -30       # covers the summation error of any nonnegative float64 bound of at most 2^20 terms
_IDEAL_TINY = 2.0 ** -1000           # covers underflow of a nonnegative bound
_IDEAL_DECLARATIONS = ['AtlasMechanics.Recovered.NativeSecantField.sigmoid_centered_increment',
                       'AtlasMechanics.Recovered.IdealBoxEnclosure.product_increment',
                       'AtlasMechanics.Recovered.IdealBoxEnclosure.frame_constant_rectifier',
                       'AtlasMechanics.Recovered.IdealBoxEnclosure.relaxed_rectifier',
                       'AtlasMechanics.Recovered.IdealBoxEnclosure.first_order_enclosure',
                       'AtlasMechanics.Recovered.IdealBoxEnclosure.ideal_box_decision',
                       'AtlasMechanics.Recovered.NormalizedSetDecision.first_max_pair_iff']


def _gam(p):
    return p * _IDEAL_U / (1 - p * _IDEAL_U)


def _up(x):
    return np.asarray(x, 'f8') * _IDEAL_INFL + _IDEAL_TINY


def _xint(a):
    """Binary32 or float64 constants as exact integers at scale 2^-P (object array)."""
    f = np.asarray(a, 'f8'); out = np.empty(f.size, object)
    for i, v in enumerate(f.ravel().tolist()):
        n, d = float(v).as_integer_ratio(); need((n << _IDEAL_P) % d == 0, 'A constant below the fixed-point grain')
        out[i] = (n << _IDEAL_P) // d
    return out.reshape(f.shape)


def _xgrid(a, rnd):
    """Float64 values onto the 2^-P grid, rounded down (rnd < 0) or up (rnd > 0): integers (object array)."""
    f = np.asarray(a, 'f8'); out = np.empty(f.size, object)
    for i, v in enumerate(f.ravel().tolist()):
        n, d = float(v).as_integer_ratio(); out[i] = (n << _IDEAL_P) // d if rnd < 0 else -((-(n << _IDEAL_P)) // d)
    return out.reshape(f.shape)


def _xfloor(x, s):
    return np.vectorize(lambda v: v >> s, otypes=[object])(x)


def _xceil(x, s):
    return np.vectorize(lambda v: -((-v) >> s), otypes=[object])(x)


def _xf(x, rnd):
    """Integers at scale 2^-P as float64, rounded down (rnd < 0) or up (rnd > 0)."""
    flat = np.asarray(x, object).ravel(); out = np.empty(flat.size)
    for i, v in enumerate(flat.tolist()):
        f = v / (1 << _IDEAL_P); e = Fraction(f) * (1 << _IDEAL_P)
        if rnd < 0 and e > v:
            f = float(np.nextafter(f, -np.inf))
        if rnd > 0 and e < v:
            f = float(np.nextafter(f, np.inf))
        out[i] = f
    return out.reshape(np.shape(x))


def _iexp(X):
    """exp(X / 2^P) enclosed: integers (lo, hi) at scale 2^-P. Taylor series of exp(t), 0 <= t <= 2^-12, 25 terms with its
tail bound, squared back m times, outward at every step; a negative argument is the reciprocal."""
    P = _IDEAL_P; A = -X if X < 0 else X; m = max(0, A.bit_length() - P + 12); G = P + m + 64
    need(G < 383, 'A sigmoid argument beyond the enclosure range')
    T = A << 64; one = 1 << G; lo = hi = tl = th = one
    for j in range(1, 25):
        tl = (tl * T) // (j << G); th = -((-(th * T)) // (j << G)); lo += tl; hi += th
    hi += 1                                            # the tail: sum_{j>=25} t^j/j! < 2^(G-383) < one unit at scale 2^-G
    for _ in range(m):
        lo = (lo * lo) >> G; hi = -((-(hi * hi)) >> G)
    if X < 0:
        lo, hi = (one * one) // hi, -((-(one * one)) // lo)
    return lo >> (G - P), -((-hi) >> (G - P))


_SIG_SAT = 111  # A14 (lane KERNEL14): 111 > 160 ln 2 = 110.90..., so e^-111 < 2^-160 = one unit at scale 2^-P


def _isig(lo, hi):
    """The exact sigmoid over [lo, hi] (scale 2^-P), outward: it is increasing, so the endpoints' enclosures bound it.

    THE SATURATION RULE (A14, lane KERNEL14; the floor's totality on the raw interface). At an endpoint t >= 111 the
    sigmoid lies in [1 - 2^-160, 1] (1 - sigmoid(t) = 1/(1 + e^t) < e^-t < 2^-160), at t <= -111 in [0, 2^-160]
    (sigmoid(t) < e^t); so those endpoints take one unit below one, or one unit, without calling `_iexp`, which refuses
    at |t| >= 2^146 and whose squarings grow with e^|t| long before that. Inside (-111, 111) nothing changes, and past it
    the rule returns the grid words `_iexp` would have given (one - 1 and 1 at P = 160)."""
    P = _IDEAL_P; one = 1 << P; sat = _SIG_SAT << P
    if lo >= sat:
        low = one - 1
    elif lo <= -sat:
        low = 0
    else:
        low = (one * one) // (one + _iexp(-lo)[1])
    if hi >= sat:
        high = one
    elif hi <= -sat:
        high = 1
    else:
        high = -((-(one * one)) // (one + _iexp(-hi)[0]))
    return low, high


def _ideal_bn_scale(p):
    """The ideal normalization's scale gamma / sqrt(var + eps) per channel, enclosed: integers at scale 2^-P."""
    from math import isqrt
    P = _IDEAL_P; vr, ga = _xint(p[1]).ravel(), _xint(p[2]).ravel(); eps = _xint(np.asarray([p[4]], 'f8'))[0]
    kl = np.empty(vr.size, object); kh = np.empty(vr.size, object)
    for c in range(vr.size):
        V = (vr[c] + eps) << P; need(V > 0, 'A positive normalization variance is required'); s = isqrt(V); s1 = s if s * s == V else s + 1
        g = ga[c] << P
        if g >= 0:
            kl[c], kh[c] = g // s1, -((-g) // s)
        else:
            kl[c], kh[c] = g // s, -((-g) // s1)
    return kl, kh


def _ideal_params(graph, n, prm):
    p = [prm[k] for k in n['parameters']]
    if n['kind'] == 'eval_batch_norm':
        p = p + [np.float32(n['attrs']['epsilon'])]
    return p


def _ideal_exact_op(n, a, p):
    """One IDEAL store over an input box, exact: integers at scale 2^-P; every rational store exact, the normalization's
square root and the sigmoid enclosed outward. Affine stores are exact over a box (one affine map, sign-selected)."""
    P = _IDEAL_P; k = n['kind']; s = n['attrs']
    if k == 'conv2d':
        (xl, xh) = a[0]; ci, co, h, w, ker = [s[z] for z in ('in_channels', 'out_channels', 'rows', 'cols', 'kernel')]; r = ker // 2
        pl = np.zeros((ci, h + 2 * r, w + 2 * r), object); ph = np.zeros((ci, h + 2 * r, w + 2 * r), object)
        pl[:, r:r + h, r:r + w] = xl.reshape(ci, h, w); ph[:, r:r + h, r:r + w] = xh.reshape(ci, h, w)
        Wf = np.asarray(p[0], 'f8').reshape(co, ci, ker, ker); Wi = _xint(Wf)
        yl = np.zeros((co, h, w), object); yh = np.zeros((co, h, w), object)
        for c in range(ci):
            for rr in range(ker):
                for cc in range(ker):
                    wv = Wi[:, c, rr, cc][:, None, None]; pos = (Wf[:, c, rr, cc] >= 0)[:, None, None]
                    p1 = wv * pl[None, c, rr:rr + h, cc:cc + w]; p2 = wv * ph[None, c, rr:rr + h, cc:cc + w]
                    yl = yl + np.where(pos, p1, p2); yh = yh + np.where(pos, p2, p1)
        if len(p) > 1:
            bb = _xint(p[1]).reshape(co, 1, 1); yl = yl + bb * (1 << P); yh = yh + bb * (1 << P)
        return _xfloor(yl, P), _xceil(yh, P)
    if k == 'eval_batch_norm':
        (xl, xh) = a[0]; c = s['channels']; mu, be = _xint(p[0]).reshape(c, 1, 1), _xint(p[3]).reshape(c, 1, 1)
        kl, kh = _ideal_bn_scale(p); kl = kl.reshape(c, 1, 1); kh = kh.reshape(c, 1, 1)
        tl = xl.reshape(c, s['rows'], s['cols']) - mu; th = xh.reshape(c, s['rows'], s['cols']) - mu
        cs = [tl * kl, tl * kh, th * kl, th * kh]
        lo = np.minimum.reduce(cs) + be * (1 << P); hi = np.maximum.reduce(cs) + be * (1 << P)
        return _xfloor(lo, P), _xceil(hi, P)
    if k == 'relu':
        return np.maximum(a[0][0], 0), np.maximum(a[0][1], 0)
    if k == 'add':
        return a[0][0] + a[1][0], a[0][1] + a[1][1]
    if k == 'spatial_mean':
        xl = a[0][0].reshape(s['channels'], -1); xh = a[0][1].reshape(s['channels'], -1); m = xl.shape[1]
        need(m & (m - 1) == 0, 'A power-of-two mean is required'); sh = m.bit_length() - 1
        return _xfloor(xl.sum(1), sh), _xceil(xh.sum(1), sh)
    if k == 'linear':
        need(s['rows'] == 1, 'One-row linear stores only')
        xl = a[0][0].reshape(s['cols']); xh = a[0][1].reshape(s['cols']); Wf = np.asarray(p[0], 'f8').reshape(s['out'], s['cols']); Wi = _xint(Wf)
        yl = np.zeros(s['out'], object); yh = np.zeros(s['out'], object)
        for i in range(s['cols']):
            pos = Wf[:, i] >= 0; p1 = Wi[:, i] * xl[i]; p2 = Wi[:, i] * xh[i]
            yl = yl + np.where(pos, p1, p2); yh = yh + np.where(pos, p2, p1)
        bb = _xint(p[1]).ravel() * (1 << P)
        return _xfloor(yl + bb, P), _xceil(yh + bb, P)
    if k == 'slice':
        st, ln = s['start'], s['length']
        return a[0][0].reshape(-1)[st:st + ln].copy(), a[0][1].reshape(-1)[st:st + ln].copy()
    if k == 'sigmoid':
        xl, xh = a[0]; yl = np.empty(xl.size, object); yh = np.empty(xl.size, object)
        for i, (u, v) in enumerate(zip(xl.ravel().tolist(), xh.ravel().tolist())):
            yl[i] = _isig(u, u)[0]; yh[i] = _isig(v, v)[1]
        return yl.reshape(xl.shape), yh.reshape(xh.shape)
    if k == 'broadcast_multiply':
        c = s['channels']; xl = a[0][0].reshape(n['shape']); xh = a[0][1].reshape(n['shape'])
        gl = a[1][0].reshape(c, 1, 1); gh = a[1][1].reshape(c, 1, 1); cs = [xl * gl, xl * gh, xh * gl, xh * gh]
        return _xfloor(np.minimum.reduce(cs), P), _xceil(np.maximum.reduce(cs), P)
    if k == 'broadcast_add':
        c = s['channels']
        return a[0][0].reshape(n['shape']) + a[1][0].reshape(c, 1, 1), a[0][1].reshape(n['shape']) + a[1][1].reshape(c, 1, 1)
    if k == 'reshape':
        return a[0][0].reshape(-1).copy(), a[0][1].reshape(-1).copy()
    if k == 'gather':
        ix = s['indices']
        return a[0][0].reshape(-1)[ix], a[0][1].reshape(-1)[ix]
    raise ValueError(k)


def _ideal_exact(graph, nodes, start, lo, hi):
    """The IDEAL chain over an input box [lo, hi] (exact integers at scale 2^-P): every node's enclosure."""
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}; iv = {start: (lo, hi)}
    for n in nodes:
        iv[n['id']] = _ideal_exact_op(n, [iv[k] for k in n['inputs']], _ideal_params(graph, n, prm))
    return iv


def _ideal_matrix(n, p):
    """An affine store's linear part as a dense float64 matrix of exact entries (output by input), with its inner dimension."""
    k = n['kind']; s = n['attrs']
    if k == 'conv2d':
        ci, co, h, w, ker = [s[z] for z in ('in_channels', 'out_channels', 'rows', 'cols', 'kernel')]; r = ker // 2
        W = np.asarray(p[0], 'f8').reshape(co, ci, ker, ker); A = np.zeros((co, h, w, ci, h, w))
        for kr in range(ker):
            for kc in range(ker):
                for i in range(h):
                    ii = i + kr - r
                    for j in range(w):
                        jj = j + kc - r
                        if 0 <= ii < h and 0 <= jj < w:
                            A[:, i, j, :, ii, jj] = W[:, :, kr, kc]
        return A.reshape(co * h * w, ci * h * w)
    if k == 'spatial_mean':
        c = s['channels']; m = s['rows'] * s['cols']; A = np.zeros((c, c * m))
        for i in range(c):
            A[i, i * m:(i + 1) * m] = 1.0 / m
        return A
    if k == 'linear':
        return np.asarray(p[0], 'f8').reshape(s['out'], s['cols'])
    raise ValueError(k)


def _ideal_taylor(graph, nodes, cut, beta, dlo, dhi, *, scores=None, pair=None):
    """The IDEAL consumer over the cut box c_b + [dlo, dhi] as a first-order Taylor model, node by node.

Every node's value is v(c) = beta + M z + e with z = (d, eps): d = c - c_b in [dlo, dhi], eps in [-1, 1]^K one noise
symbol per derived second-order source, |e| <= rho the float64 envelope (Higham gamma per product, the base values'
radii, the constants' radii). Affine stores are exact maps of M; a rectifier is a frame (one-signed pre-activation over
the box: identity or zero) or, straddling, the owned relaxation with one noise symbol; a sigmoid takes the owned
centered increment over its input's range (`sigmoid_centered_increment`: slope k, radius r) with one noise symbol r * Delta;
a product takes the identity xg - x0g0 = x0 dg + g0 dx + dx dg with one noise symbol |dx| |dg| per element. Returns the
per-node frames and sources and, at the scores, the pair's query and every rival against the pair."""
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}; u = _IDEAL_U
    n0 = dlo.size; need(np.all(dlo <= 0) and np.all(dhi >= 0), 'The base point lies in the cut box')
    a_ = np.maximum(-dlo, dhi); wt = [a_]; sources = []; frames = {}; bands = {}; nodes_out = []
    st = {cut: (np.eye(n0), np.zeros(n0))}
    base = {k: (_xf(lo, -1).reshape(-1), _xf(hi, 1).reshape(-1)) for k, (lo, hi) in beta.items()}

    def W():
        return np.concatenate(wt)

    def pad(M):
        w = sum(x.size for x in wt)
        return M if M.shape[1] == w else np.concatenate([M, np.zeros((M.shape[0], w - M.shape[1]))], 1)

    def lin(M):
        return _up(np.abs(M) @ W()[:M.shape[1]])

    def rng(nid, M, rho):
        Mp = np.maximum(M[:, :n0], 0); Mm = np.maximum(-M[:, :n0], 0); nz = _up(np.abs(M[:, n0:]).sum(1)) if M.shape[1] > n0 else 0.0
        hi = _up(Mp @ dhi + Mm @ (-dlo)) + nz + rho; lo = _up(Mp @ (-dlo) + Mm @ dhi) + nz + rho
        bl, bh = base[nid]
        return np.nextafter(bl - lo, -np.inf) - _IDEAL_TINY, np.nextafter(bh + hi, np.inf) + _IDEAL_TINY

    def noise(nid, mag):
        k0 = sum(x.size for x in wt); mag = _up(mag); wt.append(np.ones(mag.size)); sources.append(dict(node=nid, columns=[k0, k0 + mag.size], max=float(mag.max()), sum=float(mag.sum())))
        return np.diag(mag)

    for n in nodes:
        k = n['kind']; s = n['attrs']; p = _ideal_params(graph, n, prm); ins = n['inputs']
        if k in ('conv2d', 'spatial_mean', 'linear'):
            A = _ideal_matrix(n, p); M, rho = st[ins[0]]; aA = np.abs(A)
            Mn = A @ M; rn = _up(aA @ rho + _gam(A.shape[1] + 1) * (aA @ lin(M)))
        elif k == 'eval_batch_norm':
            M, rho = st[ins[0]]; m = s['rows'] * s['cols']; kl, kh = _ideal_bn_scale(p)
            kf = 0.5 * (_xf(kl, -1) + _xf(kh, 1)); eta = _up(np.maximum(_xf(kh, 1) - kf, kf - _xf(kl, -1)))
            kf, eta = np.repeat(kf, m), np.repeat(eta, m)
            Mn = kf[:, None] * M; rn = _up((np.abs(kf) + eta) * rho + (u * np.abs(kf) + eta) * lin(M))
        elif k == 'relu':
            M, rho = st[ins[0]]; lo, hi = rng(ins[0], M, rho)
            act = lo > 0; ina = hi <= 0; strad = ~(act | ina)
            frames[n['id']] = dict(elements=int(lo.size), active=int(act.sum()), inactive=int(ina.sum()), straddle=int(strad.sum()),
                                   least_active_margin=float(lo[act].min()) if act.any() else None,
                                   least_inactive_margin=float(-hi[ina].max()) if ina.any() else None,
                                   pattern=''.join(np.where(act, 'a', np.where(ina, 'i', 's')).tolist()),
                                   straddling=[dict(element=int(i), lo=float(lo[i]), hi=float(hi[i])) for i in np.flatnonzero(strad)[:64]])
            lam = np.where(act, 1.0, 0.0)
            if strad.any():
                lam = np.where(strad, hi / (hi - lo), lam); mu_ = np.where(strad, np.maximum(-lam * lo, (1 - lam) * hi), 0.0)
                idx = np.flatnonzero(strad); Mn = pad(lam[:, None] * M); rn = _up(lam * rho + u * lam * lin(M))
                cols = np.zeros((lo.size, idx.size)); cols[idx] = noise(n['id'] + ':relaxation', mu_[idx]); Mn = np.concatenate([Mn, cols], 1)
            else:
                Mn = lam[:, None] * M; rn = lam * rho
        elif k == 'sigmoid':
            M, rho = st[ins[0]]; lo, hi = rng(ins[0], M, rho); dl = lin(M) + rho
            Il, Ih = _xgrid(lo, -1), _xgrid(hi, 1); L_ = np.empty(lo.size, object); U_ = np.empty(lo.size, object)
            for i in range(lo.size):
                L_[i] = _isig(Il[i], Il[i])[0]; U_[i] = _isig(Ih[i], Ih[i])[1]
            lw, up_ = _xf(L_, -1), _xf(U_, 1); kq = [(Fraction(l) * (1 - Fraction(h)) + Fraction(h) * (1 - Fraction(l))) / 2 for l, h in zip(lw.tolist(), up_.tolist())]
            rq = [(Fraction(h) * (1 - Fraction(l)) - Fraction(l) * (1 - Fraction(h))) / 2 for l, h in zip(lw.tolist(), up_.tolist())]
            kf = np.asarray([float(x) for x in kq]); eta = _up(np.asarray([float(abs(Fraction(f) - x)) for f, x in zip(kf.tolist(), kq)]))
            rf = _up(np.asarray([float(x) for x in rq]) * (1 + 2 * u))
            bands[n['id']] = dict(input_lo=lo.tolist(), input_hi=hi.tolist(), lower=lw.tolist(), upper=up_.tolist(), slope=kf.tolist(), radius=rf.tolist(),
                                  delta=dl.tolist(), sign=('positive' if lo.min() > 0 else 'negative' if hi.max() < 0 else 'mixed'),
                                  one_signed=int(((lo > 0) | (hi < 0)).sum()), elements=int(lo.size))
            Mn = kf[:, None] * M; rn = _up((np.abs(kf) + eta) * rho + (u * np.abs(kf) + eta) * lin(M))
            Mn = np.concatenate([pad(Mn), noise(n['id'], rf * dl)], 1)
        elif k == 'broadcast_multiply':
            (Mx, rx), (Mg, rg) = st[ins[0]], st[ins[1]]; c = s['channels']; m = Mx.shape[0] // c
            xl, xh = base[ins[0]]; gl, gh = base[ins[1]]; xf = 0.5 * (xl + xh); tx = _up(np.maximum(xh - xf, xf - xl))
            gf = 0.5 * (gl + gh); tg = _up(np.maximum(gh - gf, gf - gl)); E = np.repeat(np.arange(c), m)
            Mx, Mg = pad(Mx), pad(Mg); lx, lg = lin(Mx), lin(Mg)[E]
            Mn = xf[:, None] * Mg[E] + gf[E][:, None] * Mx
            rn = _up((np.abs(xf) + tx) * rg[E] + (np.abs(gf[E]) + tg[E]) * rx + tx * lg + tg[E] * lx + _gam(2) * (np.abs(xf) * lg + np.abs(gf[E]) * lx))
            Mn = np.concatenate([Mn, noise(n['id'], (lx + rx) * (lg + rg[E]))], 1)
        elif k == 'broadcast_add':
            (Mx, rx), (Mo, ro) = st[ins[0]], st[ins[1]]; c = s['channels']; m = Mx.shape[0] // c; E = np.repeat(np.arange(c), m)
            Mx, Mo = pad(Mx), pad(Mo)[E]; Mn = Mx + Mo; rn = _up(rx + ro[E] + u * (lin(Mx) + lin(Mo)))
        elif k == 'add':
            (M1, r1), (M2, r2) = st[ins[0]], st[ins[1]]; M1, M2 = pad(M1), pad(M2); Mn = M1 + M2; rn = _up(r1 + r2 + u * (lin(M1) + lin(M2)))
        elif k == 'slice':
            M, rho = st[ins[0]]; a0, ln = s['start'], s['length']; Mn = M[a0:a0 + ln].copy(); rn = rho[a0:a0 + ln].copy()
        elif k == 'gather':
            M, rho = st[ins[0]]; ix = np.asarray(s['indices']); Mn = M[ix]; rn = rho[ix]
        elif k == 'reshape':
            M, rho = st[ins[0]]; Mn, rn = M, rho
        else:
            raise ValueError(k)
        need(np.isfinite(Mn).all() and np.isfinite(rn).all(), 'A nonfinite Taylor coefficient at ' + n['id'])
        st[n['id']] = (Mn, rn)
        nodes_out.append(dict(node=n['id'], kind=k, columns=int(Mn.shape[1]), first_order_max=float(lin(Mn[:, :n0]).max()) if Mn.size else 0.0,
                              envelope_max=float(rn.max()) if rn.size else 0.0))
        # free what no later node reads
        last = {i for m_ in nodes[nodes.index(n) + 1:] for i in m_['inputs']}
        for key in [q for q in st if q not in last and q != n['id']]:
            del st[key]
    out = dict(frames=frames, bands=bands, sources=sources, nodes=nodes_out, width=int(sum(x.size for x in wt)))
    if scores is not None:
        M, rho = st[scores]; Wv = W(); a, b = pair; bl, bh = base[scores]

        def diff(i, j):
            D = M[i] - M[j] if np.ndim(i) == 0 else M[i] - M[j][None]
            D = np.atleast_2d(D); Dp = np.maximum(D[:, :n0], 0); Dm = np.maximum(-D[:, :n0], 0)
            up_lin = _up(Dp @ dhi + Dm @ (-dlo)); dn_lin = _up(Dp @ (-dlo) + Dm @ dhi)
            nz = _up(np.abs(D[:, n0:]) @ Wv[n0:D.shape[1]]) if D.shape[1] > n0 else np.zeros(D.shape[0])
            env = _up(np.atleast_1d(rho[i]) + rho[j] + u * (np.abs(M[i]) @ Wv[:M.shape[1]] + np.abs(M[j]) @ Wv[:M.shape[1]]))
            return up_lin, dn_lin, nz, env, D
        up_lin, dn_lin, nz, env, D = diff(a, b)
        by_source = [dict(node=s_['node'], units=float(_up(np.abs(D[0, s_['columns'][0]:s_['columns'][1]]).sum()) / 2.0 ** -20)) for s_ in sources]
        out['query'] = dict(J=D[0, :n0].tolist(), up=float(up_lin[0]), down=float(dn_lin[0]), noise=float(nz[0]), envelope=float(env[0]),
                            noise_by_source=by_source)
        riv = np.asarray([i for i in range(M.shape[0]) if i not in (a, b)], 'int64')
        if riv.size:
            ra = diff(riv, a); rb = diff(riv, b)
            out['rivals'] = dict(index=riv.tolist(), up_a=_up(ra[0] + ra[2] + ra[3]).tolist(), up_b=_up(rb[0] + rb[2] + rb[3]).tolist())
        else:
            out['rivals'] = dict(index=[], up_a=[], up_b=[])
    return out


def _ideal_box_objects(net, component, box, centre=None):
    """B_real, the ideal stem's exact range over it (P_ideal: the product of the 2,048 cut words' exact intervals) and the
ideal cut at the centre c_b."""
    from .original_field_box import _box_carrier
    from .shared_offset_field import native_array
    from .native_preimages import rank as _rank, word as _word
    graph = net.g; source = net.source; source.authenticate(component); roles = component['roles']
    words, anchor, box_record = _box_carrier(net, component, box); port = roles['original']; shape = tuple(source.shape(port))
    lower = native_array(box['lower'], shape); upper = native_array(box['upper'], shape)
    need(np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)) and np.all(lower <= upper), 'Ordered finite box endpoints required')
    lo_r = _rank(anchor).ravel(); width = np.asarray([w.size for w in words], 'int64')
    if centre is None:
        x = _word(lo_r + (width - 1) // 2).astype('f4').reshape(shape); rule = 'the middle admitted word of every coordinate'
    else:
        need(isinstance(centre, dict) and set(centre) == {port}, 'Supply exactly the centre original tensor inlet')
        x = native_array(centre[port], shape); r = _rank(x).ravel(); need(np.all((r >= lo_r) & (r <= lo_r + width - 1)), 'The centre must be a box original'); rule = 'declared'
    by = {n['id']: n for n in graph['nodes']}; stem = [by[roles['affine']], by[roles['normalization']], by[roles['cut']]]
    need([n['inputs'][0] for n in stem] == [port, roles['affine'], roles['normalization']], 'The stem is affine, normalization, rectifier')
    Pv = _ideal_exact(graph, stem, port, _xint(lower), _xint(upper))
    Cv = _ideal_exact(graph, stem, port, _xint(x), _xint(x))
    return dict(box_record=box_record, lower=lower, upper=upper, centre=x, centre_rule=rule, stem=stem, P=Pv, C=Cv, cut=roles['cut'], port=port)


def box_ideal_enclosure(net, component, box, pair, *, centre=None, roster=None):
    """The IDEAL query over the continuum box: a sound enclosure of `score[a] - score[b]` (a owns the tie) for the exact-
arithmetic function the learned constants define, on every real point of B_real = prod [lower_i, upper_i].

THE IDEAL: every store exact, the normalization's divisor the exact sqrt(var + eps), the gain the exact sigmoid, the
rectifier the exact max(., 0). The stem (affine, normalization, rectifier) has an exact closed-form range per cut word
over B_real; P_ideal is their product, a superset of the realizable cut set, and every score reads the original only
through the cut, so an enclosure over P_ideal holds on B_real. The consumer over P_ideal is a first-order Taylor model at
c_b = the ideal cut at the centre (`_ideal_taylor`): frame constancy is DERIVED per rectifier element (its pre-activation's
range one-signed), the sigmoid's and the products' second-order sources are derived (the owned centered increment; the
product identity), every float64 operation carries its Higham envelope. No rounding of the source enters: this is a
theorem about the function, and says nothing about the binary32 realization (the fidelity annotation, `box_ideal_chart`).
`excluded` (in the ideal) when the query's upper end is negative and every other rival lies strictly below both pair
scores on all of P_ideal; the decision is then the pair comparison (`first_max_pair_iff`) on all of B_real."""
    from .source_carried_read import stamp
    graph = net.g; source = net.source
    a, b = pair; need(type(a) is int and type(b) is int and a < b, 'An ordered score pair (a < b, a owns the tie) is required')
    O = _ideal_box_objects(net, component, box, centre); cut = O['cut']
    cn = _consumer_nodes(graph); nodes = _query_chain(graph, component, cn); need(nodes[-1]['id'] == cn['scores'], 'The chain ends at the scores')
    nscores = int(np.prod(source.shape(cn['scores']))); need(0 <= a < b < nscores, 'The pair indexes the scores')
    roster = np.arange(nscores, dtype='f4') if roster is None else np.asarray(roster, 'f4')
    order = np.asarray(S.ordered(roster, nscores)); need(list(order) == sorted(order.tolist()), 'This read requires an ascending roster (first max = least index)')
    Pl, Ph = O['P'][cut]; Cl, Ch = O['C'][cut]; Pl, Ph, Cl, Ch = [z.reshape(-1) for z in (Pl, Ph, Cl, Ch)]
    need(all(Pl[i] <= Cl[i] and Ch[i] <= Ph[i] for i in range(Pl.size)), 'The ideal centre cut lies in P_ideal')
    beta = _ideal_exact(graph, nodes, cut, Cl.reshape(O['P'][cut][0].shape), Ch.reshape(O['P'][cut][0].shape))
    beta[cut] = (Cl, Ch)
    dlo = _xf(Pl - Ch, -1); dhi = _xf(Ph - Cl, 1)
    T = _ideal_taylor(graph, nodes, cut, beta, dlo, dhi, scores=cn['scores'], pair=(a, b))
    unit = 2.0 ** -20; bl, bh = beta[cn['scores']]; qa_l, qa_h = bl.reshape(-1)[a], bh.reshape(-1)[a]; qb_l, qb_h = bl.reshape(-1)[b], bh.reshape(-1)[b]
    Qb_lo = Fraction(qa_l - qb_h, 1 << _IDEAL_P); Qb_hi = Fraction(qa_h - qb_l, 1 << _IDEAL_P)
    q = T['query']; R = q['noise'] + q['envelope']
    Q_hi = float(np.nextafter(float(Qb_hi) + float(_up(q['up'] + R)), np.inf)); Q_lo = float(np.nextafter(float(Qb_lo) - float(_up(q['down'] + R)), -np.inf))
    need(Fraction(Q_hi) >= Qb_hi + Fraction(q['up']) + Fraction(R) and Fraction(Q_lo) <= Qb_lo - Fraction(q['down']) - Fraction(R), 'The query bound is outward')
    # the pair reduction: every other rival strictly below both pair scores on all of P_ideal
    sl, sh = beta[cn['scores']]; sl, sh = sl.reshape(-1), sh.reshape(-1); riv = T['rivals']['index']
    gap_a = [float(np.nextafter(float(_xf(np.asarray([sh[r] - sl[a]], object), 1)[0]) + T['rivals']['up_a'][k], np.inf)) for k, r in enumerate(riv)]
    gap_b = [float(np.nextafter(float(_xf(np.asarray([sh[r] - sl[b]], object), 1)[0]) + T['rivals']['up_b'][k], np.inf)) for k, r in enumerate(riv)]
    worst_a = max(gap_a); worst_b = max(gap_b); pair_reduced = worst_a < 0 and worst_b < 0
    frames = T['frames']; straddle = sum(f['straddle'] for f in frames.values())
    excluded = Q_hi < 0 and pair_reduced
    words = []
    for i in range(Pl.size):
        words.append(dict(cut_word=i, lo=float(_xf(np.asarray([Pl[i]], object), -1)[0]), hi=float(_xf(np.asarray([Ph[i]], object), 1)[0]),
                          centre=float(_xf(np.asarray([Cl[i]], object), -1)[0]), dQ_dc=T['query']['J'][i]))
    stem_pre = O['P'][O['stem'][1]['id']]; spl, sph = [z.reshape(-1) for z in stem_pre]
    stem_frame = dict(active=int(sum(1 for i in range(spl.size) if spl[i] > 0)), inactive=int(sum(1 for i in range(spl.size) if sph[i] <= 0)))
    stem_frame['straddle'] = int(spl.size) - stem_frame['active'] - stem_frame['inactive']
    exact_digest = digest([[str(z) for z in Pl.tolist()], [str(z) for z in Ph.tolist()], [str(z) for z in Cl.tolist()], [str(z) for z in Ch.tolist()]])
    result = dict(law=BOX_IDEAL_ENCLOSURE_LAW, source=source.identity, component=component['id'], box=O['box_record'], pair=[a, b],
        query=f'score[{a}] - score[{b}] >= 0, {a} owns the tie (the ideal scores)', roster=dict(size=int(roster.size), ascending=True),
        ideal=dict(domain='B_real: the continuum box prod [lower_i, upper_i] over every original coordinate, its endpoints the box\'s outer binary32 words read as reals',
                   stores='every store exact on the learned binary32 constants read as rationals; the normalization divisor sqrt(var + eps) exact '
                          '(enclosed at 2^-160); the gain the exact sigmoid 1/(1 + e^-x) (enclosed at 2^-160); the rectifier max(x, 0)',
                   fixed_point_bits=_IDEAL_P),
        centre=dict(rule=O['centre_rule'], original=stamp(O['centre'])),
        P_ideal=dict(words=words, exact_digest=exact_digest, stem_frame=stem_frame,
                     width=dict(max=float(max(w['hi'] - w['lo'] for w in words)), min=float(min(w['hi'] - w['lo'] for w in words)),
                                zero=int(sum(1 for w in words if w['hi'] == w['lo'] == 0.0)))),
        chain=[dict(node=n['id'], kind=n['kind'], inputs=n['inputs'], parameters=n['parameters']) for n in nodes],
        frames=frames, sigmoid=T['bands'], sources=T['sources'], nodes=T['nodes'], columns=T['width'],
        enclosure=dict(Q_centre=[str(Qb_lo), str(Qb_hi)], Q_centre_units=[float(Qb_lo / Fraction(unit)), float(Qb_hi / Fraction(unit))],
                       first_order_units=dict(up=q['up'] / unit, down=q['down'] / unit),
                       remainder_units=dict(second_order=q['noise'] / unit, envelope=q['envelope'] / unit, total=R / unit,
                                            by_source=q['noise_by_source']),
                       Q=[Q_lo, Q_hi], Q_units=[Q_lo / unit, Q_hi / unit],
                       form='Q(c) in Q(c_b) + J.(c - c_b) + [-R, R] on P_ideal; J the Taylor model\'s first-order row, R its derived second-order '
                            'sources plus its float64 envelope'),
        pair_reduction=dict(rivals=len(riv), worst_minus_a=worst_a, worst_minus_b=worst_b, reduced=bool(pair_reduced),
                            form='sup over P_ideal of score[r] - score[a] and of score[r] - score[b] for every other rival r, each by the same Taylor model'),
        verdict=dict(status='excluded_in_the_ideal' if excluded else ('frame_crossing' if straddle else 'unresolved_in_the_ideal'),
                     margin_units=-Q_hi / unit if excluded else None, choice=b if excluded else None, frames_met=1 if straddle == 0 else None,
                     straddling_elements=straddle),
        proof=_IDEAL_DECLARATIONS,
        grade='A uniform result about the exact-arithmetic function on the continuum box B_real: its query enclosure, its frames and its '
              'decision. It says nothing about the binary32 realization beyond the chart\'s fidelity annotation; a point of P_ideal is not a '
              'witness of anything realized; nothing about D, other boxes or contexts.',
        source_executions=0, original_model_queries=0)
    result['id'] = 'source-box-ideal-enclosure-' + digest(result)
    return result


def verify_box_ideal_enclosure(net, component, box, record):
    """Replay an ideal enclosure without any search: authenticate it, re-derive P_ideal, the base values, the Taylor model,
the frames, the pair reduction and the verdict, and compare (exact fields equal, float64 fields to 1e-9). A changed
source, box, pair, coefficient or bound is refused."""
    need(isinstance(record, dict) and record.get('law') == BOX_IDEAL_ENCLOSURE_LAW
         and record.get('id') == 'source-box-ideal-enclosure-' + digest({k: v for k, v in record.items() if k != 'id'}), 'An authenticated box ideal enclosure is required')
    need(record['source'] == net.source.identity and record['component'] == component['id'], 'The enclosure belongs to another source or cut')
    again = box_ideal_enclosure(net, component, box, (int(record['pair'][0]), int(record['pair'][1])))
    need(again['box']['id'] == record['box']['id'], 'The enclosure belongs to another box')
    need(again['P_ideal']['exact_digest'] == record['P_ideal']['exact_digest'], 'The replay differs: P_ideal')
    for key in ('pair', 'query', 'chain', 'centre', 'verdict', 'frames'):
        need(_close(again[key], record[key]) if key in ('verdict', 'frames') else again[key] == record[key], 'The replay differs: ' + key)
    for key in ('enclosure', 'pair_reduction', 'sigmoid', 'sources', 'P_ideal'):
        need(_close(again[key], record[key]), 'The replay differs: ' + key)
    return dict(verified=True, id=record['id'], verdict=record['verdict']['status'], Q_units=record['enclosure']['Q_units'],
                margin_units=record['verdict']['margin_units'])


def _ideal_reads(graph, stem, nodes, port, cut, scores, pair, xs):
    """The IDEAL at each original, exact (integers at scale 2^-P, outward at the irrational stores): the cut, the query
interval and the ideal first-max choice (decided when the pair's intervals and every rival's are separated)."""
    a, b = pair; out = []
    for x in xs:
        iv = _ideal_exact(graph, stem + nodes, port, _xint(x), _xint(x)); sl, sh = [z.reshape(-1) for z in iv[scores]]
        cl, ch = [z.reshape(-1) for z in iv[cut]]
        q = (Fraction(sl[a] - sh[b], 1 << _IDEAL_P), Fraction(sh[a] - sl[b], 1 << _IDEAL_P))
        oth = max(sh[i] for i in range(sh.size) if i not in (a, b))
        choice = b if (sh[a] < sl[b] and oth < sl[b]) else (a if (sl[a] >= sh[b] and oth < sl[a]) else None)
        out.append(dict(Q=q, choice=choice, cut=(cl, ch), width=Fraction(max(sh[i] - sl[i] for i in range(sh.size)), 1 << _IDEAL_P)))
    return out


def box_ideal_chart(net, component, box, record, originals, *, images=None, band=None):
    """The box's chart in the two-layer form. GUARD: membership in B (every coordinate inside its box words; with the
realized images, `admit_box_cut` locates the realized cut). PROGRAM: the IDEAL decision with its margin and its frame
(an authenticated `box_ideal_enclosure`). ANNOTATION: the fidelity record at the supplied read originals -- the realized
query (the source's binary32 stem and consumer) against the IDEAL query at the same original, evaluated exactly
(`_ideal_reads`: 2^-160 outward), the realized decision against the ideal decision, the realized cut against the ideal
cut in units of the realized word's spacing, the realized images' hulls against P_ideal, and the supplied band (a
measured worst-case rounding term, cited, never derived here). Faithful at the read points where the realized decision
equals the ideal one; the chart is certified faithful on all of B only if the band is below the ideal margin."""
    from .original_field_box import _source_cut, admit_box_cut
    from .shared_offset_field import native_array
    from .native_preimages import rank as _rank
    need(isinstance(record, dict) and record.get('law') == BOX_IDEAL_ENCLOSURE_LAW
         and record.get('id') == 'source-box-ideal-enclosure-' + digest({k: v for k, v in record.items() if k != 'id'}), 'An authenticated box ideal enclosure is required')
    graph = net.g; source = net.source; need(record['source'] == source.identity and record['component'] == component['id'], 'The enclosure belongs to another source or cut')
    O = _ideal_box_objects(net, component, box); need(O['box_record']['id'] == record['box']['id'], 'The enclosure belongs to another box')
    a, b = record['pair']; cn = _consumer_nodes(graph); nodes = _query_chain(graph, component, cn); port = O['port']; shape = tuple(source.shape(port))
    lo_r, hi_r = _rank(O['lower']).ravel(), _rank(O['upper']).ravel(); xs = []
    for x in originals:
        need(isinstance(x, dict) and set(x) == {port}, 'Supply exactly the original tensor inlet'); v = native_array(x[port], shape); r = _rank(v).ravel()
        need(np.all((r >= lo_r) & (r <= hi_r)), 'A read original lies outside the box: the guard refuses it'); xs.append(v)
    cuts = np.stack([np.asarray(_source_cut(net, component, v), 'f4').reshape(-1) for v in xs])
    reads, _ = _cut_reads(graph, component, cn, cuts, (a, b), np.arange(int(np.prod(source.shape(cn['scores']))), dtype='f4'), tuple(source.shape(O['cut'])))
    ideal = _ideal_reads(graph, O['stem'], nodes, port, O['cut'], cn['scores'], (a, b), xs)
    unit = Fraction(1, 1 << 20); e_lo, e_hi = [Fraction(z) for z in record['enclosure']['Q']]; dev = []; faithful = 0; cut_ulps = 0.0
    for i, (rd, idl) in enumerate(zip(reads, ideal)):
        need(idl['Q'][1] >= e_lo and idl['Q'][0] <= e_hi, 'A read original\'s ideal query lies outside the ideal enclosure: the enclosure is refuted')
        need(e_lo <= idl['Q'][0] and idl['Q'][1] <= e_hi, 'A read original\'s ideal query is not inside the ideal enclosure')
        faithful += int(idl['choice'] is not None and rd['choice'] == idl['choice'])
        cl, ch = idl['cut']; cf = cuts[i].astype('f8'); sp = np.spacing(np.abs(cuts[i])).astype('f8')
        lo_f, hi_f = _xf(cl, -1), _xf(ch, 1); cut_ulps = max(cut_ulps, float(np.max(np.maximum(cf - lo_f, hi_f - cf) / sp)))
        dev.append(dict(Q_realized=str(rd['Q']), Q_ideal=[str(idl['Q'][0]), str(idl['Q'][1])], Q_realized_units=float(rd['Q'] / unit),
                        Q_ideal_units=float(idl['Q'][0] / unit), deviation_units=[float((rd['Q'] - idl['Q'][1]) / unit), float((rd['Q'] - idl['Q'][0]) / unit)],
                        realized_choice=rd['choice'], ideal_choice=idl['choice']))
    cut_rows = None
    if images is not None:
        PB = _box_cut_images(net, component, box, images); words = record['P_ideal']['words']; exc = []
        for w in range(len(words)):
            lo_w, hi_w = float(PB['lo'][w]), float(PB['hi'][w]); spw = float(np.spacing(np.float32(max(abs(lo_w), abs(hi_w)))))
            e = max(0.0, words[w]['lo'] - lo_w, hi_w - words[w]['hi'])
            if e > 0:
                exc.append(dict(cut_word=w, realized=[lo_w, hi_w], ideal=[words[w]['lo'], words[w]['hi']], excursion=e, excursion_spacings=e / spw))
        cut_rows = dict(words=len(words), realized_hull_inside_ideal=len(words) - len(exc), outside_count=len(exc),
                        excursion_spacings_max=max([z['excursion_spacings'] for z in exc], default=0.0), outside=sorted(exc, key=lambda z: -z['excursion_spacings'])[:32],
                        pointwise_cut_deviation_spacings_max=cut_ulps,
                        form='a realized hull word is the least or greatest RN-realized word over the box originals; the ideal interval is the real stem\'s exact range '
                             'over B_real; the realized extremes sit outside it by the stem\'s rounding at the extremes, never beyond the pointwise deviation')
        for x in xs[:4]:
            adm = admit_box_cut(net, component, box, {port: x}, images=images); need(adm.get('status') == 'admitted box original', 'The realized cut is admitted')
    margin = record['verdict']['margin_units']; band_units = None if band is None else float(band['units'])
    abs_dev = max(max(abs(d['deviation_units'][0]), abs(d['deviation_units'][1])) for d in dev)
    certified = margin is not None and band_units is not None and band_units < margin
    status = 'certified faithful' if certified else ('band' if band_units is not None and margin is not None else 'unannotated')
    reading = ('the realized decision equals the ideal one on all of B (the ideal margin exceeds the band W)' if certified else
               f'faithful at {faithful} of {len(dev)} read points; not certified faithful on all of B' + (' (the band W exceeds the ideal margin)' if status == 'band' else ''))
    chart = dict(law=BOX_IDEAL_CHART_LAW, enclosure=record['id'], source=source.identity, component=component['id'], box=record['box']['id'], pair=record['pair'],
                 guard=dict(rule='every original coordinate inside its box words (the box carrier); the realized cut located by admit_box_cut in the realized images',
                            box=record['box']['id']),
                 program=dict(layer='ideal', cell='one ideal cell' if record['verdict']['status'] == 'excluded_in_the_ideal' else None,
                              decision=record['verdict']['choice'], status=record['verdict']['status'], margin_units=margin,
                              Q_units=record['enclosure']['Q_units'], frames={k: f['pattern'] for k, f in record['frames'].items()},
                              frames_digest=digest({k: f['pattern'] for k, f in record['frames'].items()})),
                 annotation=dict(layer='realization', fidelity_status=status, reading=reading, read_points=len(dev), faithful=faithful, max_abs_deviation_units=abs_dev,
                                 deviation_units=[min(d['deviation_units'][0] for d in dev), max(d['deviation_units'][1] for d in dev)],
                                 realized_choices=sorted({d['realized_choice'] for d in dev}), ideal_choices=sorted({str(d['ideal_choice']) for d in dev}),
                                 band=band, cut=cut_rows, points=dev),
                 grade='The program is the ideal decision on all of B_real (a theorem about the function). The annotation is point facts at the '
                       'read originals plus a cited band; it certifies the realization nowhere else.')
    chart['id'] = 'source-box-ideal-chart-' + digest(chart)
    return chart


# ------------------------------------------------------------------------------------------------------------------
# The sound band (A4 lane BAND, 2026-11-09): the fidelity law's `defect` and `sens` fields discharged for the binary32
# realization of the difficult box's consumer chain. The ideal is IDEAL's (above); the realization is the source's own
# stores in the source's order. A store's defect is bounded per binary32 operation by half a spacing at the largest
# magnitude its result attains over Dom (round to nearest even), the sigmoid's by exhaustive enumeration; the
# sensitivities are rows of the centre Jacobian (cancellation kept) plus the variation over Dom taken with ONE absolute
# value at each varying factor; the deviation at a node is the same law with the node as the observation.
# New entry points only; every function above is unchanged.
BOX_SOUND_BAND_LAW = 'source-box-sound-band/v1'
_BAND_DECLARATIONS = ['AtlasMechanics.Recovered.SoundBand.rounded_sum_defect',
                      'AtlasMechanics.Recovered.SoundBand.stored_sum_defect',
                      'AtlasMechanics.Recovered.SoundBand.weighted_store_defect',
                      'AtlasMechanics.Recovered.SoundBand.WeightedChain.band_eq_sum',
                      'AtlasMechanics.Recovered.SoundBand.WeightedChain.chain_accumulation',
                      'AtlasMechanics.Recovered.SoundBand.WeightedChain.chain_decision_of_gaps',
                      'AtlasMechanics.Recovered.SoundBand.realized_pair_reduction',
                      'AtlasMechanics.Recovered.DefectSimulation.accumulation',
                      'AtlasMechanics.Recovered.DefectSimulation.decision_agreement_of_gaps',
                      'AtlasMechanics.Recovered.OrderedRoundingImage.ordered_contact_identity',
                      'AtlasMechanics.Recovered.OrderedRoundingImage.stored_products_identity',
                      'AtlasMechanics.Recovered.NormalizedSetDecision.first_max_pair_iff']
_BAND_SIG2 = 0.0963                  # sup |sigma''| = 1/(6 sqrt 3) = 0.096225..., rounded up
_BAND_SLACK = 2.0 ** -12             # a priori deviation slack for magnitudes (checked against the derived deviation)


def _hu(m):
    """Half the binary32 spacing at every magnitude up to m, outward: m rounded UP to binary32 first, the spacing taken
there (monotone in the magnitude); 2^-150 in the subnormal range. For round-to-nearest-even |RN(a) - a| <= _hu(|a|)."""
    m = np.asarray(m, 'f8'); need(np.all(np.isfinite(m)) and np.all(m >= 0) and np.all(m < 3.0e38), 'A finite magnitude below binary32 overflow')
    f = m.astype('f4'); f = np.where(f.astype('f8') < m, np.nextafter(f, np.float32(np.inf)), f)
    return np.spacing(f).astype('f8') / 2


def _dn(x):
    return np.nextafter(np.asarray(x, 'f8'), -np.inf) - _IDEAL_TINY


def _upx(x):
    return np.nextafter(np.asarray(x, 'f8'), np.inf) + _IDEAL_TINY


def _iv_affine(A, lo, hi, b=None):
    """[lo, hi] through the exact matrix A (float64 entries exact) plus b, outward: the sign-selected sums with their
float64 summation envelope."""
    Ap, Am = np.maximum(A, 0), np.maximum(-A, 0); env = _gam(A.shape[1] + 2) * (np.abs(A) @ np.maximum(np.abs(lo), np.abs(hi)))
    l = Ap @ lo - Am @ hi; h = Ap @ hi - Am @ lo
    if b is not None:
        l = l + b; h = h + b; env = env + _IDEAL_U * np.abs(b)
    return _dn(l - _up(env)), _upx(h + _up(env))


def _band_scale(n, prm):
    """The ideal normalization scale gamma/sqrt(var+eps) per channel: float64 midpoint and an outward radius."""
    kl, kh = _ideal_bn_scale(_ideal_params(None, n, prm))
    lo, hi = _xf(kl, -1), _xf(kh, 1); mid = 0.5 * (lo + hi)
    return mid, _up(np.maximum(hi - mid, mid - lo) + _IDEAL_U * np.abs(mid))


def _band_sig_slope(u):
    """sigma'(u) = s(1 - s) at binary32 words u, from the exact sigmoid enclosure: float64 midpoint and outward radius."""
    mid = np.empty(u.size); rad = np.empty(u.size)
    for i, v in enumerate(np.asarray(u, 'f8').tolist()):
        X = _xint(np.asarray([v]))[0]; sl, sh = _isig(X, X); a, b = Fraction(sl, 1 << _IDEAL_P), Fraction(sh, 1 << _IDEAL_P)
        cands = [a * (1 - a), b * (1 - b)] + ([Fraction(1, 4)] if a <= Fraction(1, 2) <= b else [])
        lo, hi = min(cands), max(cands); m = float((lo + hi) / 2)
        mid[i] = m; rad[i] = float(max(hi - Fraction(m), Fraction(m) - lo)) * (1 + 2 * _IDEAL_U) + _IDEAL_U * abs(m) + _IDEAL_TINY
    return mid, rad


def _band_ranges(graph, nodes, cut, beta, dlo, dhi, ext, T):
    """The IDEAL's per-element range of every chain node over the cut box P_ext (outward float64): the cut box itself; the
Taylor model's own per-element enclosure at every convolution and every rectifier's residual pre-activation (read through
a sigmoid probe appended after the node: the one branch of `_ideal_taylor` that records per-element input ranges); the
sigmoid's bands; one exact affine or interval step elsewhere (normalization, mean, linear, slices, products, adds)."""
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}; ids = [n['id'] for n in nodes]
    readers = {}
    for n in nodes:
        for i in n['inputs']:
            readers.setdefault(i, []).append(n)
    probes = [n['id'] for n in nodes if n['kind'] == 'conv2d' and n['id'] != nodes[-2]['id']]
    probes += [n['id'] for n in nodes if n['kind'] == 'add' and any(r['kind'] == 'relu' for r in readers.get(n['id'], []))]
    rg = {cut: (_dn(_xf(ext[0], -1)), _upx(_xf(ext[1], 1)))}; probe_rows = {}
    for pid in probes:
        k = ids.index(pid); size = int(np.prod(nodes[k]['shape']))
        pn = dict(id=pid + ':band-probe', kind='sigmoid', inputs=[pid], parameters=[], attrs={}, shape=[size])
        TP = _ideal_taylor(graph, nodes[:k + 1] + [pn], cut, beta, dlo, dhi)
        b = TP['bands'][pn['id']]; rg[pid] = (np.asarray(b['input_lo'], 'f8'), np.asarray(b['input_hi'], 'f8'))
        probe_rows[pid] = dict(columns=TP['width'], half_width_max=float(((rg[pid][1] - rg[pid][0]) / 2).max()))
    for n in nodes:
        nid = n['id']; k_ = n['kind']; s = n['attrs']; ins = n['inputs']
        if nid in rg:
            continue
        if k_ == 'eval_batch_norm':
            lo, hi = rg[ins[0]]; c = s['channels']; m = lo.size // c; mu, vr, ga, be = [np.asarray(prm[q], 'f8').reshape(-1) for q in n['parameters']]
            kl, kh = _ideal_bn_scale([prm[q] for q in n['parameters']] + [np.float32(s['epsilon'])]); kl, kh = np.repeat(_xf(kl, -1), m), np.repeat(_xf(kh, 1), m)
            tl, th = _dn(lo - np.repeat(mu, m)), _upx(hi - np.repeat(mu, m)); cs = [tl * kl, tl * kh, th * kl, th * kh]
            rg[nid] = (_dn(_dn(np.minimum.reduce(cs)) + np.repeat(be, m)), _upx(_upx(np.maximum.reduce(cs)) + np.repeat(be, m)))
        elif k_ == 'relu':
            lo, hi = rg[ins[0]]; rg[nid] = (np.maximum(lo, 0.0), np.maximum(hi, 0.0))
        elif k_ == 'spatial_mean':
            lo, hi = rg[ins[0]]; c = s['channels']; rg[nid] = _iv_affine(_ideal_matrix(n, [prm[q] for q in n['parameters']]), lo, hi)
        elif k_ == 'linear':
            lo, hi = rg[ins[0]]; p = [prm[q] for q in n['parameters']]
            rg[nid] = _iv_affine(np.asarray(p[0], 'f8').reshape(s['out'], s['cols']), lo, hi, np.asarray(p[1], 'f8').reshape(-1))
        elif k_ == 'slice':
            lo, hi = rg[ins[0]]; a0, ln = s['start'], s['length']; lo, hi = lo[a0:a0 + ln].copy(), hi[a0:a0 + ln].copy()
            for r_ in readers.get(nid, []):
                if r_['kind'] == 'sigmoid':          # two sound enclosures of the sigmoid input: their intersection
                    tb = T['bands'][r_['id']]; lo, hi = np.maximum(lo, np.asarray(tb['input_lo'], 'f8')), np.minimum(hi, np.asarray(tb['input_hi'], 'f8'))
            rg[nid] = (lo, hi)
        elif k_ == 'sigmoid':
            b = T['bands'][nid]; rg[nid] = (np.asarray(b['lower'], 'f8'), np.asarray(b['upper'], 'f8'))
        elif k_ == 'broadcast_multiply':
            (xl, xh), (gl, gh) = rg[ins[0]], rg[ins[1]]; c = s['channels']; m = xl.size // c; gl, gh = np.repeat(gl, m), np.repeat(gh, m)
            cs = [xl * gl, xl * gh, xh * gl, xh * gh]; rg[nid] = (_dn(np.minimum.reduce(cs)), _upx(np.maximum.reduce(cs)))
        elif k_ == 'broadcast_add':
            (xl, xh), (ol, oh) = rg[ins[0]], rg[ins[1]]; m = xl.size // s['channels']; rg[nid] = (_dn(xl + np.repeat(ol, m)), _upx(xh + np.repeat(oh, m)))
        elif k_ == 'add':
            (al, ah), (bl, bh) = rg[ins[0]], rg[ins[1]]; rg[nid] = (_dn(al + bl), _upx(ah + bh))
        elif k_ == 'conv2d':
            lo, hi = rg[ins[0]]; p = [prm[q] for q in n['parameters']]
            rg[nid] = _iv_affine(_ideal_matrix(n, p), lo, hi, np.repeat(np.asarray(p[1], 'f8').reshape(-1), s['rows'] * s['cols']) if len(p) > 1 else None)
        elif k_ == 'reshape':
            rg[nid] = (rg[ins[0]][0].copy(), rg[ins[0]][1].copy())
        elif k_ == 'gather':
            ix = np.asarray(s['indices']); rg[nid] = (rg[ins[0]][0][ix], rg[ins[0]][1][ix])
        else:
            raise ValueError(k_)
        need(np.all(rg[nid][0] <= rg[nid][1]) and np.isfinite(rg[nid][0]).all() and np.isfinite(rg[nid][1]).all(), 'A disordered ideal range at ' + nid)
    return rg, probe_rows


def _band_defect(n, xs, dom, prm, out_mag=None):
    """One store's defect per element over Dom: |realized(inputs) - ideal(inputs)| for every realized input state in Dom,
the realized store being the source's binary32 RN operations in the source's order on the read-back inputs. `xs` are the
centre's realized inputs (binary32), `dom` their Dom ranges [L, U] (float64, per element). Returns (y, delta, operands): y the
replayed centre store (checked by the caller bit for bit against the source), delta >= the defect per element."""
    F = np.float32; k = n['kind']; s = n['attrs']; p = [prm[q] for q in n['parameters']]; ops = dict(kind=k)
    if k in ('relu', 'slice', 'reshape', 'gather'):
        x = xs[0]
        if k == 'relu':
            y = np.maximum(x, F(0))
        elif k == 'slice':
            y = x[s['start']:s['start'] + s['length']].copy()
        elif k == 'gather':
            y = x[np.asarray(s['indices'])]
        else:
            y = x.copy()
        return y, np.zeros(y.size), dict(ops, rule='exact: no rounding')
    rho = [_up(np.maximum(d[1] - x.astype('f8'), x.astype('f8') - d[0])) for x, d in zip(xs, dom)]
    mag = [np.maximum(np.abs(d[0]), np.abs(d[1])) for d in dom]; zero = [(d[0] == 0) & (d[1] == 0) for d in dom]
    if k in ('conv2d', 'linear'):
        if k == 'conv2d':
            ci, co, h, w, ker = [s[z] for z in ('in_channels', 'out_channels', 'rows', 'cols', 'kernel')]; r = ker // 2
            P = lambda a, v: np.pad(a.reshape(ci, h, w), ((0, 0), (r, r), (r, r)), constant_values=v)
            xp, rp, mp, zp = P(xs[0], 0), P(rho[0], 0.0), P(mag[0], 0.0), P(zero[0], True)
            W = p[0].reshape(co, ci, ker, ker); terms = [(c, rr, cc) for c in range(ci) for rr in range(ker) for cc in range(ker)]
            shape = (co, h, w)
            get = lambda t: (W[:, t[0], t[1], t[2]][:, None, None], xp[None, t[0], t[1]:t[1] + h, t[2]:t[2] + w], rp[None, t[0], t[1]:t[1] + h, t[2]:t[2] + w],
                             mp[None, t[0], t[1]:t[1] + h, t[2]:t[2] + w], zp[None, t[0], t[1]:t[1] + h, t[2]:t[2] + w])
        else:
            need(s['rows'] == 1, 'One-row linear stores only'); W = p[0].reshape(s['out'], s['cols']); terms = list(range(s['cols'])); shape = (s['out'],)
            get = lambda t: (W[:, t], xs[0][t], rho[0][t], mag[0][t], zero[0][t])
        y = np.zeros(shape, F); E = np.zeros(shape); rad = np.zeros(shape); started = np.zeros(shape, bool); d = np.zeros(shape)
        nprod = nadd = 0
        for t in terms:
            wv, xv, rv, mv, zv = get(t); zv = np.broadcast_to(zv, shape)
            pc = np.multiply(wv, xv, dtype=F); hp = np.where(zv, 0.0, _hu(_up(np.abs(wv.astype('f8')) * mv)))
            rad = rad + np.abs(wv.astype('f8')) * rv
            Sc = y.astype('f8') + pc.astype('f8'); ha = _hu(_up(np.abs(Sc) + _up(rad) + 2 * (E + hp)))
            ha = np.where(zv | ~started, 0.0, ha); started = started | ~zv
            y = np.add(y, pc, dtype=F); d = d + hp + ha; E = E + hp + ha; nprod += int((~zv).sum()); nadd += int((ha > 0).sum())
        if len(p) > 1:
            b = (p[1].reshape(-1, 1, 1) if k == 'conv2d' else p[1].reshape(-1))
            Sc = y.astype('f8') + np.broadcast_to(b, shape).astype('f8'); hb = _hu(_up(np.abs(Sc) + _up(rad) + 2 * E))
            y = np.add(y, b, dtype=F); d = d + hb; nadd += int(hb.size)
        return y.reshape(-1), _up(d).reshape(-1), dict(ops, products_charged=nprod, additions_charged=nadd,
                                                       rule='per product and per ordered addition half a spacing at the largest |result| over Dom; '
                                                            'exact where an operand is identically zero on Dom (padding, inactive rectifier) and at the first addition from +0')
    if k == 'eval_batch_norm':
        c = s['channels']; m = xs[0].size // c; mu, vr, ga, be = [z.reshape(-1) for z in p]; den = np.sqrt(np.add(vr, F(s['epsilon']), dtype=F))
        x = xs[0].reshape(c, m); t1 = np.subtract(x, mu[:, None], dtype=F); t2 = np.divide(t1, den[:, None], dtype=F); t3 = np.multiply(t2, ga[:, None], dtype=F)
        y = np.add(t3, be[:, None], dtype=F)
        kl, kh = _ideal_bn_scale([prm[q] for q in n['parameters']] + [np.float32(s['epsilon'])]); gap = np.empty(c)
        for i in range(c):
            r_ = Fraction(float(ga[i])) / Fraction(float(den[i])); gap[i] = float(max(abs(r_ - Fraction(kl[i], 1 << _IDEAL_P)), abs(r_ - Fraction(kh[i], 1 << _IDEAL_P)))) * (1 + 2 * _IDEAL_U)
        L, U = dom[0][0].reshape(c, m), dom[0][1].reshape(c, m); a1 = _up(np.maximum(np.abs(L - mu[:, None]), np.abs(U - mu[:, None])))
        g = np.abs(ga.astype('f8'))[:, None]; dd = den.astype('f8')[:, None]
        h1 = _hu(a1); a2 = _up((a1 + h1) / dd); h2 = _hu(a2); a3 = _up((a2 + h2) * g); h3 = _hu(a3)
        a4 = _up(a3 + h3 + np.abs(be.astype('f8'))[:, None]) if out_mag is None else _up(out_mag.reshape(c, m) * (1 + 2.0 ** -20) + h3)
        h4 = _hu(a4); div = _up(a1 * gap[:, None])
        d = _up(h4 + h3 + g * h2 + (g / dd) * h1 + div)
        return y.reshape(-1), d.reshape(-1), dict(ops, divisor_gap_max=float(gap.max()), divisor_term_max=float(div.max()),
                                                  rule='four RN operations (subtract, divide, multiply, add) at half a spacing each, carried by their exact local factors; '
                                                       'plus |x - mu| |gamma/RN(sqrt(RN(var+eps))) - gamma/sqrt(var+eps)| for the realized divisor')
    if k == 'spatial_mean':
        c = s['channels']; x = xs[0].reshape(c, -1); m = x.shape[1]; L, U = dom[0][0].reshape(c, m), dom[0][1].reshape(c, m); zv = zero[0].reshape(c, m)
        acc = np.zeros(c, F); E = np.zeros(c); sl = np.zeros(c); sh = np.zeros(c); started = np.zeros(c, bool)
        for i in range(m):
            sl = sl + L[:, i]; sh = sh + U[:, i]; hm = _hu(_up(np.maximum(np.abs(sl), np.abs(sh)) * (1 + _gam(m)) + 2 * E))
            hm = np.where(zv[:, i] | ~started, 0.0, hm); started = started | ~zv[:, i]; acc = np.add(acc, x[:, i], dtype=F); E = E + hm
        y = np.divide(acc, F(m), dtype=F); d = _up(E / m + np.where(started, 2.0 ** -150, 0.0))
        return y, d, dict(ops, rule='ordered additions at half a spacing over the partial sums\' Dom ranges, divided by the exact power of two; 2^-150 for the division (subnormal)')
    if k == 'sigmoid':
        from .native_preimages import rank as _rank, word as _word
        x = xs[0]; L, U = dom[0]; d = np.empty(x.size); words = 0
        with np.errstate(over='ignore'):
            y = np.divide(F(1), np.add(F(1), np.exp(-x), dtype=F), dtype=F)
        l32 = L.astype('f4'); l32 = np.where(l32.astype('f8') > L, np.nextafter(l32, np.float32(-np.inf)), l32)
        h32 = U.astype('f4'); h32 = np.where(h32.astype('f8') < U, np.nextafter(h32, np.float32(np.inf)), h32)
        r0, r1 = _rank(l32), _rank(h32)
        for i in range(x.size):
            ws = _word(np.arange(int(r0[i]), int(r1[i]) + 1, dtype='int64')).astype(F)
            need(np.any(ws == x[i]), 'The centre word lies in its Dom range')
            with np.errstate(over='ignore'):
                yy = np.divide(F(1), np.add(F(1), np.exp(-ws), dtype=F), dtype=F)
            best = 0
            for X, Y in zip(_xint(ws.astype('f8')).tolist(), _xint(yy.astype('f8')).tolist()):
                sl, sh = _isig(X, X); e = max(Y - sl, sh - Y)
                if e > best:
                    best = e
            d[i] = float(Fraction(best, 1 << _IDEAL_P)) * (1 + 2 * _IDEAL_U) + _IDEAL_TINY; words += ws.size
        return y, d, dict(ops, words=int(words), rule="every binary32 input word in the element's Dom range enumerated: the source's realized RN(1/RN(1+exp32(-u))) "
                                                      'against the exact sigmoid enclosed at 2^-160; the maximum is the defect (a finite enumeration over a declared range)')
    if k == 'broadcast_multiply':
        c = s['channels']; x = xs[0].reshape(c, -1); m = x.shape[1]; g = xs[1].reshape(c)
        y = np.multiply(x, g[:, None], dtype=F); mg = np.repeat(mag[1], m).reshape(c, m); zg = np.repeat(zero[1], m).reshape(c, m)
        d = np.where(zero[0].reshape(c, m) | zg, 0.0, _hu(_up(mag[0].reshape(c, m) * mg)))
        return y.reshape(-1), d.reshape(-1), dict(ops, rule='one RN product: half a spacing at max|x| max|g| over Dom')
    if k in ('broadcast_add', 'add'):
        if k == 'broadcast_add':
            c = s['channels']; m = xs[0].size // c; b = np.repeat(xs[1], m); bl, bh = np.repeat(dom[1][0], m), np.repeat(dom[1][1], m); bz = np.repeat(zero[1], m)
        else:
            b = xs[1]; bl, bh = dom[1]; bz = zero[1]
        y = np.add(xs[0], b, dtype=F); M = np.maximum(np.abs(dom[0][0] + bl), np.abs(dom[0][1] + bh)) * (1 + 2 * _IDEAL_U)
        d = np.where(zero[0] | bz, 0.0, _hu(_up(M)))
        return y, d, dict(ops, rule='one RN addition: half a spacing at the largest |a + b| over Dom')
    raise ValueError(k)


def _band_back(graph, nodes, obs, rows, vc, jac, delta, src, *, keep=False, alpha=None):
    """Batched rows of the centre Jacobian from the observation `obs` back to the cut, float64 with an outward envelope
E (|exact - computed| per entry). Returns per row: `centre` = sum over stores of (|R| + E) . delta, `variation` = sum over
the varying factors s of (|R_s| + E_s + V_s) . v_s (the telescoping bound with one absolute value at the factor), and on
request the per-element weights (|R| + E) at every store (`keep`) and the row-abs sums at every varying factor (`alpha`)."""
    prm = {k: S.array(p).reshape(p['shape']).astype('f8') for k, p in graph['parameters'].items()}; u = _IDEAL_U
    k0 = [n['id'] for n in nodes].index(obs); B = rows.shape[0]
    R = {obs: rows.astype('f8')}; Ee = {obs: np.zeros(rows.shape)}; Ab = {}; ncons = {}
    centre = np.zeros(B); variation = np.zeros(B); weights = {}; alph = {}; Vs = {}; Pd = {}; by_src = {}
    for n in reversed(nodes[:k0 + 1]):
        nid = n['id']
        if nid not in R:
            continue
        r = R.pop(nid); e = Ee.pop(nid)
        if nid in Ab:
            e = _up(e + _gam(ncons[nid]) * Ab.pop(nid))
        re = _up(np.abs(r) + e)
        if nid in delta:
            centre = centre + _up(re @ delta[nid])
            if keep:
                weights[nid] = re.copy()
        if nid in src['v']:
            if alpha is not None:
                alph[nid] = _up(re.sum(1))
            V = np.zeros(B)
            for s2 in Pd:
                if nid in src['w'].get(s2, {}):
                    V = V + Pd[s2][nid] + Vs[s2] * src['wn'][s2][nid]
            Vs[nid] = _up(V); vt = _up(re @ src['v'][nid] + Vs[nid] * src['vn'][nid]); variation = variation + vt; by_src[nid] = float(vt.max())
            Pd[nid] = {s1: _up(re @ w1) for s1, w1 in src['w'].get(nid, {}).items()}
        k = n['kind']; s = n['attrs']; ins = n['inputs']; p = [prm[q] for q in n['parameters']]; outs = []
        if k == 'conv2d':
            ci, co, h, w, ker = [s[z] for z in ('in_channels', 'out_channels', 'rows', 'cols', 'kernel')]; rr = ker // 2; W = p[0].reshape(co, ci, ker, ker)
            def ct(M, WW):
                pad = np.zeros((B, ci, h + 2 * rr, w + 2 * rr)); M3 = M.reshape(B, co, h, w)
                for a in range(ker):
                    for b_ in range(ker):
                        pad[:, :, a:a + h, b_:b_ + w] += np.tensordot(M3, WW[:, :, a, b_], axes=([1], [0])).transpose(0, 3, 1, 2)
                return pad[:, :, rr:rr + h, rr:rr + w].reshape(B, -1)
            outs.append((ins[0], ct(r, W), _up(ct(e + _gam(co * ker * ker + ker * ker) * np.abs(r), np.abs(W)))))
        elif k == 'eval_batch_norm':
            km, kr = jac[nid]; c = s['channels']; m = r.shape[1] // c; K = np.repeat(km, m); KR = np.repeat(kr, m)
            outs.append((ins[0], r * K, _up((np.abs(K) + KR) * e + (KR + u * np.abs(K)) * np.abs(r))))
        elif k == 'relu':
            mk = jac[nid]; outs.append((ins[0], r * mk, e * mk))
        elif k == 'add':
            outs += [(ins[0], r, e), (ins[1], r, e)]
        elif k == 'spatial_mean':
            c = s['channels']; m = int(np.prod(_band_shape(nodes, ins[0]))) // c
            outs.append((ins[0], np.repeat(r.reshape(B, c, 1) / m, m, 2).reshape(B, -1), np.repeat(e.reshape(B, c, 1) / m, m, 2).reshape(B, -1)))
        elif k == 'linear':
            W = p[0].reshape(s['out'], s['cols']); outs.append((ins[0], r @ W, _up(e @ np.abs(W) + _gam(s['out']) * (np.abs(r) @ np.abs(W)))))
        elif k == 'slice':
            size = int(np.prod(_band_shape(nodes, ins[0]))); a0 = s['start']; z1 = np.zeros((B, size)); z2 = np.zeros((B, size))
            z1[:, a0:a0 + s['length']] = r; z2[:, a0:a0 + s['length']] = e; outs.append((ins[0], z1, z2))
        elif k == 'sigmoid':
            sm, sr = jac[nid]; outs.append((ins[0], r * sm, _up((np.abs(sm) + sr) * e + (sr + u * np.abs(sm)) * np.abs(r))))
        elif k == 'broadcast_multiply':
            c = s['channels']; x = vc[ins[0]].astype('f8').reshape(c, -1); g = vc[ins[1]].astype('f8').reshape(c); m = x.shape[1]
            r3 = r.reshape(B, c, m); e3 = e.reshape(B, c, m)
            outs.append((ins[0], (r3 * g[None, :, None]).reshape(B, -1), _up((e3 * np.abs(g)[None, :, None] + u * np.abs(r3 * g[None, :, None]))).reshape(B, -1)))
            outs.append((ins[1], (r3 * x[None]).sum(2), _up((e3 * np.abs(x)[None]).sum(2) + _gam(m + 1) * (np.abs(r3) * np.abs(x)[None]).sum(2))))
        elif k == 'broadcast_add':
            c = s['channels']; m = r.shape[1] // c
            outs += [(ins[0], r, e), (ins[1], r.reshape(B, c, m).sum(2), _up(e.reshape(B, c, m).sum(2) + _gam(m) * np.abs(r).reshape(B, c, m).sum(2)))]
        elif k == 'reshape':
            outs.append((ins[0], r, e))
        elif k == 'gather':
            size = int(np.prod(_band_shape(nodes, ins[0]))); ix = np.asarray(s['indices']); need(np.unique(ix).size == ix.size, 'Distinct gather indices')
            z1 = np.zeros((B, size)); z2 = np.zeros((B, size)); z1[:, ix] = r; z2[:, ix] = e; outs.append((ins[0], z1, z2))
        else:
            raise ValueError(k)
        for (i, a, b_) in outs:
            if i == src['cut']:
                continue
            if i in R:
                Ab[i] = Ab.get(i, np.abs(R[i])) + np.abs(a); ncons[i] = ncons.get(i, 1) + 1; R[i] = R[i] + a; Ee[i] = Ee[i] + b_
            else:
                R[i] = a; Ee[i] = b_
    return dict(centre=_up(centre), variation=_up(variation), weights=weights, alpha=alph, by_source=by_src)


def _band_shape(nodes, nid):
    for n in nodes:
        if n['id'] == nid:
            return n['shape']
    raise KeyError(nid)


def _band_alpha(nodes, nid, alpha, jac, sources):
    """Row-abs sums of the centre Jacobian from each earlier varying factor's output to node `nid`'s elements, from the
observation rows (a convolution or linear store) through exact one-step maps (normalization, slice, sigmoid)."""
    by = {n['id']: n for n in nodes}
    if nid not in by:
        return {}                    # the cut: no varying factor lies upstream of it
    n = by[nid]
    if nid in alpha:
        return alpha[nid]
    if n['kind'] == 'eval_batch_norm':
        km, kr = jac[nid]; inner = _band_alpha(nodes, n['inputs'][0], alpha, jac, sources); c = n['attrs']['channels']
        return {s1: _up(np.repeat(np.abs(km) + kr, v.size // c) * v) for s1, v in inner.items()}
    if n['kind'] == 'slice':
        a0, ln = n['attrs']['start'], n['attrs']['length']; inner = _band_alpha(nodes, n['inputs'][0], alpha, jac, sources)
        return {s1: v[a0:a0 + ln].copy() for s1, v in inner.items()}
    if n['kind'] == 'sigmoid':
        sm, sr = jac[nid]; inner = _band_alpha(nodes, n['inputs'][0], alpha, jac, sources)
        return {s1: _up((np.abs(sm) + sr) * v) for s1, v in inner.items()}
    if n['kind'] == 'relu':
        inner = _band_alpha(nodes, n['inputs'][0], alpha, jac, sources)
        return {s1: v * jac[nid] for s1, v in inner.items()}
    if n['kind'] in ('add', 'broadcast_add', 'broadcast_multiply'):
        A = _band_alpha(nodes, n['inputs'][0], alpha, jac, sources); Bq = _band_alpha(nodes, n['inputs'][1], alpha, jac, sources); keys = set(A) | set(Bq)
        if n['kind'] == 'add':
            return {s1: _up(A.get(s1, 0.0) + Bq.get(s1, 0.0)) for s1 in keys}
        c = n['attrs']['channels']; size = int(np.prod(n['shape'])); m = size // c
        if n['kind'] == 'broadcast_add':
            return {s1: _up(A.get(s1, np.zeros(size)) + np.repeat(Bq.get(s1, np.zeros(c)), m)) for s1 in keys}
        xc, gc = sources['centre'][n['inputs'][0]].astype('f8'), np.repeat(sources['centre'][n['inputs'][1]].astype('f8'), m)
        return {s1: _up(np.abs(gc) * A.get(s1, np.zeros(size)) + np.abs(xc) * np.repeat(Bq.get(s1, np.zeros(c)), m) * (1 + _IDEAL_U)) for s1 in keys}
    raise ValueError('No observation rows reach ' + nid)


def box_sound_band(net, component, box, images, pair, *, plant=None, state=None):
    """A SOUND band W for the binary32 realization of the query `score[a] - score[b]` on the box's consumer chain, from the
separating cut to the scores: the fidelity law's `defect` and `sens` fields discharged.

THE OBJECTS. The IDEAL I: the chain's stores exact on the reals (IDEAL's). The REALIZATION R: the same stores in binary32
round-to-nearest-even in the source's order. `embed`: each word as the exact rational it denotes. The events: the chain's
stores in source order. Dom: the states whose every store lies within `delta` of the ideal step from its stored inputs,
started from a realized cut in P_real (the realized images' product); every node of such a state, and of the ideal tail
from it, lies in the IDEAL's range over P_ext = hull(P_ideal, P_real) widened by the deviation D. `disp`: for two states
at one position that differ only in the last store, sum over its elements of omega |x - y| (omega the supremum over Dom of
|dQ/dstore|); `sens` = 1; `defect e` = sum over the store's elements of omega * delta.

THE DERIVATION. delta per element: per binary32 operation half a spacing at the largest |result| over Dom (RNE), with the
exact error decomposition of each store (`ordered_contact_identity`, `stored_products_identity`); the normalization's
realized divisor; the sigmoid by exhaustive enumeration of its Dom words against the exact sigmoid. omega: rows of the
centre Jacobian (float64 with an outward envelope, cancellation kept) plus the variation over Dom bounded with one absolute
value at each varying factor (the products' partners, the sigmoid's slope): sum_s (|R_s| + E_s + V_s) . (|dJ_s| D_s).
D at a node: the same law with the node as the observation (every convolution and linear store), one exact step elsewhere.
W = sum delta . omega, on the pair's difference row; per-score bands for every rival; the frame of every rectifier over Dom.
`plant` (calibration only): scale one store's delta after Dom is fixed; `state` (calibration only): a dict that receives the
per-element delta, D, Dom and ideal ranges. No LP, no optimizer, no search."""
    from .original_field_box import _source_cut
    graph = net.g; source = net.source; t0 = perf_counter(); stage = {}
    a, b = pair; need(type(a) is int and type(b) is int and a < b, 'An ordered score pair (a < b, a owns the tie) is required')
    PB = _box_cut_images(net, component, box, images); O = _ideal_box_objects(net, component, box); cut = O['cut']; cut_shape = PB['cut_shape']
    cn = _consumer_nodes(graph); nodes = _query_chain(graph, component, cn); need(nodes[-1]['id'] == cn['scores'], 'The chain ends at the scores')
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}; nscores = int(np.prod(source.shape(cn['scores'])))
    need(0 <= a < b < nscores, 'The pair indexes the scores')
    # the cut box P_ext and the IDEAL over it
    Pl, Ph = [z.reshape(-1) for z in O['P'][cut]]; Cl, Ch = [z.reshape(-1) for z in O['C'][cut]]
    Rl, Rh = _xint(PB['lo'].astype('f8')), _xint(PB['hi'].astype('f8'))
    El = np.asarray([min(x, y) for x, y in zip(Pl.tolist(), Rl.tolist())], object); Eh = np.asarray([max(x, y) for x, y in zip(Ph.tolist(), Rh.tolist())], object)
    beta = _ideal_exact(graph, nodes, cut, Cl.reshape(O['P'][cut][0].shape), Ch.reshape(O['P'][cut][0].shape)); beta[cut] = (Cl, Ch)
    dlo = _xf(El - Ch, -1); dhi = _xf(Eh - Cl, 1)
    T = _ideal_taylor(graph, nodes, cut, beta, dlo, dhi, scores=cn['scores'], pair=(a, b))
    stage['ideal_taylor'] = perf_counter() - t0; rg, probes = _band_ranges(graph, nodes, cut, beta, dlo, dhi, (El, Eh), T); stage['ranges'] = perf_counter() - t0
    q = T['query']; bl, bh = beta[cn['scores']]; bl, bh = bl.reshape(-1), bh.reshape(-1); unit = 2.0 ** -20
    Qx_hi = float(np.nextafter(float(Fraction(bh[a] - bl[b], 1 << _IDEAL_P)) + float(_up(q['up'] + q['noise'] + q['envelope'])), np.inf))
    Qx_lo = float(np.nextafter(float(Fraction(bl[a] - bh[b], 1 << _IDEAL_P)) - float(_up(q['down'] + q['noise'] + q['envelope'])), -np.inf))
    riv = T['rivals']['index']
    gap_a = [-float(np.nextafter(float(_xf(np.asarray([bh[r] - bl[a]], object), 1)[0]) + T['rivals']['up_a'][i], np.inf)) for i, r in enumerate(riv)]
    gap_b = [-float(np.nextafter(float(_xf(np.asarray([bh[r] - bl[b]], object), 1)[0]) + T['rivals']['up_b'][i], np.inf)) for i, r in enumerate(riv)]
    # the realized centre trajectory: the source's own stores from the realized cut at the box centre
    x = O['centre']; cb = _source_cut(net, component, x); need(cb is not None, 'The centre has a nonfinite source prefix')
    cbf = np.asarray(cb, 'f4').reshape(-1); roster = np.arange(nscores, dtype='f4')
    vals = _cut_values(graph, component, cn, cbf[None], roster, cut_shape); vc = {k: np.asarray(v)[0].reshape(-1) for k, v in vals.items() if k != cn['roster']}
    vc[cut] = cbf; need(np.all((cbf.astype('f8') >= rg[cut][0]) & (cbf.astype('f8') <= rg[cut][1])), 'The realized centre cut lies in P_ext')
    # the centre Jacobian's factors
    jac = {}
    for n in nodes:
        if n['kind'] == 'eval_batch_norm':
            jac[n['id']] = _band_scale(n, prm)
        elif n['kind'] == 'relu':
            jac[n['id']] = (vc[n['inputs'][0]] > 0).astype('f8')
        elif n['kind'] == 'sigmoid':
            jac[n['id']] = _band_sig_slope(vc[n['inputs'][0]])
    by = {n['id']: n for n in nodes}; obs = {n['id'] for n in nodes if n['kind'] in ('conv2d', 'linear') and n['id'] != nodes[-2]['id']}
    delta = {}; D = {cut: np.zeros(cbf.size)}; dom = {cut: rg[cut]}; ops = {}; alpha = {}; src = dict(cut=cut, v={}, vn={}, w={}, wn={}, centre=vc); dev = {}; frames = {}
    exact_kinds = ('relu', 'slice', 'reshape', 'gather')
    for n in nodes:
        nid = n['id']; k = n['kind']; s = n['attrs']; ins = n['inputs']; xs = [vc[i] for i in ins]; dm = [dom[i] for i in ins]
        om = None
        if k == 'eval_batch_norm':
            km, kr = jac[nid]; c = s['channels']; m = vc[nid].size // c
            om = np.maximum(np.abs(rg[nid][0]), np.abs(rg[nid][1])) + np.repeat(np.abs(km) + kr, m) * D[ins[0]] + _BAND_SLACK
        y, d, op = _band_defect(n, xs, dm, prm, om)
        need(np.array_equal(np.asarray(y, 'f4').reshape(-1).view('<u4'), vc[nid].view('<u4')), 'The replay differs from the source store at ' + nid)
        if k == 'eval_batch_norm':
            need(float(d.max()) <= _BAND_SLACK, 'The a priori slack covers the normalization defect at ' + nid)
        ops[nid] = dict(op, elements=int(d.size), delta_max=float(d.max()), delta_sum=float(_up(d.sum())))
        if k not in exact_kinds and float(d.max()) > 0:
            delta[nid] = d
        if nid in obs:
            size = vc[nid].size; res = _band_back(graph, nodes, nid, np.eye(size), vc, jac, delta, src, alpha=True)
            Dn = _up(res['centre'] + res['variation']); alpha[nid] = res['alpha']
            dev[nid] = dict(rows=size, centre_max=float(res['centre'].max()), variation_max=float(res['variation'].max()))
        elif k == 'eval_batch_norm':
            km, kr = jac[nid]; m = d.size // s['channels']; Dn = _up(np.repeat(np.abs(km) + kr, m) * D[ins[0]] + d)
        elif k == 'relu':
            Dn = np.where(dom[ins[0]][1] <= 0, 0.0, D[ins[0]])        # certified inactive on Dom: realized and ideal both exactly 0
        elif k == 'add':
            Dn = _up(D[ins[0]] + D[ins[1]] + d)
        elif k == 'spatial_mean':
            Dn = _up(D[ins[0]].reshape(s['channels'], -1).mean(1) * (1 + _gam(64)) + d)
        elif k == 'slice':
            Dn = D[ins[0]][s['start']:s['start'] + s['length']].copy()
        elif k == 'sigmoid':
            L, U = dom[ins[0]]; sl = 1.0 / (1.0 + np.exp(-np.where((L <= 0) & (U >= 0), 0.0, np.where(U < 0, U, L))))
            slope = np.minimum(0.25, sl * (1 - sl) * (1 + 1e-9) + 1e-300); Dn = _up(slope * D[ins[0]] + d)
        elif k == 'broadcast_multiply':
            c = s['channels']; m = d.size // c; mx = np.maximum(np.abs(dom[ins[0]][0]), np.abs(dom[ins[0]][1])); mg = np.repeat(np.maximum(np.abs(dom[ins[1]][0]), np.abs(dom[ins[1]][1])), m)
            Dg = np.repeat(D[ins[1]], m); Dn = _up(mg * D[ins[0]] + mx * Dg + D[ins[0]] * Dg + d)
        elif k == 'broadcast_add':
            m = d.size // s['channels']; Dn = _up(D[ins[0]] + np.repeat(D[ins[1]], m) + d)
        elif k == 'conv2d':
            p_ = [prm[q] for q in n['parameters']]; Dn = _up(np.abs(_ideal_matrix(n, p_)) @ D[ins[0]] * (1 + _gam(4096)) + d)
        elif k == 'reshape':
            Dn = D[ins[0]].copy()
        elif k == 'gather':
            Dn = D[ins[0]][np.asarray(s['indices'])]
        else:
            raise ValueError(k)
        D[nid] = Dn; dom[nid] = (_dn(rg[nid][0] - Dn), _upx(rg[nid][1] + Dn))
        # the varying factors: their |dJ| over Dom, carried to v (deviation) and w (earlier factors' rows)
        if k == 'relu':
            L, U = dom[ins[0]]; act = L > 0; ina = U <= 0; st = ~(act | ina); Dp = D[ins[0]]
            il, ih = rg[ins[0]]; marg = np.where(il > 0, il, np.where(ih <= 0, -ih, 0.0))
            frames[nid] = dict(elements=int(L.size), active=int(act.sum()), inactive=int(ina.sum()), straddle=int(st.sum()),
                               least_ideal_margin=float(marg.min()), deviation_max=float(Dp.max()), least_margin_over_deviation=float((marg / np.maximum(Dp, 1e-300)).min()),
                               straddling=[dict(element=int(i), ideal=[float(il[i]), float(ih[i])], deviation=float(Dp[i]), realized_centre_slope=float(jac[nid][i])) for i in np.flatnonzero(st)[:64]])
            if st.any():                       # the reference slope 1/2 at a switch: every slope on Dom lies within 1/2 of it
                jac[nid] = np.where(st, 0.5, jac[nid])
                src['v'][nid] = _up(np.where(st, 0.5 * Dp, 0.0)); src['vn'][nid] = float(src['v'][nid].max())
                ap = _band_alpha(nodes, ins[0], alpha, jac, src); src['w'][nid] = {s1: np.where(st, 0.5 * v, 0.0) for s1, v in ap.items()}
                src['wn'][nid] = {s1: float(v.max()) for s1, v in src['w'][nid].items()}
        if k == 'sigmoid':
            uc = vc[ins[0]].astype('f8'); L, U = dom[ins[0]]; ds = _up(_BAND_SIG2 * np.maximum(U - uc, uc - L))
            src['v'][nid] = _up(ds * D[ins[0]]); src['vn'][nid] = float(src['v'][nid].max())
            au = _band_alpha(nodes, ins[0], alpha, jac, src); src['w'][nid] = {s1: _up(ds * v) for s1, v in au.items()}
            src['wn'][nid] = {s1: float(v.max()) for s1, v in src['w'][nid].items()}
        elif k == 'broadcast_multiply':
            c = s['channels']; m = d.size // c; xc, gc = vc[ins[0]].astype('f8'), vc[ins[1]].astype('f8')
            dx = _up(np.maximum(dom[ins[0]][1] - xc, xc - dom[ins[0]][0])); dg = np.repeat(_up(np.maximum(dom[ins[1]][1] - gc, gc - dom[ins[1]][0])), m)
            src['v'][nid] = _up(dg * D[ins[0]] + dx * np.repeat(D[ins[1]], m)); src['vn'][nid] = float(src['v'][nid].max())
            ax = _band_alpha(nodes, ins[0], alpha, jac, src); ag = _band_alpha(nodes, ins[1], alpha, jac, src)
            src['w'][nid] = {s1: _up(dg * ax[s1] + dx * np.repeat(ag.get(s1, np.zeros(c)), m)) for s1 in ax}
            src['wn'][nid] = {s1: float(v.max()) for s1, v in src['w'][nid].items()}
            src['g'] = src.get('g', {}); src['g'][nid] = dict(gain_dJ_max=float(dg.max()), field_dJ_max=float(dx.max()))
    straddle = sum(f['straddle'] for f in frames.values())
    stage['forward'] = perf_counter() - t0
    if state is not None:
        state.update(delta=dict(delta), D=dict(D), dom=dict(dom), ranges=dict(rg))
    if plant is not None:
        need(plant['node'] in delta, 'A planted defect names a store with a defect'); delta = dict(delta); delta[plant['node']] = delta[plant['node']] * float(plant['factor'])
    # the band on the pair's difference row, and per store
    row = np.zeros((1, nscores)); row[0, a] = 1.0; row[0, b] = -1.0
    res = _band_back(graph, nodes, cn['scores'], row, vc, jac, delta, src, keep=True)
    Wc, Wv = float(res['centre'][0]), float(res['variation'][0]); W = float(_up(Wc + Wv))
    terms = [Fraction(float(_up(res['weights'][nid][0] @ delta[nid]))) for nid in delta if nid in res['weights']]
    W_exact = sum(terms, Fraction(0)) + Fraction(Wv)
    stores = []
    for nid in delta:
        if nid not in res['weights']:
            continue
        om_ = res['weights'][nid][0]; dl = delta[nid]
        stores.append(dict(node=nid, kind=by[nid]['kind'], elements=int(dl.size), units=float(_up(om_ @ dl)) / unit, delta_max=float(dl.max()), delta_sum=float(_up(dl.sum())),
                           omega_max=float(om_.max()), omega_sum=float(_up(om_.sum())), operands=ops[nid]))
    # every rival: a band per score, the difference band their sum
    stage['pair_row'] = perf_counter() - t0; rv = _band_back(graph, nodes, cn['scores'], np.eye(nscores), vc, jac, delta, src); stage['rivals'] = perf_counter() - t0
    Bs = _up(rv['centre'] + rv['variation'])
    rivals = []
    for i, r in enumerate(riv):
        wa, wb = float(_up(Bs[r] + Bs[a])), float(_up(Bs[r] + Bs[b]))
        rivals.append(dict(rival=int(r), gap_a=gap_a[i], gap_b=gap_b[i], band_a=wa, band_b=wb, clears=bool(gap_a[i] > wa and gap_b[i] > wb)))
    rivals_clear = all(r_['clears'] for r_ in rivals)
    margin_ext = -Qx_hi if Qx_hi < 0 else None
    status = 'certified faithful' if (margin_ext is not None and W < margin_ext and rivals_clear) else 'band'
    least = min(rivals, key=lambda r_: min(r_['gap_a'] - r_['band_a'], r_['gap_b'] - r_['band_b']))
    result = dict(law=BOX_SOUND_BAND_LAW, source=source.identity, component=component['id'], box=PB['box_record'], pair=[a, b],
        query=f'score[{a}] - score[{b}], {a} owns the tie: the band on the difference row', images=dict(digest=PB['images_digest'], words=len(PB['bits'])),
        objects=dict(ideal='every store exact on the reals (IDEAL: the constants as rationals, the exact sqrt, the exact sigmoid, max(x, 0))',
                     realization='the same stores in binary32 round-to-nearest-even in the source\'s operation order (the source\'s own stores, replayed bit for bit)',
                     embed='each binary32 word read as the exact rational it denotes', events='the chain\'s stores in source order, from the cut to the scores',
                     word=[n['id'] for n in nodes],
                     Dom='the states whose every store lies within delta of the ideal step from its stored inputs, from a realized cut in P_real; '
                         'every node of such a state and of the ideal tail from it lies in the ideal range over P_ext widened by D',
                     disp='for two states at one position differing only in the last store: sum over its elements of omega * |x - y|; otherwise 1 '
                          '(|Q| + W on Dom is far below 1)',
                     sens='1 on every word', defect='sum over the event\'s store of omega * delta',
                     observation='the difference row Q = score[a] - score[b] (and every score, for the rivals)'),
        cut_box=dict(P_ext='hull of P_ideal and the realized images\' hull (the realized cut lies in P_real)', half_width_max=float(np.maximum(-dlo, dhi).max()),
                     realized_below_ideal=int(sum(1 for x_, y_ in zip(Rl.tolist(), Pl.tolist()) if x_ < y_)), realized_above_ideal=int(sum(1 for x_, y_ in zip(Rh.tolist(), Ph.tolist()) if x_ > y_))),
        ideal_ext=dict(Q=[Qx_lo, Qx_hi], Q_units=[Qx_lo / unit, Qx_hi / unit], margin_units=None if margin_ext is None else margin_ext / unit,
                       first_order_units=dict(up=q['up'] / unit, down=q['down'] / unit), remainder_units=dict(second_order=q['noise'] / unit, envelope=q['envelope'] / unit),
                       frames_straddle=sum(f['straddle'] for f in T['frames'].values()), probes=probes,
                       form='the IDEAL consumer over P_ext (IDEAL\'s Taylor model): the ideal tail from every realized cut'),
        band=dict(W=W, W_units=W / unit, W_exact=str(W_exact), centre_units=Wc / unit, variation_units=Wv / unit, stores=sorted(stores, key=lambda r_: -r_['units']),
                  variation_by_source={k_: dict(units=v_ / unit, kind=by[k_]['kind'], dJ_D_max=src['vn'][k_]) for k_, v_ in res['by_source'].items()},
                  form='W = sum over stores of omega . delta (centre rows plus their envelope) + sum over the varying factors of (|R_s| + E_s + V_s) . (|dJ_s| D_s)'),
        deviation=dict(max_by_node={nid: float(D[nid].max()) for nid in D if nid != cut}, observations=dev),
        frames=frames, realized_frame=dict(constant=bool(straddle == 0), switches=straddle, nodes={k_: f_['straddling'] for k_, f_ in frames.items() if f_['straddle']},
                                           form='a rectifier element whose pre-activation range over Dom (the ideal range widened by the deviation D) meets zero: the realized frame there is not certified; '
                                                'the band carries it as a varying factor with |dJ| <= 1'),
        rivals=dict(count=len(rivals), clear=bool(rivals_clear), least=least, score_band_max_units=float(Bs.max()) / unit,
                                   rows=rivals, form='band(S_r - S_p) <= band(S_r) + band(S_p); the ideal gap over P_ext from IDEAL\'s Taylor model'),
        decision=dict(status=status, pair_cleared=bool(margin_ext is not None and W < margin_ext), rivals_cleared=bool(rivals_clear),
                      realized_choice_in_pair=bool(rivals_clear),
                      reading=('the realized decision equals the ideal one on all of B' if status == 'certified faithful' else
                               'every rival is certified out of the realized decision on all of B (the realized first maximum is the realized pair comparison); '
                               'the pair is a band cell: W exceeds the ideal margin')),
        plant=plant, proof=_BAND_DECLARATIONS,
        grade='W is a BOUND on B for the consumer chain from the cut (the stem is not in it): every coefficient derived, its operands recorded. '
              'It says nothing about D, other boxes or contexts; the realized deviation at read points is a point fact.',
        seconds=dict(total=round(perf_counter() - t0, 1), **{k_: round(v_, 1) for k_, v_ in stage.items()}), source_executions=0, original_model_queries=0)
    result['id'] = 'source-box-sound-band-' + digest({k_: v_ for k_, v_ in result.items() if k_ != 'seconds'})
    return result


def verify_box_sound_band(net, component, box, images, record):
    """Replay a sound band without any search: authenticate it, re-derive every range, defect, deviation, row and bound, and
compare. A changed source, box, pair, image set, coefficient or bound (a forged defect included) is refused."""
    need(isinstance(record, dict) and record.get('law') == BOX_SOUND_BAND_LAW
         and record.get('id') == 'source-box-sound-band-' + digest({k: v for k, v in record.items() if k not in ('id', 'seconds')}), 'An authenticated box sound band is required')
    need(record['source'] == net.source.identity and record['component'] == component['id'], 'The band belongs to another source or cut')
    again = box_sound_band(net, component, box, images, (int(record['pair'][0]), int(record['pair'][1])), plant=record.get('plant'))
    need(again['box']['id'] == record['box']['id'], 'The band belongs to another box')
    need(again['images'] == record['images'], 'The image set differs')
    for key in ('pair', 'query', 'objects', 'decision', 'proof'):
        need(again[key] == record[key], 'The replay differs: ' + key)
    for key in ('cut_box', 'ideal_ext', 'band', 'deviation', 'frames', 'realized_frame', 'rivals'):
        need(_close(again[key], record[key]), 'The replay differs: ' + key)
    return dict(verified=True, id=record['id'], W_units=record['band']['W_units'], status=record['decision']['status'])


def _band_ideal_at_cuts(graph, nodes, cut, cuts, pair, cut_shape):
    """The IDEAL consumer evaluated exactly (2^-160, outward at the irrational stores) from each supplied cut vector: the
query interval. With realized cuts it is the ideal tail from the realized cut, the object the band compares against."""
    a, b = pair; out = []
    for c in cuts:
        X = _xint(np.asarray(c, 'f8')).reshape(cut_shape); iv = _ideal_exact(graph, nodes, cut, X, X); sl, sh = [z.reshape(-1) for z in iv[nodes[-1]['id']]]
        out.append((Fraction(sl[a] - sh[b], 1 << _IDEAL_P), Fraction(sh[a] - sl[b], 1 << _IDEAL_P)))
    return out


# ------------------------------------------------------------------------------------------------------------------
# The sound band at a POINT (A4 lane BAND, the extension, 2026-11-09): the same defect fan with the point as the region,
# over the whole word from the input (the stem's stores included), one band per rival's difference row. Dom is the
# realized enclosure around the point's IDEAL trajectory (evaluated exactly): every node within the derived deviation D of
# its ideal value. New entry points only; every function above is unchanged.
POINT_SOUND_BAND_LAW = 'source-point-sound-band/v1'


def _band_sig_fast(n, x, L, U):
    """The sigmoid store's defect per element over every binary32 input word in [L, U]: the source's realized
RN(1/RN(1+exp32(-u))) at every word against the exact sigmoid enclosed in float64 -- exp(-u) = exp(-a) exp(-t) with
exp(-a) at a dyadic anchor a (2^-10 grid) enclosed exactly (`_iexp`) and exp(-t), |t| <= 2^-11, by its quartic Taylor
polynomial with a remainder below 3e-19 and a float64 envelope of 1e-15 relative, then 1/(1 + E) outward. Returns (y, delta,
words)."""
    from .native_preimages import rank as _rank, word as _word
    F = np.float32; P = _IDEAL_P; h = 2.0 ** -10
    with np.errstate(over='ignore'):
        y = np.divide(F(1), np.add(F(1), np.exp(-x), dtype=F), dtype=F)
    l32 = L.astype('f4'); l32 = np.where(l32.astype('f8') > L, np.nextafter(l32, np.float32(-np.inf)), l32)
    h32 = U.astype('f4'); h32 = np.where(h32.astype('f8') < U, np.nextafter(h32, np.float32(np.inf)), h32)
    r0, r1 = _rank(l32), _rank(h32); d = np.empty(x.size); words = 0; cache = {}
    for i in range(x.size):
        ws = _word(np.arange(int(r0[i]), int(r1[i]) + 1, dtype='int64')).astype(F); need(np.any(ws == x[i]), 'The centre word lies in its Dom range')
        need(np.all(np.abs(ws) < 80.0), 'A sigmoid input inside the float64 enclosure range')
        with np.errstate(over='ignore'):
            yy = np.divide(F(1), np.add(F(1), np.exp(-ws), dtype=F), dtype=F).astype('f8')
        w = ws.astype('f8'); k = np.rint(w / h); a = k * h; t = w - a                     # exact: both dyadic, |t| <= 2^-11
        need(np.all(np.abs(t) <= h / 2), 'The anchor offset is within half a grid step')
        lo = np.empty(w.size); hi = np.empty(w.size)
        for kk in np.unique(k).tolist():
            if kk not in cache:
                A = int(round(kk)) << (P - 10); el, eh = _iexp(-A); cache[kk] = (float(_xf(np.asarray([el], object), -1)[0]), float(_xf(np.asarray([eh], object), 1)[0]))
            m = k == kk; lo[m], hi[m] = cache[kk]
        p = 1.0 - t * (1.0 - t * (0.5 - t * (1.0 / 6.0 - t / 24.0)))
        env = 1e-15 * np.abs(p) + 3e-19
        El = _dn(lo * _dn(p - env)); Eh = _upx(hi * _upx(p + env))
        sl = _dn(1.0 / _upx(1.0 + Eh)); sh = _upx(1.0 / _dn(1.0 + El))
        e = np.maximum(yy - sl, sh - yy); d[i] = float(e.max()) * (1 + 4 * _IDEAL_U) + _IDEAL_TINY; words += ws.size
    return y, d, words


def _band_point_objects(net, component, x):
    """The point's realized trajectory (the source's stem from the original, then the consumer chain from the source cut,
checked bit for bit) and its IDEAL trajectory, exact at 2^-160 over the stem and the chain."""
    from .original_field_box import _source_cut
    graph = net.g; source = net.source; source.authenticate(component); roles = component['roles']; port = roles['original']
    by = {n['id']: n for n in graph['nodes']}; cut = roles['cut']; stem = [by[k] for k in component['source_nodes']]
    need([n['id'] for n in stem] == [roles['affine'], roles['normalization'], cut], 'The stem is affine, normalization, rectifier')
    cn = _consumer_nodes(graph); nodes = _query_chain(graph, component, cn); need(nodes[-1]['id'] == cn['scores'], 'The chain ends at the scores')
    shape = tuple(source.shape(port)); x = np.ascontiguousarray(np.asarray(x, 'f4').reshape(shape)); need(np.isfinite(x).all(), 'A finite original')
    c = _source_cut(net, component, x); need(c is not None, 'A nonfinite stem at the point')
    nscores = int(np.prod(source.shape(cn['scores']))); cut_shape = tuple(source.shape(cut))
    v = _cut_values(graph, component, cn, np.asarray(c, 'f4').reshape(1, -1), np.arange(nscores, dtype='f4'), cut_shape)
    vc = {port: x.reshape(-1)}
    for n in stem:
        with np.errstate(over='ignore', invalid='ignore'):
            vc[n['id']] = np.asarray(net.primitive(n, [vc[k].reshape(source.shape(k)) for k in n['inputs']], [net.params[p] for p in n['parameters']]), 'f4').reshape(-1)
    need(np.array_equal(vc[cut].view('<u4'), np.asarray(c, 'f4').reshape(-1).view('<u4')), 'The stem replay is the source cut')
    for k, a in v.items():
        if k != cn['roster'] and k not in vc:
            vc[k] = np.asarray(a)[0].reshape(-1)
    iv = _ideal_exact(graph, stem + nodes, port, _xint(x), _xint(x))
    return dict(graph=graph, source=source, port=port, cut=cut, stem=stem, nodes=nodes, cn=cn, x=x, vc=vc, iv=iv, nscores=nscores)


def point_sound_band(net, component, x, support, *, decision=None):
    """A SOUND band at one encoded point (x, support) for every rival's difference row: the fidelity law's `defect` and
`sens` fields discharged with the point as the region, over the whole word from the original (stem and chain).

The objects are `box_sound_band`'s with the region a point: the realized start is the original itself (exact), Dom the
states whose every store lies within delta of the ideal step from its stored inputs, every node of such a state and of
the ideal tail from it within the derived deviation D of the point's IDEAL value (exact, 2^-160). delta: half a spacing per
RN operation at the largest magnitude over Dom (the stem's 1,008-term convolution included), the normalization's realized
divisor, the sigmoid enumerated over its Dom words against the exact sigmoid (`_band_sig_fast`); D and the variation as in
`box_sound_band` (rows of the realized trajectory's Jacobian, the variation once at each varying factor, a rectifier switch
about the reference slope 1/2). One band W_r per eligible rival r on the row S_a - S_r, a the ideal decision (the first
maximum over the support in the support's order); the status `certified faithful` when every rival's exact ideal gap exceeds
its band, `band` otherwise. No LP, no optimizer, no search."""
    from .source_carried_read import stamp
    t0 = perf_counter(); O = _band_point_objects(net, component, x); graph = O['graph']; source = O['source']; vc = O['vc']; iv = O['iv']
    port = O['port']; stem = O['stem']; nodes = O['nodes']; cn = O['cn']; P = _IDEAL_P; one = 1 << P
    sup = np.asarray(support, 'f4').reshape(-1); E_ = S.ordered(np.concatenate([sup, np.full(max(0, O['nscores'] - sup.size), -1, 'f4')]), O['nscores'])
    pos = {e: i for i, e in enumerate(E_)}; sl, sh = [z.reshape(-1) for z in iv[cn['scores']]]
    a = None
    for e in E_:
        if a is None or sl[e] + sh[e] > sl[a] + sh[a]:
            a = e
    need(a is not None and len(E_) >= 2, 'A support with at least two eligible members')
    decided = all((sl[a] > sh[j]) if pos[j] < pos[a] else (sl[a] >= sh[j]) for j in E_ if j != a); need(decided, 'The ideal decision is decided at the point')
    need(decision is None or int(decision) == int(a), 'The supplied decision is the ideal first maximum')
    rivals = [j for j in E_ if j != a]; gaps = {j: Fraction(sl[a] - sh[j], one) for j in rivals}
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}; unit = 2.0 ** -20
    # the band's word: a synthetic copy node carries the stem convolution's defect, so no row is carried to the exact original
    conv0 = stem[0]; start = conv0['id'] + ':band-start'
    syn = dict(id=conv0['id'], kind='reshape', inputs=[start], parameters=[], attrs={}, shape=conv0['shape'])
    word = [syn] + stem[1:] + nodes; by = {n['id']: n for n in word}
    rg = {n['id']: (_dn(_xf(iv[n['id']][0].reshape(-1), -1)), _upx(_xf(iv[n['id']][1].reshape(-1), 1))) for n in stem + nodes}
    xs0 = [vc[port]]; d0 = (vc[port].astype('f8'), vc[port].astype('f8'))
    y0, dl0, op0 = _band_defect(conv0, xs0, [d0], prm)
    need(np.array_equal(np.asarray(y0, 'f4').reshape(-1).view('<u4'), vc[conv0['id']].view('<u4')), 'The replay differs from the source store at ' + conv0['id'])
    vcb = dict(vc); vcb[start] = vc[conv0['id']]
    jac = {}
    for n in word:
        if n['kind'] == 'eval_batch_norm':
            jac[n['id']] = _band_scale(n, prm)
        elif n['kind'] == 'relu':
            jac[n['id']] = (vcb[n['inputs'][0]] > 0).astype('f8')
        elif n['kind'] == 'sigmoid':
            jac[n['id']] = _band_sig_slope(vcb[n['inputs'][0]])
    obs = {n['id'] for n in word if n['kind'] in ('conv2d', 'linear') and n['id'] != nodes[-2]['id']}
    delta = {conv0['id']: dl0}; D = {start: np.zeros(dl0.size), conv0['id']: _up(dl0)}; dom = {conv0['id']: (_dn(rg[conv0['id']][0] - D[conv0['id']]), _upx(rg[conv0['id']][1] + D[conv0['id']]))}
    ops = {conv0['id']: dict(op0, elements=int(dl0.size), delta_max=float(dl0.max()), delta_sum=float(_up(dl0.sum())))}
    alpha = {conv0['id']: {}}; src = dict(cut=start, v={}, vn={}, w={}, wn={}, centre=vcb); frames = {}; words = 0   # no varying factor upstream of the stem
    exact_kinds = ('relu', 'slice', 'reshape', 'gather')
    for n in word[1:]:
        nid = n['id']; k = n['kind']; s = n['attrs']; ins = n['inputs']; xs = [vcb[i] for i in ins]; dm = [dom[i] for i in ins]
        om = None
        if k == 'eval_batch_norm':
            km, kr = jac[nid]; c = s['channels']; m = vcb[nid].size // c
            om = np.maximum(np.abs(rg[nid][0]), np.abs(rg[nid][1])) + np.repeat(np.abs(km) + kr, m) * D[ins[0]] + _BAND_SLACK
        if k == 'sigmoid':
            y, d, nw = _band_sig_fast(n, xs[0], dm[0][0], dm[0][1]); words += nw; op = dict(kind=k, words=int(nw), rule='every Dom word against the exact sigmoid (_band_sig_fast)')
        else:
            y, d, op = _band_defect(n, xs, dm, prm, om)
        need(np.array_equal(np.asarray(y, 'f4').reshape(-1).view('<u4'), vcb[nid].view('<u4')), 'The replay differs from the source store at ' + nid)
        if k == 'eval_batch_norm':
            need(float(d.max()) <= _BAND_SLACK, 'The a priori slack covers the normalization defect at ' + nid)
        ops[nid] = dict(op, elements=int(d.size), delta_max=float(d.max()), delta_sum=float(_up(d.sum())))
        if k not in exact_kinds and float(d.max()) > 0:
            delta[nid] = d
        if nid in obs:
            res = _band_back(graph, word, nid, np.eye(vcb[nid].size), vcb, jac, delta, src, alpha=True)
            Dn = _up(res['centre'] + res['variation']); alpha[nid] = res['alpha']
        elif k == 'eval_batch_norm':
            km, kr = jac[nid]; m = d.size // s['channels']; Dn = _up(np.repeat(np.abs(km) + kr, m) * D[ins[0]] + d)
        elif k == 'relu':
            Dn = np.where(dom[ins[0]][1] <= 0, 0.0, D[ins[0]])
        elif k == 'add':
            Dn = _up(D[ins[0]] + D[ins[1]] + d)
        elif k == 'spatial_mean':
            Dn = _up(D[ins[0]].reshape(s['channels'], -1).mean(1) * (1 + _gam(64)) + d)
        elif k == 'slice':
            Dn = D[ins[0]][s['start']:s['start'] + s['length']].copy()
        elif k == 'sigmoid':
            L, U = dom[ins[0]]; sg = 1.0 / (1.0 + np.exp(-np.where((L <= 0) & (U >= 0), 0.0, np.where(U < 0, U, L))))
            Dn = _up(np.minimum(0.25, sg * (1 - sg) * (1 + 1e-9) + 1e-300) * D[ins[0]] + d)
        elif k == 'broadcast_multiply':
            c = s['channels']; m = d.size // c; mx = np.maximum(np.abs(dom[ins[0]][0]), np.abs(dom[ins[0]][1])); mg = np.repeat(np.maximum(np.abs(dom[ins[1]][0]), np.abs(dom[ins[1]][1])), m)
            Dg = np.repeat(D[ins[1]], m); Dn = _up(mg * D[ins[0]] + mx * Dg + D[ins[0]] * Dg + d)
        elif k == 'broadcast_add':
            m = d.size // s['channels']; Dn = _up(D[ins[0]] + np.repeat(D[ins[1]], m) + d)
        elif k == 'conv2d':
            p_ = [prm[q] for q in n['parameters']]; Dn = _up(np.abs(_ideal_matrix(n, p_)) @ D[ins[0]] * (1 + _gam(4096)) + d)
        elif k == 'reshape':
            Dn = D[ins[0]].copy()
        elif k == 'gather':
            Dn = D[ins[0]][np.asarray(s['indices'])]
        else:
            raise ValueError(k)
        D[nid] = Dn; dom[nid] = (_dn(rg[nid][0] - Dn), _upx(rg[nid][1] + Dn))
        if k == 'relu':
            L, U = dom[ins[0]]; act = L > 0; ina = U <= 0; st = ~(act | ina); il, ih = rg[ins[0]]
            frames[nid] = dict(elements=int(L.size), switches=int(st.sum()), deviation_max=float(D[ins[0]].max()),
                               switching=[dict(element=int(i), ideal=float(il[i]), deviation=float(D[ins[0]][i])) for i in np.flatnonzero(st)[:16]])
            if st.any():
                jac[nid] = np.where(st, 0.5, jac[nid])
                src['v'][nid] = _up(np.where(st, 0.5 * D[ins[0]], 0.0)); src['vn'][nid] = float(src['v'][nid].max())
                ap = _band_alpha(word, ins[0], alpha, jac, src); src['w'][nid] = {s1: np.where(st, 0.5 * v, 0.0) for s1, v in ap.items()}
                src['wn'][nid] = {s1: float(v.max()) for s1, v in src['w'][nid].items()}
        if k == 'sigmoid':
            uc = vcb[ins[0]].astype('f8'); L, U = dom[ins[0]]; ds = _up(_BAND_SIG2 * np.maximum(U - uc, uc - L))
            src['v'][nid] = _up(ds * D[ins[0]]); src['vn'][nid] = float(src['v'][nid].max())
            au = _band_alpha(word, ins[0], alpha, jac, src); src['w'][nid] = {s1: _up(ds * v) for s1, v in au.items()}
            src['wn'][nid] = {s1: float(v.max()) for s1, v in src['w'][nid].items()}
        elif k == 'broadcast_multiply':
            c = s['channels']; m = d.size // c; xc, gc = vcb[ins[0]].astype('f8'), vcb[ins[1]].astype('f8')
            dx = _up(np.maximum(dom[ins[0]][1] - xc, xc - dom[ins[0]][0])); dg = np.repeat(_up(np.maximum(dom[ins[1]][1] - gc, gc - dom[ins[1]][0])), m)
            src['v'][nid] = _up(dg * D[ins[0]] + dx * np.repeat(D[ins[1]], m)); src['vn'][nid] = float(src['v'][nid].max())
            ax = _band_alpha(word, ins[0], alpha, jac, src); ag = _band_alpha(word, ins[1], alpha, jac, src)
            src['w'][nid] = {s1: _up(dg * ax[s1] + dx * np.repeat(ag.get(s1, np.zeros(c)), m)) for s1 in ax}
            src['wn'][nid] = {s1: float(v.max()) for s1, v in src['w'][nid].items()}
    t1 = perf_counter()
    rows = np.zeros((len(rivals), O['nscores']))
    for i, j in enumerate(rivals):
        rows[i, a] = 1.0; rows[i, j] = -1.0
    res = _band_back(graph, word, cn['scores'], rows, vcb, jac, delta, src)
    Wr = _up(res['centre'] + res['variation'])
    per = [dict(rival=int(j), gap_units=float(gaps[j] / Fraction(1, 1 << 20)), W_units=float(Wr[i]) / unit, centre_units=float(res['centre'][i]) / unit,
                variation_units=float(res['variation'][i]) / unit, clears=bool(Fraction(float(Wr[i])) < gaps[j])) for i, j in enumerate(rivals)]
    clear = all(p_['clears'] for p_ in per); runner = min(rivals, key=lambda j: gaps[j])
    rs = np.asarray(vc[cn['scores']], 'f4').astype('f8')
    real_dev = max(abs((Fraction(float(rs[a])) - Fraction(float(rs[j]))) - Fraction(sl[a] - sh[j], one)) for j in rivals)
    rec = dict(law=POINT_SOUND_BAND_LAW, source=source.identity, component=component['id'],
               point=dict(original=stamp(O['x']), support=dict(size=int(sup.size), eligible=[int(e) for e in E_], sha256=sha256(sup.astype('<f4').tobytes()).hexdigest())),
               ideal=dict(decision=int(a), runner_up=int(runner), margin_units=float(gaps[runner] / Fraction(1, 1 << 20))),
               band=dict(per_rival=per, W_max_units=float(Wr.max()) / unit, W_runner_up_units=float(Wr[rivals.index(runner)]) / unit,
                         centre_max_units=float(res['centre'].max()) / unit, variation_max_units=float(res['variation'].max()) / unit,
                         stem_delta_units_max=float(dl0.max()) / unit, sigmoid_words=int(words),
                         form='W_r = sum over the stem and chain stores of omega_r . delta + the variation over Dom, per rival row S_a - S_r'),
               realized=dict(max_deviation_units=float(real_dev / Fraction(1, 1 << 20)),
                             form='max over rivals of |(S_a - S_r) realized - (S_a - S_r) ideal| at the point: the realization\'s measured deviation, a point fact'),
               frames=frames, switches=int(sum(f['switches'] for f in frames.values())),
               deviation_max={k_: float(v_.max()) for k_, v_ in D.items() if k_ in obs},
               status='certified faithful' if clear else 'band', proof=_BAND_DECLARATIONS,
               grade='A sound band at one point for every rival\'s difference row, the stem included; a point fact, not a cell.',
               seconds=dict(total=round(perf_counter() - t0, 1), forward=round(t1 - t0, 1)), source_executions=0, original_model_queries=0)
    rec['id'] = 'source-point-sound-band-' + digest({k_: v_ for k_, v_ in rec.items() if k_ != 'seconds'})
    return rec


def verify_point_sound_band(net, component, x, support, record):
    """Replay a point band: authenticate it, re-derive everything at the point and compare; a changed source, point, support,
coefficient or bound is refused."""
    need(isinstance(record, dict) and record.get('law') == POINT_SOUND_BAND_LAW
         and record.get('id') == 'source-point-sound-band-' + digest({k: v for k, v in record.items() if k not in ('id', 'seconds')}), 'An authenticated point sound band is required')
    need(record['source'] == net.source.identity and record['component'] == component['id'], 'The band belongs to another source or cut')
    again = point_sound_band(net, component, x, support)
    for key in ('point', 'ideal', 'status', 'proof'):
        need(again[key] == record[key], 'The replay differs: ' + key)
    for key in ('band', 'realized', 'frames', 'deviation_max'):
        need(_close(again[key], record[key]), 'The replay differs: ' + key)
    return dict(verified=True, id=record['id'], status=record['status'], W_max_units=record['band']['W_max_units'])


# ------------------------------------------------------------------------------------------------------------------
# THE SWITCH TERM (A4 lane SWITCH, 2026-11-09): the band through the EXACT DEVIATION IDENTITY at a reference. For any
# reference linear maps J_n, the realized deviation Delta_n = z_n - i_n (z the realized trajectory, i the ideal one from
# the same start) obeys Delta_n = J_n Delta_in + e_n + nu_n, with e_n the store's rounding defect and
# nu_n = f_n(z_in) - f_n(i_in) - J_n (z_in - i_in) the stage's remainder; so Delta_obs = sum_n R_n (e_n + nu_n) EXACTLY,
# every row R_n the REFERENCE's (RC-G-TELE, `flow_sub_telescope_additive`, composed as `reference_deviation_fan`). No
# row varies, so no row-variation term is owed: the row-abs-sum term V_s of `box_sound_band`/`point_sound_band` (the
# sup-sensitivity form, where the tail's Jacobian is taken at a worst Dom state) is the hull that avalanched. The
# reference is the realized centre's Jacobian with slope 1/2 at a SWITCH (a rectifier element whose Dom range meets zero),
# where |nu| <= |Delta_in| / 2 (`switch_remainder`); nu = 0 at a certified element (`certified_active`, `certified_inactive`);
# the sigmoid's and the products' nu as `box_sound_band` bounds them (sup|sigma''| times the Dom radius; the partners' Dom
# radii). `_band_back` with no earlier-factor weights (src['w'] empty) computes exactly this form, by call. The switch set
# at a rectifier is a function of the deviation upstream of it, so the one source-order pass is its fixed point. The 2^k
# BRANCH ENUMERATION is the check: the deviation through a rectifier is a secant between its two exact branch slopes
# (`relu_secant`), the fan bound is convex in each secant so its supremum is at a branch (`fan_branch_endpoint`), and the
# additive reference form dominates the branch maximum (`fan_branch_le_reference`): B <= A at every row, a STOP otherwise.
# New entry points only; every function above is unchanged.
SWITCH_BAND_LAW = 'source-point-switch-band/v1'
BOX_SWITCH_BAND_LAW = 'source-box-switch-band/v1'
_SWITCH_DECLARATIONS = _BAND_DECLARATIONS + ['AtlasMechanics.Recovered.flow_sub_telescope_additive',
                                             'AtlasMechanics.Recovered.SoundBand.reference_deviation_fan',
                                             'AtlasMechanics.Recovered.SoundBand.switch_contact',
                                             'AtlasMechanics.Recovered.SoundBand.relu_secant',
                                             'AtlasMechanics.Recovered.SoundBand.switch_remainder',
                                             'AtlasMechanics.Recovered.SoundBand.certified_active',
                                             'AtlasMechanics.Recovered.SoundBand.certified_inactive',
                                             'AtlasMechanics.Recovered.SoundBand.fan_branch_endpoint',
                                             'AtlasMechanics.Recovered.SoundBand.fan_branch_le_reference',
                                             'AtlasMechanics.Recovered.SoundBand.fan_secant_le_reference',
                                             'AtlasMechanics.Recovered.firstMax_stable_of_rival_gaps',
                                             'AtlasMechanics.Recovered.firstMax_rival_gap_robust_iff',
                                             'AtlasMechanics.Recovered.SoundBand.rival_chain_decision']
_SWITCH_CHUNK = 1 << 23              # sigmoid words per enumeration chunk (a Dom range that meets zero holds about 2^31 words)


def _switch_sig(n, x, L, U, chunk=_SWITCH_CHUNK):
    """The sigmoid store's defect over every binary32 word of each element's Dom range (`_band_sig_fast`, by call); an
element whose range holds more than `chunk` words is enumerated in chunks of consecutive words, each one call. Returns
(y, delta, words, chunks)."""
    from .native_preimages import rank as _rank, word as _word
    F = np.float32
    l32 = L.astype('f4'); l32 = np.where(l32.astype('f8') > L, np.nextafter(l32, np.float32(-np.inf)), l32)
    h32 = U.astype('f4'); h32 = np.where(h32.astype('f8') < U, np.nextafter(h32, np.float32(np.inf)), h32)
    r0 = np.asarray(_rank(l32)).astype('int64'); r1 = np.asarray(_rank(h32)).astype('int64'); big = (r1 - r0 + 1) > chunk
    if not big.any():
        y, d, nw = _band_sig_fast(n, x, L, U)
        return y, d, int(nw), 0
    xc = np.asarray(x, 'f4').astype('f8')
    y, d, nw = _band_sig_fast(n, x, np.where(big, xc, L), np.where(big, xc, U)); nw = int(nw) - int(big.sum()); nc = 0
    for i in np.flatnonzero(big).tolist():
        lo, hi = int(r0[i]), int(r1[i])
        while lo <= hi:
            top = min(hi, lo + chunk - 1); wa, wb = np.asarray(_word(np.asarray([lo, top], 'int64'))).astype(F)
            _, dc, cw = _band_sig_fast(n, np.asarray([wa], F), np.asarray([float(wa)]), np.asarray([float(wb)]))
            need(int(cw) == top - lo + 1, 'A chunk of consecutive words holds every word between its ends')
            d[i] = max(float(d[i]), float(dc[0])); nw += int(cw); nc += 1; lo = top + 1
    return y, d, nw, nc


def _switch_jac(word, vc, prm):
    """The reference's factors at the realized centre: the ideal normalization scale, the rectifier's centre slope (0 or 1,
replaced by the reference slope at a switch during the pass), the exact sigmoid slope at the centre's input."""
    jac = {}
    for n in word:
        if n['kind'] == 'eval_batch_norm':
            jac[n['id']] = _band_scale(n, prm)
        elif n['kind'] == 'relu':
            jac[n['id']] = (vc[n['inputs'][0]] > 0).astype('f8')
        elif n['kind'] == 'sigmoid':
            jac[n['id']] = _band_sig_slope(vc[n['inputs'][0]])
    return jac


def _switch_forward(graph, word, steps, cut, vc, rg, jac, prm, delta, D, dom, ops, obs, *, sig=None, plant=None):
    """The deviation D at every node of `steps` (in source order; the caller sets D and Dom before them), by the exact
deviation identity at the reference: at every convolution and linear store in `obs` the batched reference rows
(`_band_back` with no earlier-factor weights) give sum (|R| + E) . delta + sum over the varying factors (|R_s| + E_s) . v_s;
one exact step elsewhere (`box_sound_band`'s rules). The varying factors' v: a switch's max(t, 1 - t) |Delta_in| about its
reference slope t (1/2 unless planted); the sigmoid's sup|sigma''| Dom radius times D; a product's partners' Dom radii
times D. `sig` the sigmoid's defect (None: `_band_defect`'s exact enumeration). `plant` (calibration only): dict(kind=
'switch', node, element) moves one rectifier element's ideal pre-activation to within its deviation of zero before the
frame test; dict(kind='slope', node, element, slope) sets a reference slope, refused at a certified element. The mutable
arguments receive delta, D, Dom, the operands and the reference slopes."""
    src = dict(cut=cut, v={}, vn={}, w={}, wn={}, centre=vc); frames = {}; words = 0; chunks = 0; tb = 0.0; dev = {}; planted = None
    exact_kinds = ('relu', 'slice', 'reshape', 'gather')
    for n in steps:
        nid = n['id']; k = n['kind']; s = n['attrs']; ins = n['inputs']; xs = [vc[i] for i in ins]; dm = [dom[i] for i in ins]
        om = None
        if k == 'eval_batch_norm':
            km, kr = jac[nid]; c = s['channels']; m = vc[nid].size // c
            om = np.maximum(np.abs(rg[nid][0]), np.abs(rg[nid][1])) + np.repeat(np.abs(km) + kr, m) * D[ins[0]] + _BAND_SLACK
        if k == 'sigmoid' and sig is not None:
            y, d, nw, nc = sig(n, xs[0], dm[0][0], dm[0][1]); words += nw; chunks += nc
            op = dict(kind=k, words=int(nw), chunks=int(nc), rule='every Dom word against the exact sigmoid (_band_sig_fast); a range of more than 2^23 words in chunks')
        else:
            y, d, op = _band_defect(n, xs, dm, prm, om)
            words += int(op.get('words', 0))
        need(np.array_equal(np.asarray(y, 'f4').reshape(-1).view('<u4'), vc[nid].view('<u4')), 'The replay differs from the source store at ' + nid)
        if k == 'eval_batch_norm':
            need(float(d.max()) <= _BAND_SLACK, 'The a priori slack covers the normalization defect at ' + nid)
        ops[nid] = dict(op, elements=int(d.size), delta_max=float(d.max()), delta_sum=float(_up(d.sum())))
        if k not in exact_kinds and float(d.max()) > 0:
            delta[nid] = d
        if k == 'relu':
            L, U = dom[ins[0]]; Dp = D[ins[0]]; il, ih = rg[ins[0]]
            if plant is not None and plant.get('kind') == 'switch' and plant['node'] == nid:
                j = int(plant['element']); need(0 <= j < L.size, 'A planted switch names an element of the rectifier'); L = L.copy(); U = U.copy()
                planted = dict(kind='switch', node=nid, element=j, ideal=[float(il[j]), float(ih[j])], deviation=float(Dp[j]), dom_before=[float(L[j]), float(U[j])])
                L[j] = float(_dn(Dp[j] / 4 - Dp[j])); U[j] = float(_upx(Dp[j] / 2 + Dp[j])); planted['dom_planted'] = [float(L[j]), float(U[j])]
            act = L > 0; ina = U <= 0; st = ~(act | ina); ref = np.full(L.size, 0.5)
            if plant is not None and plant.get('kind') == 'slope' and plant['node'] == nid:
                j = int(plant['element']); t_ = float(plant['slope']); need(0 <= j < L.size and 0.0 <= t_ <= 1.0, 'A reference slope in [0, 1] at an element of the rectifier')
                need(bool(st[j]) or t_ == float(jac[nid][j]), 'A reference slope at a certified element is its certified slope: the remainder is zero only there')
                ref[j] = t_; planted = dict(kind='slope', node=nid, element=j, slope=t_)
            Dn = np.where(ina, 0.0, Dp)                     # certified inactive on Dom: realized and ideal both exactly 0; else 1-Lipschitz
            marg = np.where(il > 0, il, np.where(ih <= 0, -ih, 0.0))
            frames[nid] = dict(elements=int(L.size), active=int(act.sum()), inactive=int(ina.sum()), switches=int(st.sum()), deviation_max=float(Dp.max()),
                               least_margin_over_deviation=float((marg / np.maximum(Dp, 1e-300)).min()),
                               switching=[dict(element=int(i), ideal=[float(il[i]), float(ih[i])], deviation=float(Dp[i]), centre_slope=float(jac[nid][i]),
                                               reference_slope=float(ref[i])) for i in np.flatnonzero(st)])
            if st.any():
                jac[nid] = np.where(st, ref, jac[nid])
                src['v'][nid] = _up(np.where(st, np.maximum(ref, 1.0 - ref) * Dp, 0.0)); src['vn'][nid] = float(src['v'][nid].max())
        elif nid in obs:
            t1 = perf_counter(); res = _band_back(graph, word, nid, np.eye(vc[nid].size), vc, jac, delta, src); tb += perf_counter() - t1
            Dn = _up(res['centre'] + res['variation'])
            dev[nid] = dict(rows=int(vc[nid].size), centre_max=float(res['centre'].max()), variation_max=float(res['variation'].max()))
        elif k == 'eval_batch_norm':
            km, kr = jac[nid]; m = d.size // s['channels']; Dn = _up(np.repeat(np.abs(km) + kr, m) * D[ins[0]] + d)
        elif k == 'add':
            Dn = _up(D[ins[0]] + D[ins[1]] + d)
        elif k == 'spatial_mean':
            Dn = _up(D[ins[0]].reshape(s['channels'], -1).mean(1) * (1 + _gam(64)) + d)
        elif k == 'slice':
            Dn = D[ins[0]][s['start']:s['start'] + s['length']].copy()
        elif k == 'sigmoid':
            L, U = dom[ins[0]]; sg = 1.0 / (1.0 + np.exp(-np.where((L <= 0) & (U >= 0), 0.0, np.where(U < 0, U, L))))
            Dn = _up(np.minimum(0.25, sg * (1 - sg) * (1 + 1e-9) + 1e-300) * D[ins[0]] + d)
        elif k == 'broadcast_multiply':
            c = s['channels']; m = d.size // c; mx = np.maximum(np.abs(dom[ins[0]][0]), np.abs(dom[ins[0]][1])); mg = np.repeat(np.maximum(np.abs(dom[ins[1]][0]), np.abs(dom[ins[1]][1])), m)
            Dg = np.repeat(D[ins[1]], m); Dn = _up(mg * D[ins[0]] + mx * Dg + D[ins[0]] * Dg + d)
        elif k == 'broadcast_add':
            m = d.size // s['channels']; Dn = _up(D[ins[0]] + np.repeat(D[ins[1]], m) + d)
        elif k == 'conv2d':
            p_ = [prm[q] for q in n['parameters']]; Dn = _up(np.abs(_ideal_matrix(n, p_)) @ D[ins[0]] * (1 + _gam(4096)) + d)
        elif k == 'reshape':
            Dn = D[ins[0]].copy()
        elif k == 'gather':
            Dn = D[ins[0]][np.asarray(s['indices'])]
        else:
            raise ValueError(k)
        D[nid] = Dn; dom[nid] = (_dn(rg[nid][0] - Dn), _upx(rg[nid][1] + Dn))
        if k == 'sigmoid':
            uc = vc[ins[0]].astype('f8'); L, U = dom[ins[0]]; ds = _up(_BAND_SIG2 * np.maximum(U - uc, uc - L))
            src['v'][nid] = _up(ds * D[ins[0]]); src['vn'][nid] = float(src['v'][nid].max())
        elif k == 'broadcast_multiply':
            c = s['channels']; m = d.size // c; xc, gc = vc[ins[0]].astype('f8'), vc[ins[1]].astype('f8')
            dx = _up(np.maximum(dom[ins[0]][1] - xc, xc - dom[ins[0]][0])); dg = np.repeat(_up(np.maximum(dom[ins[1]][1] - gc, gc - dom[ins[1]][0])), m)
            src['v'][nid] = _up(dg * D[ins[0]] + dx * np.repeat(D[ins[1]], m)); src['vn'][nid] = float(src['v'][nid].max())
    if plant is not None:
        need(planted is not None, 'The plant names a rectifier of the word')
    return dict(src=src, frames=frames, words=words, chunks=chunks, rows_seconds=tb, observations=dev, planted=planted)


def _switch_rows(graph, word, obs_id, rows, vc, jac, delta, src, frames, by, vertices):
    """The band on `rows` at the observation: the additive form A = centre + variation (the reference rows), its switch part
(the rectifier sources alone), and the check: for k <= `vertices` switches the branch maximum B over all 2^k slope vectors
(every switch's slope at 0 or at 1, the other factors as in A) with B <= A at every row, a STOP otherwise."""
    import itertools
    res = _band_back(graph, word, obs_id, rows, vc, jac, delta, src); A = _up(res['centre'] + res['variation'])
    relu = {k_ for k_ in src['v'] if by[k_]['kind'] == 'relu'}
    srcS = dict(src, v={k_: src['v'][k_] for k_ in relu}, vn={k_: src['vn'][k_] for k_ in relu}, w={}, wn={})
    sw_term = _band_back(graph, word, obs_id, rows, vc, jac, {}, srcS)['variation'] if relu else np.zeros(rows.shape[0])
    sw = [(k_, int(r_['element'])) for k_, f_ in frames.items() for r_ in f_['switching']]
    out = dict(A=A, centre=res['centre'], variation=res['variation'], switch=sw_term, by_source=res['by_source'], B=None,
               vertices=dict(k=len(sw), limit=int(vertices), enumerated=False))
    if len(sw) <= vertices:
        t0 = perf_counter(); srcB = dict(src, v={k_: v_ for k_, v_ in src['v'].items() if k_ not in relu}, vn={k_: v_ for k_, v_ in src['vn'].items() if k_ not in relu}, w={}, wn={})
        B = np.zeros(rows.shape[0]); at = [None] * rows.shape[0]
        for tt in itertools.product((0.0, 1.0), repeat=len(sw)):
            jt = dict(jac)
            for k_ in {k_ for k_, _ in sw}:
                jt[k_] = jac[k_].copy()
            for (k_, j_), t_ in zip(sw, tt):
                jt[k_][j_] = t_
            rb = _band_back(graph, word, obs_id, rows, vc, jt, delta, srcB); Bt = _up(rb['centre'] + rb['variation'])
            for i in np.flatnonzero(Bt > B).tolist():
                at[i] = [int(t_) for t_ in tt]
            B = np.maximum(B, Bt)
        ratio = B / A
        need(bool(np.all(B <= A * (1 + 1e-9))), 'STOP: the branch maximum exceeds the additive switch term at a row (the derivation is wrong)')
        out['B'] = B; out['branch_at'] = at
        out['vertices'] = dict(k=len(sw), limit=int(vertices), enumerated=True, count=2 ** len(sw), switches=[[k_, j_] for k_, j_ in sw],
                               ratio_B_over_A=dict(min=float(ratio.min()), max=float(ratio.max())), cross_remainder_units_max=float((A - B).max()) / 2.0 ** -20)
        out['vertex_seconds'] = perf_counter() - t0
    return out


def point_switch_band(net, component, x, support, *, decision=None, vertices=8, plant=None, state=None):
    """A SOUND band at one encoded point (x, support) for every rival's difference row, through the switch term: the fidelity
law's defect fan with the point as the region, over the whole word from the original (stem and chain), by the EXACT
deviation identity at the reference (rows at the reference only).

THE OBJECTS are `point_sound_band`'s: the IDEAL is the word's stores exact on the reals, evaluated at the point exactly
(2^-160); the REALIZATION is the source's binary32 stores in the source's order, replayed bit for bit; Dom the states whose
every store lies within delta of the ideal step from its stored inputs, every node within the derived deviation D of the
point's ideal value. THE DERIVATION: delta as `point_sound_band` (half a spacing per RN operation at the largest magnitude
over Dom, the normalization's realized divisor, the sigmoid over every Dom word, a range meeting zero in chunks); D and the
band W_r on the row S_a - S_r by Delta_obs = sum_n R_n (e_n + nu_n), the reference the realized centre's Jacobian with slope
1/2 at each switch: W_r = sum_n (|R_n| + E_n) . delta_n + sum_s (|R_s| + E_s) . v_s, no row-variation term. The check:
the 2^k branch maximum B_r <= W_r (k <= `vertices`). The realized deviation at every rival lies inside W_r (a miss refuses).
The status `certified faithful` when every rival's exact ideal gap exceeds its W_r: a POINT fact under this band, which
certifies the realized decision for every realization whose every store lies within delta of the ideal step (Dom), not a
cell of originals. `plant` (calibration only) as `_switch_forward`; `state` receives the pass. No LP, no optimizer, no search."""
    from .source_carried_read import stamp
    t0 = perf_counter(); O = _band_point_objects(net, component, x); graph = O['graph']; source = O['source']; vc = O['vc']; iv = O['iv']
    port = O['port']; stem = O['stem']; nodes = O['nodes']; cn = O['cn']; P = _IDEAL_P; one = 1 << P; unit = 2.0 ** -20
    sup = np.asarray(support, 'f4').reshape(-1); E_ = S.ordered(np.concatenate([sup, np.full(max(0, O['nscores'] - sup.size), -1, 'f4')]), O['nscores'])
    pos = {e: i for i, e in enumerate(E_)}; sl, sh = [z.reshape(-1) for z in iv[cn['scores']]]
    a = None
    for e in E_:
        if a is None or sl[e] + sh[e] > sl[a] + sh[a]:
            a = e
    need(a is not None and len(E_) >= 2, 'A support with at least two eligible members')
    decided = all((sl[a] > sh[j]) if pos[j] < pos[a] else (sl[a] >= sh[j]) for j in E_ if j != a); need(decided, 'The ideal decision is decided at the point')
    need(decision is None or int(decision) == int(a), 'The supplied decision is the ideal first maximum')
    rivals = [j for j in E_ if j != a]; gaps = {j: Fraction(sl[a] - sh[j], one) for j in rivals}
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}
    conv0 = stem[0]; start = conv0['id'] + ':band-start'
    syn = dict(id=conv0['id'], kind='reshape', inputs=[start], parameters=[], attrs={}, shape=conv0['shape'])
    word = [syn] + stem[1:] + nodes; by = {n['id']: n for n in word}
    rg = {n['id']: (_dn(_xf(iv[n['id']][0].reshape(-1), -1)), _upx(_xf(iv[n['id']][1].reshape(-1), 1))) for n in stem + nodes}
    y0, dl0, op0 = _band_defect(conv0, [vc[port]], [(vc[port].astype('f8'), vc[port].astype('f8'))], prm)
    need(np.array_equal(np.asarray(y0, 'f4').reshape(-1).view('<u4'), vc[conv0['id']].view('<u4')), 'The replay differs from the source store at ' + conv0['id'])
    vcb = dict(vc); vcb[start] = vc[conv0['id']]; jac = _switch_jac(word, vcb, prm)
    obs = {n['id'] for n in word if n['kind'] in ('conv2d', 'linear') and n['id'] != nodes[-2]['id']}
    delta = {conv0['id']: dl0}; D = {start: np.zeros(dl0.size), conv0['id']: _up(dl0)}
    dom = {conv0['id']: (_dn(rg[conv0['id']][0] - D[conv0['id']]), _upx(rg[conv0['id']][1] + D[conv0['id']]))}
    ops = {conv0['id']: dict(op0, elements=int(dl0.size), delta_max=float(dl0.max()), delta_sum=float(_up(dl0.sum())))}
    FW = _switch_forward(graph, word, word[1:], start, vcb, rg, jac, prm, delta, D, dom, ops, obs, sig=_switch_sig, plant=plant)
    src = FW['src']; frames = FW['frames']; t1 = perf_counter()
    rows = np.zeros((len(rivals), O['nscores']))
    for i, j in enumerate(rivals):
        rows[i, a] = 1.0; rows[i, j] = -1.0
    RW = _switch_rows(graph, word, cn['scores'], rows, vcb, jac, delta, src, frames, by, vertices); A = RW['A']
    rs = np.asarray(vc[cn['scores']], 'f4').astype('f8')
    real = [max(abs((Fraction(float(rs[a])) - Fraction(float(rs[j]))) - Fraction(sl[a] - sh[j], one)),
                abs((Fraction(float(rs[a])) - Fraction(float(rs[j]))) - Fraction(sh[a] - sl[j], one))) for j in rivals]
    misses = [int(j) for i, j in enumerate(rivals) if real[i] > Fraction(float(A[i]))]
    need(not misses, 'The realized deviation lies inside the band at every rival (a miss refutes the derivation)')
    per = [dict(rival=int(j), gap_units=float(gaps[j] / Fraction(1, 1 << 20)), W_units=float(A[i]) / unit, centre_units=float(RW['centre'][i]) / unit,
                variation_units=float(RW['variation'][i]) / unit, switch_units=float(RW['switch'][i]) / unit,
                branch_units=None if RW['B'] is None else float(RW['B'][i]) / unit, realized_units=float(real[i] / Fraction(1, 1 << 20)),
                clears=bool(Fraction(float(A[i])) < gaps[j]), clears_branch=None if RW['B'] is None else bool(Fraction(float(RW['B'][i])) < gaps[j]))
           for i, j in enumerate(rivals)]
    clear = all(p_['clears'] for p_ in per); runner = min(rivals, key=lambda j: gaps[j]); ri = rivals.index(runner)
    sw_list = [dict(node=k_, **r_) for k_, f_ in frames.items() for r_ in f_['switching']]
    if state is not None:
        state.update(word=word, vc=vcb, rg=rg, jac=jac, delta=dict(delta), D=dict(D), dom=dict(dom), src=src, rows=rows, rivals=rivals, decision=int(a), ops=ops)
    rec = dict(law=SWITCH_BAND_LAW, source=source.identity, component=component['id'],
               point=dict(original=stamp(O['x']), support=dict(size=int(sup.size), eligible=[int(e) for e in E_], sha256=sha256(sup.astype('<f4').tobytes()).hexdigest())),
               ideal=dict(decision=int(a), runner_up=int(runner), margin_units=float(gaps[runner] / Fraction(1, 1 << 20))),
               band=dict(per_rival=per, W_max_units=float(A.max()) / unit, W_runner_up_units=float(A[ri]) / unit, centre_max_units=float(RW['centre'].max()) / unit,
                         variation_max_units=float(RW['variation'].max()) / unit, switch_max_units=float(RW['switch'].max()) / unit,
                         stem_delta_units_max=float(dl0.max()) / unit, sigmoid_words=int(FW['words']), sigmoid_chunks=int(FW['chunks']),
                         variation_by_source={k_: dict(units=v_ / unit, kind=by[k_]['kind']) for k_, v_ in RW['by_source'].items()},
                         form='W_r = sum over the stem and chain stores of (|R_r| + E) . delta + sum over the varying factors of (|R_r,s| + E) . v_s, the rows the '
                              'reference\'s (the realized centre\'s Jacobian, slope 1/2 at a switch): the exact deviation identity, no row-variation term'),
               switch_term=dict(switches=len(sw_list), by_node={k_: f_['switches'] for k_, f_ in frames.items() if f_['switches']}, elements=sw_list,
                                remainder='|nu| <= max(t, 1 - t) |Delta_in| at a switch about its reference slope t (1/2): switch_remainder; nu = 0 at a certified element',
                                fixed_point='the switch set at a rectifier is a function of the deviation upstream of it: the one source-order pass is its fixed point'),
               vertices=RW['vertices'], realized=dict(max_deviation_units=float(max(real) / Fraction(1, 1 << 20)), misses=0,
                                                      form='max over rivals of |(S_a - S_r) realized - (S_a - S_r) ideal| at the point: the realization\'s measured deviation, a point fact'),
               frames=frames, switches=len(sw_list), deviation_max={k_: float(v_.max()) for k_, v_ in D.items() if k_ in obs},
               status='certified faithful' if clear else 'band', status_branch=None if RW['B'] is None else ('certified faithful' if all(p_['clears_branch'] for p_ in per) else 'band'),
               plant=FW['planted'], proof=_SWITCH_DECLARATIONS,
               grade='A sound band at one point for every rival\'s difference row, the stem included: the status is a POINT fact under this band (the realized decision '
                     'certified for every realization within delta per store of the ideal step), not a cell of originals; the branch maximum is the check.',
               seconds=dict(total=round(perf_counter() - t0, 1), forward=round(t1 - t0, 1), rows=round(FW['rows_seconds'], 1), vertices=round(RW.get('vertex_seconds', 0.0), 1)),
               source_executions=0, original_model_queries=0)
    rec['id'] = 'source-point-switch-band-' + digest({k_: v_ for k_, v_ in rec.items() if k_ != 'seconds'})
    return rec


def verify_point_switch_band(net, component, x, support, record):
    """Replay a point switch band: authenticate it, re-derive everything at the point and compare; a changed source, point,
support, coefficient, switch set or bound is refused."""
    need(isinstance(record, dict) and record.get('law') == SWITCH_BAND_LAW
         and record.get('id') == 'source-point-switch-band-' + digest({k: v for k, v in record.items() if k not in ('id', 'seconds')}), 'An authenticated point switch band is required')
    need(record['source'] == net.source.identity and record['component'] == component['id'], 'The band belongs to another source or cut')
    plant = record.get('plant'); plant = None if plant is None else {k: plant[k] for k in ('kind', 'node', 'element', 'slope') if k in plant}
    again = point_switch_band(net, component, x, support, vertices=int(record['vertices']['limit']), plant=plant)
    for key in ('point', 'ideal', 'status', 'status_branch', 'proof'):
        need(again[key] == record[key], 'The replay differs: ' + key)
    for key in ('band', 'switch_term', 'vertices', 'realized', 'frames', 'deviation_max', 'plant'):
        need(_close(again[key], record[key]), 'The replay differs: ' + key)
    return dict(verified=True, id=record['id'], status=record['status'], W_max_units=record['band']['W_max_units'], switches=record['switches'])


def box_switch_band(net, component, box, images, pair, *, vertices=8):
    """The box's band through the switch term: `box_sound_band`'s objects and premises (the consumer chain from the separating
cut over all of B, Dom from the realized cuts in P_real, the ideal over P_ext) with D and W by the exact deviation identity
at the reference (the realized centre trajectory's Jacobian, slope 1/2 at a switch; rows at the reference only). The
products' and the sigmoids' remainders carry the box's own spread (their partners' Dom radii over P_ext), as in
`box_sound_band`. The check: the branch maximum on the pair row (k <= `vertices`). The identity arm of the point form."""
    from .original_field_box import _source_cut
    graph = net.g; source = net.source; t0 = perf_counter(); stage = {}
    a, b = pair; need(type(a) is int and type(b) is int and a < b, 'An ordered score pair (a < b, a owns the tie) is required')
    PB = _box_cut_images(net, component, box, images); O = _ideal_box_objects(net, component, box); cut = O['cut']; cut_shape = PB['cut_shape']
    cn = _consumer_nodes(graph); nodes = _query_chain(graph, component, cn); need(nodes[-1]['id'] == cn['scores'], 'The chain ends at the scores')
    prm = {k: S.array(p).reshape(p['shape']) for k, p in graph['parameters'].items()}; nscores = int(np.prod(source.shape(cn['scores'])))
    need(0 <= a < b < nscores, 'The pair indexes the scores'); by = {n['id']: n for n in nodes}
    Pl, Ph = [z.reshape(-1) for z in O['P'][cut]]; Cl, Ch = [z.reshape(-1) for z in O['C'][cut]]
    Rl, Rh = _xint(PB['lo'].astype('f8')), _xint(PB['hi'].astype('f8'))
    El = np.asarray([min(x_, y_) for x_, y_ in zip(Pl.tolist(), Rl.tolist())], object); Eh = np.asarray([max(x_, y_) for x_, y_ in zip(Ph.tolist(), Rh.tolist())], object)
    beta = _ideal_exact(graph, nodes, cut, Cl.reshape(O['P'][cut][0].shape), Ch.reshape(O['P'][cut][0].shape)); beta[cut] = (Cl, Ch)
    dlo = _xf(El - Ch, -1); dhi = _xf(Eh - Cl, 1)
    T = _ideal_taylor(graph, nodes, cut, beta, dlo, dhi, scores=cn['scores'], pair=(a, b))
    stage['ideal_taylor'] = perf_counter() - t0; rg, probes = _band_ranges(graph, nodes, cut, beta, dlo, dhi, (El, Eh), T); stage['ranges'] = perf_counter() - t0
    q = T['query']; bl, bh = beta[cn['scores']]; bl, bh = bl.reshape(-1), bh.reshape(-1); unit = 2.0 ** -20
    Qx_hi = float(np.nextafter(float(Fraction(bh[a] - bl[b], 1 << _IDEAL_P)) + float(_up(q['up'] + q['noise'] + q['envelope'])), np.inf))
    Qx_lo = float(np.nextafter(float(Fraction(bl[a] - bh[b], 1 << _IDEAL_P)) - float(_up(q['down'] + q['noise'] + q['envelope'])), -np.inf))
    riv = T['rivals']['index']
    gap_a = [-float(np.nextafter(float(_xf(np.asarray([bh[r] - bl[a]], object), 1)[0]) + T['rivals']['up_a'][i], np.inf)) for i, r in enumerate(riv)]
    gap_b = [-float(np.nextafter(float(_xf(np.asarray([bh[r] - bl[b]], object), 1)[0]) + T['rivals']['up_b'][i], np.inf)) for i, r in enumerate(riv)]
    x = O['centre']; cb = _source_cut(net, component, x); need(cb is not None, 'The centre has a nonfinite source prefix')
    cbf = np.asarray(cb, 'f4').reshape(-1); roster = np.arange(nscores, dtype='f4')
    vals = _cut_values(graph, component, cn, cbf[None], roster, cut_shape); vc = {k: np.asarray(v)[0].reshape(-1) for k, v in vals.items() if k != cn['roster']}
    vc[cut] = cbf; need(np.all((cbf.astype('f8') >= rg[cut][0]) & (cbf.astype('f8') <= rg[cut][1])), 'The realized centre cut lies in P_ext')
    jac = _switch_jac(nodes, vc, prm); obs = {n['id'] for n in nodes if n['kind'] in ('conv2d', 'linear') and n['id'] != nodes[-2]['id']}
    delta = {}; D = {cut: np.zeros(cbf.size)}; dom = {cut: rg[cut]}; ops = {}
    FW = _switch_forward(graph, nodes, nodes, cut, vc, rg, jac, prm, delta, D, dom, ops, obs, sig=None); src = FW['src']; frames = FW['frames']
    stage['forward'] = perf_counter() - t0
    row = np.zeros((1, nscores)); row[0, a] = 1.0; row[0, b] = -1.0
    RW = _switch_rows(graph, nodes, cn['scores'], row, vc, jac, delta, src, frames, by, vertices); W = float(RW['A'][0]); stage['pair_row'] = perf_counter() - t0
    rv = _band_back(graph, nodes, cn['scores'], np.eye(nscores), vc, jac, delta, src); Bs = _up(rv['centre'] + rv['variation']); stage['rivals'] = perf_counter() - t0
    rivals = []
    for i, r in enumerate(riv):
        wa, wb = float(_up(Bs[r] + Bs[a])), float(_up(Bs[r] + Bs[b]))
        rivals.append(dict(rival=int(r), gap_a=gap_a[i], gap_b=gap_b[i], band_a=wa, band_b=wb, clears=bool(gap_a[i] > wa and gap_b[i] > wb)))
    rivals_clear = all(r_['clears'] for r_ in rivals); margin_ext = -Qx_hi if Qx_hi < 0 else None
    status = 'certified faithful' if (margin_ext is not None and W < margin_ext and rivals_clear) else 'band'
    least = min(rivals, key=lambda r_: min(r_['gap_a'] - r_['band_a'], r_['gap_b'] - r_['band_b']))
    sw_list = [dict(node=k_, **r_) for k_, f_ in frames.items() for r_ in f_['switching']]
    result = dict(law=BOX_SWITCH_BAND_LAW, source=source.identity, component=component['id'], box=PB['box_record'], pair=[a, b],
        query=f'score[{a}] - score[{b}], {a} owns the tie: the band on the difference row', images=dict(digest=PB['images_digest'], words=len(PB['bits'])),
        ideal_ext=dict(Q=[Qx_lo, Qx_hi], Q_units=[Qx_lo / unit, Qx_hi / unit], margin_units=None if margin_ext is None else margin_ext / unit,
                       form='the IDEAL consumer over P_ext (IDEAL\'s Taylor model): the ideal tail from every realized cut'),
        band=dict(W=W, W_units=W / unit, centre_units=float(RW['centre'][0]) / unit, variation_units=float(RW['variation'][0]) / unit,
                  switch_units=float(RW['switch'][0]) / unit, branch_units=None if RW['B'] is None else float(RW['B'][0]) / unit,
                  variation_by_source={k_: dict(units=v_ / unit, kind=by[k_]['kind']) for k_, v_ in RW['by_source'].items()},
                  form='W = sum over stores of (|R| + E) . delta + sum over the varying factors of (|R_s| + E_s) . v_s, the rows the reference\'s: '
                       'the exact deviation identity, no row-variation term'),
        switch_term=dict(switches=len(sw_list), elements=sw_list), vertices=RW['vertices'],
        deviation=dict(max_by_node={nid: float(D[nid].max()) for nid in D if nid != cut}, observations=FW['observations']), frames=frames,
        realized_frame=dict(constant=bool(not sw_list), switches=len(sw_list)),
        rivals=dict(count=len(rivals), clear=bool(rivals_clear), least=least, score_band_max_units=float(Bs.max()) / unit, rows=rivals,
                    form='band(S_r - S_p) <= band(S_r) + band(S_p); the ideal gap over P_ext from IDEAL\'s Taylor model'),
        decision=dict(status=status, pair_cleared=bool(margin_ext is not None and W < margin_ext), rivals_cleared=bool(rivals_clear)),
        proof=_SWITCH_DECLARATIONS,
        grade='W is a BOUND on B for the consumer chain from the cut (the stem is not in it), by the exact deviation identity at the reference; '
              'it says nothing about D, other boxes or contexts.',
        seconds=dict(total=round(perf_counter() - t0, 1), **{k_: round(v_, 1) for k_, v_ in stage.items()}), source_executions=0, original_model_queries=0)
    result['id'] = 'source-box-switch-band-' + digest({k_: v_ for k_, v_ in result.items() if k_ != 'seconds'})
    return result


def verify_box_switch_band(net, component, box, images, record):
    """Replay a box switch band: authenticate it, re-derive it and compare; a changed source, box, pair, image set,
coefficient or bound is refused."""
    need(isinstance(record, dict) and record.get('law') == BOX_SWITCH_BAND_LAW
         and record.get('id') == 'source-box-switch-band-' + digest({k: v for k, v in record.items() if k not in ('id', 'seconds')}), 'An authenticated box switch band is required')
    need(record['source'] == net.source.identity and record['component'] == component['id'], 'The band belongs to another source or cut')
    again = box_switch_band(net, component, box, images, (int(record['pair'][0]), int(record['pair'][1])), vertices=int(record['vertices']['limit']))
    for key in ('box', 'images', 'pair', 'query', 'decision', 'proof'):
        need(again[key] == record[key], 'The replay differs: ' + key)
    for key in ('ideal_ext', 'band', 'switch_term', 'vertices', 'deviation', 'frames', 'realized_frame', 'rivals'):
        need(_close(again[key], record[key]), 'The replay differs: ' + key)
    return dict(verified=True, id=record['id'], W_units=record['band']['W_units'], status=record['decision']['status'])
