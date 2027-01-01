"""Shared affine consequences of exact native factors, with rational exclusion.

Reuse the owned exact-affine certificate method: numerical optimization only
nominates nonnegative row weights. The checker sums the SAME source variables
and verifies exact box support. Feasible real points are not native witnesses.
Native factors remain authoritative; these consequences only accelerate search.
"""
from fractions import Fraction as Q
from collections import defaultdict

try:
    from . import native_word_feasibility as W
except ImportError:
    W = None  # type: ignore[assignment]
try:
    from .topology_recovery_graph import need, digest
except ImportError:
    need = None  # type: ignore[assignment]
    digest = None  # type: ignore[assignment]

LAW='shared-native-affine-exclusion/v1'


def nomination_model(rows, centers, radii, *, equalities=True):
    """Owned phase-I construction with explicit coordinate meaning.

    Callers provide either native VALUE coordinates or integer RANK coordinates.
    Opposite exact rows remain an equality; they never receive artificial slack.
    This prepares a numerical nomination, not an exact satisfiability claim.
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    need(set(centers)==set(radii) and all(r>=0 for r in radii.values()),
         'Complete common centers and nonnegative radii required')
    names=[n for n,r in radii.items() if r];index={n:i for i,n in enumerate(names)}
    eq=[];ub=[];position=0
    while position<len(rows):
        row=rows[position]
        if (equalities and position+1<len(rows) and not row['strict'] and not rows[position+1]['strict'] and
            row['bias']==-rows[position+1]['bias'] and
            row['coefficients']=={n:-c for n,c in rows[position+1]['coefficients'].items()}):
            eq.append(position);position+=2
        else:ub.append(position);position+=1
    paired=set(eq)|{i+1 for i in eq};ii=[];jj=[];data=[];bias=[];scales=[]
    for i,row in enumerate(rows):
        b=row['bias']+sum((c*centers[n] for n,c in row['coefficients'].items()),Q(0))
        a={n:c*radii[n] for n,c in row['coefficients'].items() if radii[n] and c}
        s=max([abs(b),*map(abs,a.values())],default=Q(0)) or Q(1);scales.append(s)
        for n,v in a.items():ii.append(i);jj.append(index[n]);data.append(-float(v/s))
        if i not in paired:ii.append(i);jj.append(len(names));data.append(1.)
        bias.append(float(b/s))
    matrix=coo_matrix((data,(ii,jj)),shape=(len(rows),len(names)+1)).tocsr()
    objective=np.zeros(len(names)+1);objective[-1]=-1
    kwargs=dict(A_ub=matrix[ub] if ub else None,b_ub=np.asarray(bias)[ub] if ub else None,
                A_eq=matrix[eq] if eq else None,b_eq=np.asarray(bias)[eq] if eq else None,
                bounds=[(-1,1)]*len(names)+([(None,None)] if ub else [(0,0)]))
    return dict(objective=objective,kwargs=kwargs,index=index,names=names,scales=scales,
                equalities=eq,inequalities=ub,matrix_nonzero=int(matrix.nnz))


def nomination_weights(result, model, denominator):
    """Lift unrestricted equality duals to the original nonnegative row pair.

    The caller MUST use check_weighted_rows on its exact original coordinates.
    Floating duals, a solver status, and the phase-I objective are not proofs.
    """
    lifted=list(zip(model['inequalities'],result.ineqlin.marginals,strict=True))
    lifted.extend((i if v<=0 else i+1,-abs(v))
                  for i,v in zip(model['equalities'],result.eqlin.marginals,strict=True))
    weights=[]
    for i,v in lifted:
        if v<0:
            q=Q(float(-v));q=q.limit_denominator(denominator) if denominator else q
            if q:weights.append([i,str(q/model['scales'][i])])
    return weights


def ranged_rows(system):
    """Pack exact equalities and pulled-back domains as hard ranged rows.

    This consumes the verified unit-replacement receipt. Two bounds on the
    SAME expression occupy one solver row. No domain constraint receives the
    phase-I artificial variable; source inequalities retain the old convention.
    """
    from .native_rank_feasibility import _equality_pairs
    rows=system['rows'];hard=set(system.get('hard_domain_rows',[]));groups={}
    for i in hard:
        origin=system['origins'][i]
        need('bound' in origin,'Hard replacement domain lacks its coordinate origin')
        groups.setdefault(origin['bound'],[]).append(i)
    paired={};consumed=set()
    for indices in groups.values():
        indices.sort();need(len(indices)<=2,'Repeated replacement domain constraint')
        if len(indices)==2:paired[indices[0]]=indices[1];consumed.add(indices[1])
    for i in _equality_pairs(rows):
        if i not in hard and i+1 not in hard:paired[i]=i+1;consumed.add(i+1)
    out=[]
    for i,r in enumerate(rows):
        if i in consumed:continue
        j=paired.get(i);upper=None
        if j is not None:
            need(r['coefficients']=={n:-c for n,c in rows[j]['coefficients'].items()},'Range bounds are different expressions')
            upper=rows[j]['bias']
        out.append(dict(coefficients=r['coefficients'],lower=-r['bias'],upper=upper,
                        lower_row=i,upper_row=j,soft=i not in hard and j is None))
    return out


def ranged_nomination_model(system):
    """Same phase-I nomination in exact common coordinates, before floating.

    The exact rows remain the verifier's input. The returned ranged matrix can
    be joined by actual column names, and consumed by the owned HiGHS runtime.
    This constructor never runs a solver or grants native/source membership.
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    ds=system['domains'];names=[n for n,(a,b) in ds.items() if a!=b];ix={n:i for i,n in enumerate(names)}
    centers={n:Q(a+b,2) for n,(a,b) in ds.items()};radii={n:Q(b-a,2) for n,(a,b) in ds.items()}
    packed=ranged_rows(system);ii=[];jj=[];data=[];lower=[];upper=[];scales=[]
    for i,row in enumerate(packed):
        offset=sum((c*centers[n] for n,c in row['coefficients'].items()),Q(0))
        lo=Q(row['lower'])-offset;hi=None if row['upper'] is None else Q(row['upper'])-offset
        cs={n:c*radii[n] for n,c in row['coefficients'].items() if radii[n]}
        scale=max([abs(lo),abs(hi) if hi is not None else Q(0),*map(abs,cs.values())]) or Q(1)
        scales.append(scale);lower.append(float(lo/scale));upper.append(np.inf if hi is None else float(hi/scale))
        for n,c in cs.items():ii.append(i);jj.append(ix[n]);data.append(float(c/scale))
        if row['soft']:ii.append(i);jj.append(len(names));data.append(-1.)
    matrix=coo_matrix((data,(ii,jj)),shape=(len(packed),len(names)+1)).tocsr()
    cost=np.zeros(len(names)+1);cost[-1]=-1
    return dict(names=names,matrix=matrix,lower=np.array(lower),upper=np.array(upper),objective=cost,
        column_lower=np.array([-1.]*len(names)+([-np.inf] if any(r['soft'] for r in packed) else [0.])),
        column_upper=np.array([1.]*len(names)+([np.inf] if any(r['soft'] for r in packed) else [0.])),
        row_origins=[(r['lower_row'],r['upper_row']) for r in packed],scales=scales,
        scope='Numerical nomination; hard equality/domain constraints, unchanged exact integer parent authoritative')


def ranged_nomination_weights(duals,model,denominator=None):
    """Lift signed ranged-row duals to nonnegative exact original-row weights."""
    need(len(duals)==len(model['row_origins']),'Complete ranged dual required')
    weights=[]
    for v,(lo,hi),scale in zip(duals,model['row_origins'],model['scales'],strict=True):
        if not v:continue
        index=lo if v>0 else hi
        need(index is not None,'Dual names an absent upper constraint')
        q=Q(float(abs(v)));q=q.limit_denominator(denominator) if denominator else q
        if q:weights.append([index,str(q/scale)])
    return weights


def retained_rank_projection(coefficients, constant, domains, keep):
    """Project an ALREADY PROVED complete integer consequence to a boundary.

    This is the owned original-guard projection at an arbitrary retained grain.
    Shared coefficients must be joined before this call. The returned affine
    guard excludes the source query only if its complete consequence and source
    applicability have independently been established. Internal box extrema
    need not be source attainable. No original or successor is constructed.
    """
    from functools import reduce
    from math import gcd
    keep=set(keep)
    need(type(constant)is int and set(coefficients)<=set(domains) and keep<=set(domains),
         'Complete integer consequence and admitted retained names required')
    need(all(type(c)is int for c in coefficients.values()) and
         all(len(d)==2 and all(type(v)is int for v in d) and d[0]<=d[1] for d in domains.values()),
         'Exact integer coefficients and finite ordered domains required')
    retained={};supported={};fixed={};bias=constant
    for n,c in coefficients.items():
        if not c:continue
        lo,hi=domains[n]
        if n not in keep:supported[n]=max(c*lo,c*hi);bias+=supported[n]
        elif lo==hi:fixed[n]=c*lo;bias+=fixed[n]
        else:retained[n]=c
    divisor=reduce(gcd,[abs(bias),*(abs(c) for c in retained.values())],0) or 1
    cs={n:c//divisor for n,c in retained.items()};b=bias//divisor
    low=b+sum(min(c*domains[n][0],c*domains[n][1]) for n,c in cs.items())
    high=b+sum(max(c*domains[n][0],c*domains[n][1]) for n,c in cs.items())
    return dict(coefficients=cs,bias=b,strict=True,accept_when='affine < 0',
        positive_divisor=divisor,raw_constant=constant,
        supported_nonoriginal_sum=sum(supported.values()),supported_nonoriginal_terms=len(supported),
        fixed_original_sum=sum(fixed.values()),fixed_original_terms=len(fixed),
        minimum=low,maximum=high,
        original_box_grade='empty-guard' if low>=0 else 'whole-box-guard' if high<0 else 'conditional-guard')


def retained_rank_projection_account(coefficients, constant, domains, keep, more, assignment):
    """Exact deficit between nested retained reads of ONE supplied record.

    The historical projection field names say 'original'; here they denote
    the explicitly supplied retained boundary. Range grades are BOX grades,
    not source-image or reachability grades. Actual source correspondence of
    the supplied record remains the caller's separately checked obligation.
    """
    keep=set(keep);more=set(more)
    need(keep<=more,'Retained interfaces must be nested')
    coarse=retained_rank_projection(coefficients,constant,domains,keep)
    fine=retained_rank_projection(coefficients,constant,domains,more)
    # Omitted fields cancel from this comparison; their ranges are required,
    # their actual values are not. This is read sufficiency, not future state.
    required={n for n,c in coefficients.items() if c and n in more}
    need(required<=set(assignment) and all(type(assignment[n])is int and
         domains[n][0]<=assignment[n]<=domains[n][1] for n in required),
         'One admitted common integer assignment required; no independent endpoints')
    def raw(g):return g['positive_divisor']*(g['bias']+sum(c*assignment[n] for n,c in g['coefficients'].items()))
    deficits={n:max(c*domains[n][0],c*domains[n][1])-c*assignment[n]
              for n,c in coefficients.items() if c and n in more-keep}
    difference=raw(coarse)-raw(fine)
    need(all(v>=0 for v in deficits.values()) and difference==sum(deficits.values()),
         'Changed shared assignment or projection expansion')
    return dict(coarse=coarse,fine=fine,coarse_raw=raw(coarse),fine_raw=raw(fine),
        removed_projection_slack=difference,deficits=deficits,identity_residual=0,
        source_consequence_verified=False,source_witness=False,future_warranty=False,
        proof=['SourceConstraintSearch.retained_read_account','SourceConstraintSearch.retained_read_difference',
               'SourceConstraintSearch.retained_read_antitone','SourceConstraintSearch.retained_read_exclusion'])


def anchored_nomination_model(matrix, lower, upper, objective, anchor, *,
                              column_lower=None, column_upper=None, max_contact=1e-7):
    """Preserve a known feasible point as zero nonnegative increments.

    SourceEquationSubstitution.anchored_predicate supplies the exact coordinate
    law. One direction is used at a bound, two in the interior. The SAME pair
    is substituted at every occurrence of a column. A zero-width direction is
    absent, not an extra freedom. All original rows and the objective remain.

    This floating nomination retains its row-formation contacts explicitly.
    The logical slack basis at zero is numerically feasible after the recorded
    outward contact correction. No native membership or exclusion follows;
    the original exact rows and source verifier remain authoritative.
    """
    import numpy as np
    from scipy.sparse import hstack
    a=matrix.tocsr();n=a.shape[1]
    lo=np.asarray(lower,dtype=float);hi=np.asarray(upper,dtype=float)
    c=np.asarray(objective,dtype=float);x=np.asarray(anchor,dtype=float)
    cl=np.full(n,-1.) if column_lower is None else np.asarray(column_lower,dtype=float)
    cu=np.full(n,1.) if column_upper is None else np.asarray(column_upper,dtype=float)
    need(lo.shape==hi.shape==(a.shape[0],) and c.shape==x.shape==cl.shape==cu.shape==(n,),
         'Complete aligned rows, columns, objective and source anchor required')
    need(np.isfinite(a.data).all() and np.isfinite(c).all() and np.isfinite(x).all() and
         np.isfinite(cl).all() and np.isfinite(cu).all() and np.all(cl<cu) and
         np.all(cl<=x) and np.all(x<=cu) and np.all(lo<=hi),
         'Anchor must lie in the unchanged finite nondegenerate column domains')
    need(np.isfinite(max_contact) and 0<=max_contact,'Invalid numerical contact admission')
    shift=np.asarray(a@x);shifted_lo=lo-shift;shifted_hi=hi-shift
    violation=max(0.,float(np.max(shifted_lo,initial=0)),float(np.max(-shifted_hi,initial=0)))
    need(violation<=max_contact,'Supplied anchor is not admitted by the numerical rows')
    sign=np.where(x<cu,1.,-1.)
    extent=np.where(sign>0,cu-x,x-cl)
    interior=np.flatnonzero((cl<x)&(x<cu))
    first=a.copy();first.data*=sign[first.indices]
    combined=hstack((first,-a[:,interior]),format='csr')
    return dict(matrix=combined,lower=np.minimum(shifted_lo,0.),upper=np.maximum(shifted_hi,0.),
        objective=np.concatenate((c*sign,-c[interior])),objective_offset=float(c@x),
        column_lower=np.zeros(n+len(interior)),column_upper=np.concatenate((extent,x[interior]-cl[interior])),
        anchor=x.copy(),first_sign=sign,interior=interior,
        row_offset=shift,lower_contact=np.maximum(shifted_lo,0.),upper_contact=np.maximum(-shifted_hi,0.),
        max_contact=violation,original_columns=n,
        scope='Feasible-origin numerical nomination. Explicit row contacts and coefficient cutoff remain; replay source claims on the original exact system.')


def anchored_nomination_decode(model,increments):
    """Restore the complete common coordinate assignment, without clipping."""
    import numpy as np
    z=np.asarray(increments,dtype=float);n=model['original_columns']
    need(z.shape==model['column_upper'].shape and np.isfinite(z).all(),
         'Complete finite anchored increments required')
    x=model['anchor']+model['first_sign']*z[:n]
    x[model['interior']]-=z[n:]
    return x


class IncrementBinding:
    """Bind owned exact increment laws; parity is a SHARED actual-word read.

    The affine tactic relaxes each unresolved parity to [0,1]. That can weaken
    exclusion, but cannot create an original witness. Equal prefix identities
    use one symbol. No numerical prefix carrier is enumerated or discarded.
    """
    def __init__(self,fmts,domains):
        self.fmts=fmts;self.domains=domains;self.definitions={};self.parities={}
        self.original_names=set(fmts);self.counts=defaultdict(int);self.splits={}

    def parity(self,prefix,exponent,known,namespace):
        if known is not None:return ({},Q(known))
        key=(prefix,exponent,namespace)
        if key in self.parities:return self.parities[key]
        name='\x00native-prefix-parity:'+digest(dict(prefix=prefix,exponent=exponent,relation=namespace))
        need(name not in self.fmts or name in self.definitions,'Reserved parity identity collision')
        self.fmts[name]=(8,23)
        self.domains[name]=(W.rounded((8,23),Q(0)),W.rounded((8,23),Q(1)))
        self.definitions[name]=dict(word=prefix,grid_exponent=exponent,private_relation=namespace,
            law='(actual numerical prefix / 2^exponent) mod 2',
            relaxed='Only [0,1] support is used; its actual integer/source definition remains required for a witness')
        result=({name:Q(1)},Q(0));self.parities[key]=result;return result

    def apply(self,step,fmt,a,ae,av,bv,output,stores,ds,relation):
        if step['kind']!='add' or fmt!=(8,23):return None
        import numpy as np
        from . import ordered_contacts as C, ordered_native_return as O
        self.counts['ordered_additions']+=1
        with np.errstate(over='ignore',invalid='ignore'):
            arrays=[tuple(np.asarray(float(x),dtype='f4') for x in row) for row in (av,bv,output)]
        if any(not np.isfinite(y) or Q(float(y))!=x for row,arr in zip((av,bv,output),arrays) for x,y in zip(row,arr)):
            self.counts['nonstored_operand']+=1;return None
        model=C.variable_grid(*arrays)
        if not bool(model['admitted']):
            self.counts['unadmitted_grid']+=1;return None
        exponent=int(model['exponent']);h=Q(2)**exponent
        low,high=(x/h for x in bv);c=low.numerator//low.denominator
        half=low==high==c+Q(1,2)
        rounded=(low+Q(1,2)).numerator//(low+Q(1,2)).denominator
        strict=rounded-Q(1,2)<low<=high<rounded+Q(1,2)
        if not half and not strict:
            self.counts['crossing_increment_cells']+=1
            # Nomination only. The existing exclusion-tree checker verifies
            # that BOTH children cover the entire current native domain.
            right=step['right'];weight=Q(1);word=right.get('variable')
            product=stores.get(word)
            if product and product['kind']=='mul':
                operands=[product['left'],product['right']]
                fixed=next((o for o in operands if 'constant' in o),None)
                varying=next((o for o in operands if 'variable' in o),None)
                if fixed is not None and varying is not None:weight=Q(fixed['constant']);word=varying['variable']
            if word in self.domains and word in ds and self.fmts.get(word)==(8,23):
                lo,hi=ds[word]
                stored_weight=W.rounded((8,23),weight)
                if lo<hi and stored_weight is not None and W.value((8,23),stored_weight)==weight:
                    atom=O.increment_cell_at(float(weight),lo,hi,exponent,(lo+hi)//2)
                    for pivot in (atom['lower']-1,atom['upper']):
                        if lo<=pivot<hi:
                            key=(word,pivot);self.splits[key]=self.splits.get(key,0)+1
            return None
        # Exact identity aliases, rather than spelling, determine shared words.
        prefix=step['left'].get('variable')
        if ae==(Q(0),Q(0)) and a[1]==0 and len(a[0])==1:
            alias,coefficient=next(iter(a[0].items()))
            if coefficient==1 and alias not in self.definitions:prefix=alias
        if prefix is None:prefix='constant:'+str(av[0])
        namespace=None if prefix in self.original_names else relation
        output_namespace=None if step['output'] in self.original_names else relation
        known=int(model['parity_lower']) if model['parity_lower']==model['parity_upper'] else None
        if half:
            parity=self.parity(prefix,exponent,known,namespace)
            increment=add(({},h*(c+c%2)),scale(parity,h*(1 if c%2==0 else -1)))
            self.parities[(step['output'],exponent,output_namespace)]=({},Q(0))
            self.counts['half_cell_increments']+=1
        else:
            increment=({},h*rounded)
            key=(prefix,exponent,namespace)
            p=({},Q(known)) if known is not None else self.parities.get(key)
            if p is not None:
                self.parities[(step['output'],exponent,output_namespace)]=p if rounded%2==0 else add(({},Q(1)),p,-1)
            self.counts['strict_cell_increments']+=1
        return add(a,increment),ae

    def receipt(self):
        return dict(law='NativeSwitchPartition.aligned_variable_increment; aligned_next_parity; increment_boundary_relation',
            counts=dict(self.counts),shared_parity_definitions=self.definitions,
            split_nominations=[dict(variable=n,pivot=p,uses=count) for (n,p),count in sorted(self.splits.items())],
            scope='Exact conditional increments on proved grids; unresolved parity support and unadmitted contacts remain outer consequences. Complete native/source membership is unchanged.')


def add(a,b,scale=Q(1)):
    c=dict(a[0])
    for n,v in b[0].items():c[n]=c.get(n,Q(0))+scale*v
    return {n:v for n,v in c.items() if v},a[1]+scale*b[1]


def scale(a,c):return {n:v*c for n,v in a[0].items() if v*c},a[1]*c
def literal(x):return ({x:Q(1)},Q(0)) if isinstance(x,str) else ({},Q(x['constant']))


def interval(x,fmts,domains):
    return tuple(W.value(fmts[x],r) for r in domains[x]) if isinstance(x,str) else (Q(x['constant']),)*2


def radius(fmt,bounds):
    # Binary spacing increases with absolute magnitude. Thus the maximum
    # half-cell radius in a numerical rank interval occurs at an endpoint.
    return max(abs(edge-W.value(fmt,r)) for r in bounds for edge in W.edges(fmt,r)[:2])


def returned(fmt,bounds):
    lo,hi=bounds;top=W.maxrank(fmt)
    a,b=W.edges(fmt,0)[0],W.edges(fmt,top)[1]
    if hi<=a or lo>=b:return None
    return (0 if lo<=a else W.rounded(fmt,lo),top if hi>=b else W.rounded(fmt,hi))


def ordered_form(f,fmts,domains,increments=None):
    """One complete ordered affine row, with every private rounding contact.

    The source row has constant coefficients. Its input words are shared with
    every other row. Contact intervals remain an explicit outer relaxation.
    """
    r=f['relation'];fmt=W.fmt_key(r['format'])
    ds={n:domains[n] for n in r['incoming']}
    forms={n:({n:Q(1)},Q(0)) for n in ds};errors={n:(Q(0),Q(0)) for n in ds}
    def operand(x):
        if 'constant' in x:
            c=Q(x['constant']);return ({},c),(Q(0),Q(0)),(c,c)
        n=x['variable'];return forms[n],errors[n],tuple(W.value(fmt,t) for t in ds[n])
    stores={s['output']:s for s in r['stores']}
    for step in r['stores']:
        a,ae,av=operand(step['left']);b,be,bv=operand(step['right']);k=step['kind']
        if k=='add':
            form=add(a,b);err=(ae[0]+be[0],ae[1]+be[1]);bounds=(av[0]+bv[0],av[1]+bv[1])
        else:
            need(k in ('mul','div'),'Unexpected ordered store')
            if k=='div':
                need(bv[0]==bv[1] and bv[0]>0,'Owned ordered division requires its constant positive divisor')
                c=1/bv[0];base,basee,basev=a,ae,av
            elif av[0]==av[1]:c=av[0];base,basee,basev=b,be,bv
            elif bv[0]==bv[1]:c=bv[0];base,basee,basev=a,ae,av
            else:raise ValueError('Ordered affine component contains a varying product')
            form=scale(base,c);err=tuple(sorted(v*c for v in basee));bounds=tuple(sorted(v*c for v in basev))
        name=step['output'];d=returned(fmt,bounds)
        if d is None:return None
        if name in domains:d=(max(d[0],domains[name][0]),min(d[1],domains[name][1]))
        if d[0]>d[1]:return None
        ds[name]=d
        # A requested singleton RETURN must still constrain its varying
        # precursor. Only an already fixed precursor can be folded away.
        if bounds[0]==bounds[1]:
            forms[name]=({},W.value(fmt,d[0]));errors[name]=(Q(0),Q(0))
        else:
            # RNE is the identity on an already stored finite word of the
            # same format. These equalities retain the original store clock.
            identity=(k=='add' and (av==(Q(0),Q(0)) or bv==(Q(0),Q(0))) or
                      k=='mul' and (av in ((Q(1),Q(1)),(Q(-1),Q(-1))) or bv in ((Q(1),Q(1)),(Q(-1),Q(-1)))) or
                      k=='div' and bv in ((Q(1),Q(1)),(Q(-1),Q(-1))))
            if increments is not None and identity:
                forms[name]=form;errors[name]=err;increments.counts['exact_word_identity']+=1;continue
            exact=None if increments is None else increments.apply(step,fmt,a,ae,av,bv,
                tuple(W.value(fmt,t) for t in d),stores,ds,r['id'])
            if exact is not None:
                forms[name],errors[name]=exact;continue
            e=radius(fmt,d);forms[name]=form;errors[name]=(err[0]-e,err[1]+e)
    return forms[r['output']],errors[r['output']]


def envelopes(problem,fmts,domains,increments=None,*,native=None,component_accounts=None):
    """Rows imply >=0 (or >0), valid for every exact factor assignment."""
    result=[]
    def emit(a,origin,strict=False):
        result.append(dict(coefficients=a[0],bias=a[1],strict=strict,origin=origin))
    def equality(a,origin):emit(a,origin);emit(scale(a,-1),origin)
    for i,f in enumerate(problem['factors']):
        k=f['kind'];tag=dict(factor=i,kind=k)
        if k=='conditional_read':
            cells=W.conditional_cells(f,fmts,domains)
            if not cells:emit(({},Q(-1)),tag)
            else:
                for row in W.conditional_bounds(f,cells):
                    emit(({n:Q(c) for n,c in row['coefficients'].items() if Q(c)},Q(row['constant'])),tag)
            continue
        if k=='linear':
            emit(({n:Q(c) for n,c in f['coefficients'].items() if Q(c)},Q(f['constant'])),tag,f['strict']);continue
        if k=='source' and problem.get('binding',{}).get('component_relations'):
            from . import native_component_relaxation as C
            rows,account=C.consequences(f,fmts,domains,native,increments=increments is not None)
            result.extend(rows)
            if component_accounts is not None:component_accounts.append(account)
            continue
        if k in ('native_call','source','native_path','ordered_path'):
            # Its carried interval image already participates in contraction.
            # No new affine graph or ideal-exp correspondence is invented.
            continue
        if k=='ordered':
            answer=ordered_form(f,fmts,domains,increments)
            if answer is None:
                emit(({},Q(-1)),tag);continue
            a,(lo,hi)=answer;y=literal(f['relation']['output']);difference=add(y,a,-1)
            emit(add(difference,({},-lo)),tag);emit(add(scale(difference,-1),({},hi)),tag);continue
        y=f['output'];args=f['inputs'];yf=literal(y);a=literal(args[0]);av=interval(args[0],fmts,domains)
        if k=='equal':equality(add(yf,a,-1),tag);continue
        if k=='relu':
            if av[0]>=0:equality(add(yf,a,-1),tag)
            elif av[1]<=0:equality(yf,tag)
            else:
                emit(yf,tag);emit(add(yf,a,-1),tag)
                slope=av[1]/(av[1]-av[0])
                emit(add(add(scale(a,slope),({},-slope*av[0])),yf,-1),tag)
            continue
        e=radius(fmts[y],domains[y])
        if k=='neg':base=scale(a,-1)
        elif k=='add':base=add(a,literal(args[1]))
        else:
            b=literal(args[1]);bv=interval(args[1],fmts,domains)
            if k=='mul' and (av[0]==av[1] or bv[0]==bv[1]):
                base=scale(b,av[0]) if av[0]==av[1] else scale(a,bv[0])
            elif k=='div' and bv[0]==bv[1] and bv[0]!=0:base=scale(a,1/bv[0])
            else:
                # McCormick's four rectangle facets preserve the same factors.
                # Division uses a=b*y+error, |error|<=|b|*rounding_radius(y).
                if k=='div':
                    target=a;a,b=yf,b;av,bv=interval(y,fmts,domains),bv;e*=max(map(abs,bv))
                else:target=yf
                for xa,xb,lower in ((av[0],bv[0],True),(av[1],bv[1],True),
                                     (av[1],bv[0],False),(av[0],bv[1],False)):
                    plane=add(add(scale(a,xb),scale(b,xa)),({},-xa*xb))
                    diff=add(target,plane,-1) if lower else add(plane,target,-1)
                    emit(add(diff,({},e)),tag)
                continue
        diff=add(yf,base,-1)
        emit(add(diff,({},e)),tag);emit(add(scale(diff,-1),({},e)),tag)
    return result


def check_weights(rows,fmts,domains,weights):
    """Independent rational replay; no LP/library solver is called here."""
    return check_weighted_rows(rows,weights,lambda n:(W.value(fmts[n],r) for r in domains[n]))


def check_weighted_rows(rows,weights,interval):
    """Shared rational obstruction, with explicit numerical or integer domains."""
    coefficients=defaultdict(Q);constant=Q(0);strict=False;seen=set()
    for index,value in weights:
        need(type(index)is int and 0<=index<len(rows) and index not in seen,'Invalid repeated obstruction row')
        seen.add(index);q=Q(value);need(q>0,'Positive exact obstruction weight required')
        row=rows[index];constant+=q*row['bias'];strict|=row['strict']
        for n,c in row['coefficients'].items():coefficients[n]+=q*c
    need(seen,'Empty obstruction')
    upper=constant+sum((max(c*r for r in interval(n)) for n,c in coefficients.items()),Q(0))
    need(upper<0 or upper==0 and strict,'Shared affine combination does not exclude the native box')
    return dict(upper=str(upper),strict=strict,rows=len(seen),
                surviving_coefficients={n:str(v) for n,v in coefficients.items() if v})


def propose(problem,fmts,domains,*,row_budget=10000,native_increments=False,native=None):
    """Propose a small rational obstruction; anything else stays unresolved."""
    import numpy as np
    try:
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
    except ImportError:
        return dict(status='unresolved',reason='Optional SciPy nomination unavailable; exact native search and certificate replay remain usable')
    original_names=set(domains);fmts=dict(fmts);domains=dict(domains)
    increments=IncrementBinding(fmts,domains) if native_increments else None
    accounts=[]
    rows=envelopes(problem,fmts,domains,increments,native=native,component_accounts=accounts)
    if problem.get('binding',{}).get('component_relations'):row_budget=max(row_budget,250000)
    if len(rows)>row_budget:return dict(status='unresolved',reason='affine row budget',rows=len(rows))
    centers={n:sum((W.value(fmts[n],r) for r in d),Q(0))/2 for n,d in domains.items()}
    radii={n:(W.value(fmts[n],d[1])-W.value(fmts[n],d[0]))/2 for n,d in domains.items()}
    collective=bool(problem.get('binding',{}).get('component_relations'))
    model=nomination_model(rows,centers,radii,equalities=collective);index=model['index']
    method='highs-ipm' if collective else 'highs'
    seconds=180.0 if collective else 30.0
    result=linprog(model['objective'],**model['kwargs'],method=method,options={'time_limit':seconds})
    detail=dict(status='unresolved',rows=len(rows),variables=len(model['names']),nomination_status=int(result.status),native_increments=native_increments)
    if collective:detail.update(exact_equality_pairs=len(model['equalities']),nomination_message=result.message,nomination_method=method,
        nomination_seconds_limit=seconds,matrix_nonzero=model['matrix_nonzero'],nomination_iterations=result.nit)
    if accounts:detail['component_relations']=accounts
    if increments is not None:detail['increment_binding']=increments.receipt()
    if not result.success:return detail|dict(reason='Numerical nomination returned no optimal candidate')
    detail['relaxed_slack']=float(result.x[-1])
    for denominator in (10**12,None):
        weights=nomination_weights(result,model,denominator)
        try:check=check_weights(rows,fmts,domains,weights)
        except (ValueError,AssertionError):continue
        return detail|dict(status='excluded',law=LAW,weights=weights,check=check)
    candidate={}
    for n,d in domains.items():
        if n not in original_names:continue
        x=centers[n]+(radii[n]*Q(float(result.x[index[n]])) if n in index else 0)
        x=max(W.value(fmts[n],d[0]),min(W.value(fmts[n],d[1]),x))
        candidate[n]=max(d[0],min(d[1],W.rounded(fmts[n],x)))
    return detail|dict(reason='No exact contradictory combination recovered; real feasibility is not source feasibility',
                       native_nominee=candidate,nominee_contract='Rounded and domain-clipped LP proposal. Check EVERY exact native factor before any witness claim.')


def verify(problem,fmts,domains,certificate,*,native=None):
    need(certificate.get('status')=='excluded','An exclusion leaf requires a complete exclusion certificate')
    from . import native_boundary_cuts as C
    if certificate.get('law')==C.LAW:return C.verify(problem,fmts,domains,certificate,native=native)
    need(certificate.get('law')==LAW and certificate.get('status')=='excluded','Wrong affine obstruction law')
    fmts=dict(fmts);domains=dict(domains)
    increments=IncrementBinding(fmts,domains) if certificate.get('native_increments',False) else None
    accounts=[]
    rows=envelopes(problem,fmts,domains,increments,native=native,component_accounts=accounts)
    need(accounts==certificate.get('component_relations',[]),'Changed complete component consequence binding')
    if increments is not None:need(increments.receipt()==certificate.get('increment_binding'),'Changed joint native increment binding')
    check=check_weights(rows,fmts,domains,certificate['weights'])
    need(check==certificate['check'],'Changed exact affine obstruction account')
    return check
