"""Exact native inverse intervals for a single-occurrence ordered aggregation.

Each chain is RN(...RN(prefix + RN(weight*u)) + suffix[0])...).
The common original u is a finite binary32 numerical value. Its sign of zero
is quotiented only numerically. No independent-error or opaque-dot premise.
"""
from functools import lru_cache
from fractions import Fraction as Q
from hashlib import sha256

import numpy as np

from . import exact_rounding_preimage as R
from . import exact_affine_feasibility as A

LAW='native-single-occurrence-ordered-fiber/v1'
M=0x7f7fffff
COUNT=2*M+1


def values(ranks):
    r=np.asarray(ranks,dtype=np.int64)
    A.need(np.all((0<=r)&(r<COUNT)),'Finite native numerical ranks required')
    bits=np.where(r<M,(1<<31)|(M-r),r-M).astype(np.uint32)
    return bits.view(np.float32)


def rank(value):
    x=np.asarray(value)
    A.need(x.dtype==np.float32 and x.ndim==0 and np.isfinite(x),'Literal finite binary32 scalar required')
    b=int(x.view(np.uint32));mag=b&0x7fffffff
    return M-mag if b>>31 else M+mag


def _bits(a):
    x=np.asarray(a)
    A.need(x.dtype==np.float32 and np.isfinite(x).all(),'Complete finite binary32 operands required')
    return x.view(np.uint32).tolist()


def bind(weights,prefixes,suffixes,targets):
    n=len(weights)
    A.need(n and np.shape(weights)==np.shape(prefixes)==np.shape(targets)==(n,) and len(suffixes)==n,
           'Complete equally sized ordered chains required')
    A.need(all(np.asarray(s).ndim==1 for s in suffixes),'Ordered one-dimensional suffixes required')
    result=dict(law=LAW,format='binary32',weights=_bits(weights),prefixes=_bits(prefixes),
                suffixes=[_bits(s) for s in suffixes],targets=_bits(targets),
                numerical_zero_quotient=True,rounding='each product and each ordered addition separately RNE')
    result['id']='ordered-native-chains-'+A.digest(result)
    return result


class Batch:
    def __init__(self,record):
        A.need(type(record)is dict and record.get('law')==LAW and record.get('format')=='binary32',
               'Admitted complete binary32 ordered chains required')
        A.need(np.__version__=='2.4.0','Pinned native NumPy2.4.0 required')
        def array(bits):
            A.need(type(bits)is list and all(type(b)is int and 0<=b<2**32 for b in bits),'Literal binary32 bit payload required')
            return np.asarray(bits,np.uint32).view(np.float32)
        self.weights=array(record['weights']);self.prefixes=array(record['prefixes'])
        self.suffixes=[array(s) for s in record['suffixes']];self.targets=array(record['targets'])
        A.need(record==bind(self.weights,self.prefixes,self.suffixes,self.targets),'Changed ordered chain, arithmetic or identity')
        self.record=record;self.n=len(self.weights)
        self.directions=np.where(self.weights<0,-1,1)
        self.columns=[]
        for i in range(max(map(len,self.suffixes),default=0)):
            indices=np.asarray([j for j,s in enumerate(self.suffixes) if i<len(s)],np.int64)
            self.columns.append((indices,np.asarray([self.suffixes[j][i] for j in indices],np.float32)))
        self.calls=0;self.scalar_operations=0

    def evaluate(self,ranks,*,tape=False):
        x=values(ranks);A.need(x.shape==(self.n,),'One admitted candidate per complete chain required')
        with np.errstate(over='ignore',invalid='raise'):
            product=np.multiply(self.weights,x,dtype=np.float32)
            y=np.add(self.prefixes,product,dtype=np.float32)
            states=[product.copy(),y.copy()] if tape else None
            for indices,term in self.columns:
                y[indices]=np.add(y[indices],term,dtype=np.float32)
                if tape:states.append(y.copy())
        A.need(not np.isnan(y).any(),'NaN is outside the admitted ordered-chain semantics')
        self.calls+=1;self.scalar_operations+=2*self.n+sum(map(len,self.suffixes))
        return (y,states) if tape else y

    def search(self,strict):
        lo=np.zeros(self.n,np.int64);hi=np.full(self.n,COUNT,np.int64);receipt=[]
        while np.any(lo<hi):
            active=lo<hi;middle=(lo+hi)//2
            candidates=np.minimum(middle,COUNT-1);y=self.evaluate(candidates)
            inc=self.directions>0
            accepted=np.where(inc,y>self.targets if strict else y>=self.targets,
                                  y<self.targets if strict else y<=self.targets)
            receipt.append(dict(ranks=middle.tolist(),active=active.tolist(),meets_threshold=accepted.tolist()))
            hi=np.where(active&accepted,middle,hi);lo=np.where(active&~accepted,middle+1,lo)
        return lo,receipt


@lru_cache(maxsize=32768)
def _number(bits):
    return R.decoded('binary32',bits)['value']


@lru_cache(maxsize=32768)
def _bounds(bits):
    c=R.cell('binary32',bits)
    return Q(c['lower']),Q(c['upper']),c['lower_closed'],c['upper_closed']


def _contact(left,right,result,kind):
    """Independent rational check of a literal native multiplication/addition."""
    lb,rb,yb=(int(np.asarray(v,np.float32).view(np.uint32)) for v in (left,right,result))
    if not np.isfinite(left) or not np.isfinite(right):
        A.need(kind=='add' and np.isinf(left) and np.isfinite(right) and yb==lb,
               'Only absorbing overflow plus a finite suffix is admitted')
        return
    z=_number(lb)*_number(rb) if kind=='multiply' else _number(lb)+_number(rb)
    if np.isinf(result):
        domain=R.finite_domain('binary32')
        A.need(z>=Q(domain['upper']) if result>0 else z<=Q(domain['lower']),
               'Native overflow lies inside the finite rounding domain')
    else:
        lo,hi,lc,hc=_bounds(yb)
        A.need((z>lo or z==lo and lc) and (z<hi or z==hi and hc),
               'Native ordered operation violates its exact rounding cell')


def boundary_audit(batch,ranks):
    x=values(ranks);y,states=batch.evaluate(ranks,tape=True)
    contacts=0;digest=sha256();digest.update(x.tobytes())
    for j in range(batch.n):
        _contact(batch.weights[j],x[j],states[0][j],'multiply')
        # Prefix is finite; put the possible absorbing product first.
        _contact(states[0][j],batch.prefixes[j],states[1][j],'add');contacts+=2
    previous=states[1]
    for i,(indices,terms) in enumerate(batch.columns):
        current=states[i+2]
        for j,t in zip(indices,terms):_contact(previous[j],t,current[j],'add');contacts+=1
        previous=current
    for state in states:digest.update(state.tobytes())
    return dict(ranks=list(map(int,ranks)),outputs=y.view(np.uint32).tolist(),
                literal_trace_sha256=digest.hexdigest(),exact_native_contacts=contacts,
                infinite_search_outputs=int(np.isinf(y).sum()))


def _extrema(batch,lower,upper,*,audit):
    A.need(np.all((0<=lower)&(lower<=upper)&(upper<=COUNT)),'Ordered native inverse interval required')
    records={};nonempty=lower<upper;inc=batch.directions>0
    for label,ranks,mask in [('first',np.minimum(lower,COUNT-1),nonempty),
                             ('last',np.maximum(upper-1,0),nonempty),
                             ('below',np.maximum(lower-1,0),lower>0),
                             ('above',np.minimum(upper,COUNT-1),upper<COUNT)]:
        y=batch.evaluate(ranks)
        if label in ('first','last'):valid=y==batch.targets
        elif label=='below':valid=np.where(inc,y<batch.targets,y>batch.targets)
        else:valid=np.where(inc,y>batch.targets,y<batch.targets)
        A.need(np.all(valid|~mask),'Inverse extremum or immediate outside condition failed: '+label)
        records[label]=boundary_audit(batch,ranks) if audit else dict(ranks=ranks.tolist(),outputs=y.view(np.uint32).tolist())
        records[label]['required']=mask.tolist()
    # For empty inverse intervals, below/above establish that the monotone map
    # skips the target. At a carrier end, the single remaining side suffices.
    return records


def derive(chains,*,audit=True):
    A.need(type(audit)is bool,'Explicit arithmetic audit selection required')
    b=Batch(chains);lower,lsearch=b.search(False);upper,usearch=b.search(True)
    extrema=_extrema(b,lower,upper,audit=audit)
    lo,hi=int(lower.max()),int(upper.min());common=lo<hi
    result=dict(law=LAW+'/family',chains=chains,lower_ranks=lower.tolist(),upper_ranks_exclusive=upper.tolist(),
        search=dict(first=lsearch,after_last=usearch),extrema=extrema,
        shared_original=True,independent_chain_inputs_allowed=False,
        common=dict(status='FEASIBLE' if common else 'EMPTY',lower_rank=lo,upper_rank_exclusive=hi,
                    numerical_count=max(hi-lo,0),first=R.finite_rank('binary32',lo) if common else None,
                    last=R.finite_rank('binary32',hi-1) if common else None),
        monotonicity='single rounded product in u; fixed native prefix and ordered finite suffix; sign determined by the actual weight',
        arithmetic_audited=audit,proof_scope='maximal finite numerical original interval preserving every supplied complete ordered chain',
        original_source_binding_required=True,signed_zero_bit_preservation=False,actual_future_guarantee=False,
        cost=dict(chain_evaluation_batches=b.calls,scalar_native_operations=b.scalar_operations,original_model_queries=0))
    result['id']='native-ordered-original-fiber-'+A.digest(result);return result


def verify(record,*,audit=True):
    A.need(type(record)is dict and record.get('law')==LAW+'/family','Complete ordered original fiber required')
    A.need(record['id']=='native-ordered-original-fiber-'+A.digest({k:v for k,v in record.items() if k!='id'}),
           'Changed inverse-family receipt')
    A.need(record['shared_original'] and not record['independent_chain_inputs_allowed'] and
           not record['signed_zero_bit_preservation'] and not record['actual_future_guarantee'] and
           record['original_source_binding_required'],'Changed original, numerical or future contract')
    b=Batch(record['chains']);lower=np.asarray(record['lower_ranks'],np.int64);upper=np.asarray(record['upper_ranks_exclusive'],np.int64)
    A.need(lower.shape==upper.shape==(b.n,),'Complete per-chain inverse intervals required')
    extrema=_extrema(b,lower,upper,audit=audit)
    if record['arithmetic_audited']==audit:A.need(extrema==record['extrema'],'Changed inverse-boundary arithmetic')
    else:
        for k,v in extrema.items():
            A.need(all(record['extrema'][k][field]==v[field] for field in ('ranks','outputs','required')),'Changed inverse-boundary values')
    lo,hi=int(lower.max()),int(upper.min());common=lo<hi
    expected=dict(status='FEASIBLE' if common else 'EMPTY',lower_rank=lo,upper_rank_exclusive=hi,numerical_count=max(hi-lo,0),
        first=R.finite_rank('binary32',lo) if common else None,last=R.finite_rank('binary32',hi-1) if common else None)
    A.need(record['common']==expected,'Changed shared-original intersection')
    return dict(verified=True,arithmetic_audited=audit,chains=b.n,common=expected,
                scalar_native_operations=b.scalar_operations,original_model_queries=0)
