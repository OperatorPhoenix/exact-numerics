"""Owned J1-J6 sparse rows, including coefficient aggregation allowances.

Rows body lifted unchanged from the completed 5dad06d1e3418 source assembly.
These limits bound representation size, not a proof of scientific feasibility.
"""
import numpy as np
try:
    from scipy import sparse
except ImportError:
    sparse = None  # type: ignore[assignment]
LIMITS=dict(variables=1500000, range_rows=3000000, nonzeros=30000000)

class Rows:
    def __init__(self):
        self.nv=self.nr=self.nz=0
        self.vl=[];self.vu=[];self.rl=[];self.ru=[]
        self.rr=[];self.cc=[];self.dd=[];self.tags=[];self.variables=[]

    def variable(self,lo,hi,tag):
        lo,hi=np.broadcast_arrays(np.asarray(lo,'d'),np.asarray(hi,'d'))
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()):
            raise AssertionError(tag)
        n=lo.size
        if not (self.nv + n <= LIMITS['variables']):
            raise AssertionError('Declared variable limit')
        ids=np.arange(self.nv,self.nv+n,dtype=np.int32).reshape(lo.shape)
        self.variables.append(dict(tag=tag,start=self.nv,size=n,shape=list(lo.shape)))
        self.nv+=n;self.vl.append(lo.reshape(-1).copy());self.vu.append(hi.reshape(-1).copy())
        return ids

    def add(self,n,terms,lo,hi,tag):
        if not (self.nr + n <= LIMITS['range_rows']):
            raise AssertionError('Declared range-row limit')
        lower=np.broadcast_to(np.asarray(lo,'d'),(n,)).copy();upper=np.broadcast_to(np.asarray(hi,'d'),(n,)).copy()
        if not (not np.isnan(lower).any() and (not np.isnan(upper).any()) and (lower <= upper).all()):
            raise AssertionError(tag)
        start=self.nr;self.nr+=n;self.rl.append(lower);self.ru.append(upper)
        self.tags.append(dict(tag=tag,start=start,size=n))
        for rr,cc,value in terms:
            rr,cc,value=np.broadcast_arrays(np.asarray(rr,np.int32),np.asarray(cc,np.int32),np.asarray(value,'d'))
            rr=rr.reshape(-1);cc=cc.reshape(-1);value=value.reshape(-1)
            if not (np.isfinite(value).all() and (rr >= 0).all() and (rr < n).all()):
                raise AssertionError('np.isfinite(value).all() and (rr >= 0).all() and (rr < n).all()')
            if not ((cc >= 0).all() and (cc < self.nv).all()):
                raise AssertionError('(cc >= 0).all() and (cc < self.nv).all()')
            keep=value!=0;rr=rr[keep];cc=cc[keep];value=value[keep]
            if not (self.nz + len(value) <= LIMITS['nonzeros']):
                raise AssertionError('Declared unaggregated nonzero limit')
            if len(value):
                self.rr.append(rr+start);self.cc.append(cc);self.dd.append(value);self.nz+=len(value)

    def finish(self):
        rr=np.concatenate(self.rr);cc=np.concatenate(self.cc);data=np.concatenate(self.dd)
        shape=(self.nr,self.nv)
        matrix=sparse.coo_matrix((data,(rr,cc)),shape=shape).tocsr()
        counts=sparse.coo_matrix((np.ones(len(data),np.int32),(rr,cc)),shape=shape).tocsr()
        absolute=sparse.coo_matrix((np.abs(data),(rr,cc)),shape=shape).tocsr()
        if not (np.array_equal(matrix.indptr, counts.indptr) and np.array_equal(matrix.indices, counts.indices)):
            raise AssertionError('np.array_equal(matrix.indptr, counts.indptr) and np.array_equal(matrix.indices, counts.indices)')
        if not (np.array_equal(matrix.indptr, absolute.indptr) and np.array_equal(matrix.indices, absolute.indices)):
            raise AssertionError('np.array_equal(matrix.indptr, absolute.indptr) and np.array_equal(matrix.indices, absolute.indices)')
        vl,vu=np.concatenate(self.vl),np.concatenate(self.vu);radius=np.maximum(abs(vl),abs(vu))
        # Each raw triplet is an exact stored dyadic. CSR sums duplicate columns.
        # Bound that summation discrepancy explicitly before admitting the row.
        k=counts.data.astype('d');gamma=2*k*2.0**-53
        if not ((gamma < 0.5).all()):
            raise AssertionError('(gamma < 0.5).all()')
        error=np.where(k>1,np.nextafter(gamma*np.nextafter(absolute.data,np.inf)/(1-gamma)+k*np.nextafter(0.,1.),np.inf),0.)
        products=np.nextafter(error*radius[matrix.indices],np.inf);products[error==0]=0
        padded=np.r_[products,0.];sums=np.add.reduceat(padded,matrix.indptr[:-1])
        nnz=np.diff(matrix.indptr);sums[nnz==0]=0
        row_error=np.nextafter(sums/(1-2*np.maximum(nnz,1)*2.0**-53),np.inf)
        row_error[sums==0]=0
        lower,upper=np.concatenate(self.rl),np.concatenate(self.ru)
        lower=np.where(row_error==0,lower,np.nextafter(lower-row_error,-np.inf))
        upper=np.where(row_error==0,upper,np.nextafter(upper+row_error,np.inf))
        if not (np.isfinite(matrix.data).all() and (not np.isnan(lower).any()) and (not np.isnan(upper).any())):
            raise AssertionError('np.isfinite(matrix.data).all() and (not np.isnan(lower).any()) and (not np.isnan(upper).any())')
        return matrix,lower,upper,vl,vu,row_error
