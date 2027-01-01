"""Global native sigmoid outer graph from paid complete order receipts.

No native primitive/source evaluations. Exact rational endpoint stores reuse
the owned RNE-cell helper; no tanh response assumptions are imported.
"""
from fractions import Fraction as Q
from pathlib import Path
from . import native_response_order as O, exact_rounding_preimage as R
from . import exact_affine_feasibility as A
from .native_tanh32_contract import rounded_bits

LAW='native-response-order-receipt-cover/v1'
HALF=0x7f800000
INF=0x7f800000


def value(bits):return R.decoded('binary32',int(bits))['value']


def input_bits(rank):
    A.need(type(rank)is int and 0<=rank<2*HALF,'Finite ordered input rank required')
    return 0xff7fffff-rank if rank<HALF else rank-HALF


def reciprocal_after_one(bits):
    """Pure exact endpoint proof; infinity follows the declared IEEE operation."""
    A.need(type(bits)is int and 0<=bits<=INF,'Nonnegative native exp output required')
    if bits==INF:
        return dict(input_bits=bits,output_bits=0,output='0',
                    scope='positive infinity plus1; reciprocal positive infinity is positive zero',stores=[])
    e=value(bits); d_bits=rounded_bits(1+e); d=value(d_bits)
    A.need(d>=1,'Positive stored denominator required')
    g_bits=rounded_bits(1/d); g=value(g_bits)
    A.need(0<=g<=1,'Native numerical sigmoid range differs')
    stores=[dict(precursor=str(1+e),cell=R.cell('binary32',d_bits)),
            dict(precursor=str(1/d),cell=R.cell('binary32',g_bits))]
    A.need(all(R.contains(r['cell'],r['precursor']) for r in stores),'Exact endpoint store escaped its cell')
    return dict(input_bits=bits,output_bits=g_bits,output=str(g),stores=stores)


def derive(correspondence,order):
    correspondence,order=Path(correspondence),Path(order)
    contract=O.evidence(correspondence,order)
    import json
    chunks=[json.loads(s) for s in (order/'CHUNKS.jsonl').read_text().splitlines()]
    endpoints={}; cells=[]
    for row in chunks:
        lo=max(0,row['carry_in']-row['maximum_displacement']); hi=row['carry_out']
        A.need(0<=lo<=hi<=INF,'Unadmitted output order bounds')
        for bits in (lo,hi):
            if bits not in endpoints:endpoints[bits]=reciprocal_after_one(bits)
        xlo=value(input_bits(row['start'])); xhi=value(input_bits(row['stop']-1))
        low=Q(endpoints[hi]['output']); high=Q(endpoints[lo]['output'])
        A.need(low<=high,'Antitone response composition differs')
        cells.append(dict(chunk=row['chunk'],source_ranks=[row['start'],row['stop']],
            argument=[str(-xhi),str(-xlo)],exp_output_bits=[lo,hi],
            output=[str(low),str(high)],constant_numerical_response=low==high,
            incoming_maximum=row['carry_in'],outgoing_maximum=row['carry_out'],
            local_downward_displacement=row['maximum_displacement']))
    body=dict(law=LAW,parent=contract,carrier='all finite binary32 numerical inputs; both zeros retained in evidence',
        function='RN32(1 / RN32(1 + exp_native(-c)))',cells=list(reversed(cells)),
        endpoint_store_derivations=[endpoints[k] for k in sorted(endpoints)],
        exact_rne_stores=sum(len(r['stores']) for r in endpoints.values()),
        native_primitive_executions=0,source_executions=0,ideal_exp_accuracy_claim=False,
        source_assignment_or_decision_or_future_claim=False,source_attainment_of_cell_bounds_claim=False,
        scope='outer graph; constant cells exact numerically; other cells retain explicit width')
    return dict(body,id='native-receipt-cover-'+A.digest(body))


def verify(record,correspondence,order):
    A.need(record==derive(correspondence,order),'Changed receipt-derived native response cover')
    return dict(checked=True,id=record['id'],native_primitive_executions=0)


def _interval(record,lower,upper,*,arithmetic='pinned-native-binary32',observation='numerical-inclusion'):
    A.need(arithmetic=='pinned-native-binary32' and observation=='numerical-inclusion',
           'Only the pinned numerical response contract is admitted')
    A.need(record.get('law')==LAW,'Receipt-derived response cover required')
    body={k:v for k,v in record.items() if k!='id'}
    A.need(record['id']=='native-receipt-cover-'+A.digest(body),'Changed response cover')
    lo,hi=A.number(lower),A.number(upper); A.need(lo<=hi,'Reversed argument interval')
    left=R.least_native('binary32',str(lo))['candidate']
    minus_right=R.least_native('binary32',str(-hi))['candidate']
    base=dict(law=LAW+'/interval',parent=record['id'],requested=[str(lo),str(hi)],
              source_membership_claim=False,observation=observation,native_primitive_executions=0)
    if left is None or minus_right is None or Q(left['value'])>-Q(minus_right['value']):
        return dict(base,status='EMPTY',cells=[],output=None)
    l,h=Q(left['value']),-Q(minus_right['value'])
    admitted=[c for c in record['cells'] if Q(c['argument'][0])<=h and Q(c['argument'][1])>=l]
    A.need(bool(admitted),'Missing finite native cover')
    low=min(Q(c['output'][0]) for c in admitted); high=max(Q(c['output'][1]) for c in admitted)
    return dict(base,status='BOUNDED',native_extremes=[str(l),str(h)],
        cells=[c['chunk'] for c in admitted],output=[str(low),str(high)],
        constant_numerical_response=low==high,source_attainment_of_bounds_claim=False)


class Prepared:
    """Issue requests only from a cover derived from the authenticated parents."""
    def __init__(self,correspondence,order):
        self.record=derive(correspondence,order)
        self.identity=self.record['id']

    def interval(self,lower,upper,**kwargs):
        A.need(self.record['id']==self.identity,'Changed prepared response identity')
        return _interval(self.record,lower,upper,**kwargs)

    def affine(self,lower,upper):
        """Complete native affine identity with a nonzero, explicitly priced remainder."""
        lo,hi=A.number(lower),A.number(upper)
        whole=self.interval(str(lo),str(hi)); A.need(whole['status']=='BOUNDED','No admitted native argument')
        l,h=map(Q,whole['native_extremes'])
        ends=[self.interval(str(v),str(v)) for v in (l,h)]
        nominal=[sum(map(Q,r['output']),Q(0))/2 for r in ends]
        slope=(nominal[1]-nominal[0])/(h-l) if l!=h else Q(0)
        intercept=nominal[0]-slope*l; pieces=[]
        for cell in self.record['cells']:
            if cell['chunk'] not in whole['cells']:continue
            a=max(l,Q(cell['argument'][0])); b=min(h,Q(cell['argument'][1]))
            if not (a <= b):
                raise AssertionError('a <= b')
            v=(slope*a+intercept,slope*b+intercept)
            residual=[Q(cell['output'][0])-max(v),Q(cell['output'][1])-min(v)]
            pieces.append(dict(chunk=cell['chunk'],argument=[str(a),str(b)],
                               output=cell['output'],residual=list(map(str,residual))))
        low=min(Q(p['residual'][0]) for p in pieces); high=max(Q(p['residual'][1]) for p in pieces)
        shift=(low+high)/2; intercept+=shift; low-=shift; high-=shift
        return dict(law=LAW+'/affine',parent=self.identity,argument=[str(lo),str(hi)],
            native_extremes=[str(l),str(h)],slope=str(slope),intercept=str(intercept),
            residual=[str(low),str(high)],center_shift=str(shift),pieces=pieces,
            piece_residual_frame='before center_shift; add center_shift to intercept and subtract from residuals',
            identity='g_native(c)=slope*c+intercept+rho(c), SAME native c',
            exact_response_replacement=False,native_primitive_executions=0,
            source_assignment_or_decision_or_future_claim=False)
