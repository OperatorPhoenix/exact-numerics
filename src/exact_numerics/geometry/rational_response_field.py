"""RF: a shared-source rational response field and uniform consumer guards.

Rational algebra is exact; Bernstein and native-contact enclosures retain their
widths. Conditional expansion does not admit arbitrary boundary packets as source.
"""
from bisect import bisect_right
from fractions import Fraction as Q
from .signed_hinge_allocation import need
from ..construct import rational_enclosure as E
try:
    from ..construct import shared_kernel_direction as B
except ImportError:
    B = None  # type: ignore[assignment]

I=E.Interval
ZERO=I.point(0)
LAW='common-source-rational-response-field/v1'


def polynomial(rows):
    need(all(all(v=='t' for v in m) for m,c in rows),'One kernel chart variable required')
    n=max((len(m) for m,c in rows),default=0);p=[ZERO]*(n+1)
    for m,c in rows:p[len(m)]+=I.point(Q(c))
    return tuple(p)


def scalar_polynomial(rows,t):
    return sum((Q(c)*t**len(m) for m,c in rows),Q(0))


def compose(p,affine):
    out=(ZERO,)
    for c in reversed(p):out=B.poly_add(B.poly_product(out,affine),(c,))
    while len(out)>1 and out[-1]==ZERO:out=out[:-1]
    return out


def bernstein(p,degree=6):
    need(len(p)<=degree+1,'Unadmitted polynomial degree')
    _,record=B.poly_range(tuple(p)+(ZERO,)*(degree+1-len(p)))
    return tuple(I(*map(Q,r)) for r in record['bernstein_coefficients'])


def curve(cell,z):
    lo,hi=map(Q,cell['z']);need(lo<=z<=hi and lo<hi,'Outside admitted rational kernel argument')
    t=(2*z-lo-hi)/(hi-lo)
    n=scalar_polynomial(cell['curve_numerator'],t);d=scalar_polynomial(cell['curve_denominator'],t)
    need(d>0,'Positive denominator premise failed')
    return n,d


def curve_lipschitz(cell):
    n,d=polynomial(cell['curve_numerator']),polynomial(cell['curve_denominator'])
    numerator=B.poly_add(B.poly_product(B.poly_derivative(n),d),B.poly_product(n,B.poly_derivative(d)),-1)
    nb,nproof=B.poly_range(numerator);db,dproof=B.poly_range(d)
    lo,hi=map(Q,cell['z']);radius=(hi-lo)/2
    need(db.lower>0 and radius>0,'Positive curve denominator and chart extent required')
    upper=E.ceil_grid(max(abs(nb.lower),abs(nb.upper))/(db.lower**2*radius))
    return upper,dict(complete_derivative_numerator=nproof,positive_denominator=dproof,
        normalized_argument_radius=str(radius),lipschitz_upper=str(upper),
        native_graph_derivative=False,attained_extremum=False)


class Field:
    def __init__(self,skip,proposal,control,kernels,radii,contacts):
        self.source,self.parameter=skip.source,skip.parameter
        for bank in (proposal,control):bank.check(self.source,self.parameter)
        need((kernels['source'],kernels['parameter'])==(self.source,self.parameter),'Changed kernel source assignment')
        self.skip,self.proposal,self.control=skip,proposal,control
        domain=(skip.functions[0].lower,skip.functions[0].upper)
        need(all((bank.functions[0].lower,bank.functions[0].upper)==domain for bank in (proposal,control)),
             'Different original domains in the connected field')
        self.rows=kernels['controls'];self.channels=len(self.rows);self.size=len(skip.functions)
        need(self.channels>0 and self.size%self.channels==0,'Incomplete channel/spatial field')
        self.extent=self.size//self.channels
        need(len(proposal.functions)==self.size and len(control.functions)==2*self.channels,'Incomplete shared field/control extent')
        need(all(r['channel']==i and r['status']=='SOURCE_ADMITTED_RATIONAL_CURVE' for i,r in enumerate(self.rows)),
             'Complete ordered kernel admission required')
        self.radii={k:tuple(map(Q,v)) for k,v in radii.items()}
        self.contacts={k:tuple(map(Q,v)) for k,v in contacts.items()}
        for key,count in [('skip',self.size),('proposal',self.size),('control',2*self.channels)]:
            need(len(self.radii[key])==count and min(self.radii[key])>=0,'Incomplete native source radius')
        for key in ('product','offset_add','skip_add'):
            need(len(self.contacts[key])==self.size and min(self.contacts[key])>=0,'Incomplete ordered native contact')
        self.starts={id(f):tuple(s[0] for s in f.segments) for bank in (skip,proposal,control) for f in bank.functions}
        self.knots=tuple(sorted({v for bank in (skip,proposal,control) for f in bank.functions for row in f.segments for v in row[:2]}))
        self.curve_bounds=[];self.gain_error=[];self.gain_max=[]
        bounds=control.bounds()
        for j,row in enumerate(self.rows):
            cell=row['cell'];lo,hi=map(Q,cell['z']);rc=self.radii['control'][j]
            need(lo<=bounds[j][0]-rc and bounds[j][1]+rc<=hi,'Unproved complete source argument inclusion')
            lip,proof=curve_lipschitz(cell);epsilon=Q(cell['native_curve_discrepancy'])
            need(epsilon>=0,'Negative native correspondence width')
            self.curve_bounds.append(proof);self.gain_error.append(E.ceil_grid(lip*rc+epsilon))
            gain=next(r['value'] for r in cell['operations'] if r['operation']=='reciprocal')
            self.gain_max.append(min(Q(1),Q(gain[1])))
            need(self.gain_max[-1]>=0,'Inconsistent inherited gain range')

    def check(self,source,parameter):
        need((source,parameter)==(self.source,self.parameter),'Changed source or original assignment')

    def coefficients(self,f,lo,hi):
        mid=(lo+hi)/2;half=(hi-lo)/2;k=bisect_right(self.starts[id(f)],mid)-1
        a,b,m,c=f.segments[k];need(a<=lo<hi<=b,'Interval crosses an unretained source profile event')
        return m*mid+c,m*half

    def interval(self,lo,hi):
        lo,hi=Q(lo),Q(hi);need(self.knots[0]<=lo<hi<=self.knots[-1],'Original interval outside admitted family')
        groups=[];guards=[]
        for j,row in enumerate(self.rows):
            cell=row['cell'];zl,zu=map(Q,cell['z']);zm=(zl+zu)/2;zr=(zu-zl)/2
            c0,c1=self.coefficients(self.control.functions[j],lo,hi)
            b0,b1=self.coefficients(self.control.functions[j+self.channels],lo,hi)
            ca=(I.outward((c0-zm)/zr,(c0-zm)/zr),I.outward(c1/zr,c1/zr))
            bb=(I.outward(b0,b0),I.outward(b1,b1))
            n=compose(polynomial(cell['curve_numerator']),ca);d=compose(polynomial(cell['curve_denominator']),ca)
            db,dproof=B.poly_range(d);need(db.lower>0,'Unproved comparison denominator positivity')
            basis={key:bernstein(p) for key,p in dict(D=d,uD=(ZERO,)+d,BD=B.poly_product(bb,d),N=n,uN=(ZERO,)+n).items()}
            group=dict(channel=j,bases={k:[v.record() for v in vs] for k,vs in basis.items()},
                denominator=dproof,comparison_argument=[str(c0),str(c1)],offset=[str(b0),str(b1)],
                gain_error=str(self.gain_error[j]),gain_magnitude=str(self.gain_max[j]),all_source_relations_required=True)
            groups.append(group)
            for s in range(self.extent):
                i=j*self.extent+s
                x0,x1=self.coefficients(self.skip.functions[i],lo,hi)
                p0,p1=self.coefficients(self.proposal.functions[i],lo,hi)
                error=E.ceil_grid(self.radii['skip'][i]+self.radii['control'][j+self.channels]
                    +self.gain_max[j]*self.radii['proposal'][i]+(abs(p0)+abs(p1))*self.gain_error[j]
                    +sum(self.contacts[k][i] for k in ('product','offset_add','skip_add')))
                coefficients=[x0*basis['D'][k]+x1*basis['uD'][k]+basis['BD'][k]
                    +p0*basis['N'][k]+p1*basis['uN'][k] for k in range(7)]
                lower=min((a-error*d).lower for a,d in zip(coefficients,basis['D']))
                upper=max((a+error*d).upper for a,d in zip(coefficients,basis['D']))
                kind='linear' if lower>=0 else ('zero' if upper<=0 else 'unresolved')
                guards.append(dict(index=i,kind=kind,native_error=str(error),
                    lower_numerator=str(lower),upper_numerator=str(upper)))
        return dict(law=LAW,source=self.source,parameter=self.parameter,original=[str(lo),str(hi)],
            channels=groups,guards=guards,uniform_source_guard=True,complete_decision=False,
            attainable_extrema=False,native_zero_relaxation=False)

    def expand_conditioned(self,original,skip,proposal,control,gain_discrepancy,contacts,*,source,parameter):
        """RF-A with required source-defined boundary/contact premises.

        The checks below verify numerical premises, not full source realization.
        Callers must retain the authenticated original/deviation construction.
        """
        self.check(source,parameter);t=Q(original)
        need(self.knots[0]<=t<=self.knots[-1],'Original outside admitted field')
        skip,proposal,control,delta=map(lambda a:tuple(map(Q,a)),(skip,proposal,control,gain_discrepancy))
        need(len(skip)==len(proposal)==self.size and len(control)==2*self.channels and len(delta)==self.channels,'Incomplete source boundary')
        for name,bank,actual in [('skip',self.skip,skip),('proposal',self.proposal,proposal),('control',self.control,control)]:
            need(all(abs(v-f.value(t))<=r for v,f,r in zip(actual,bank.functions,self.radii[name])),'Source boundary exceeds correspondence premise')
        eta={k:tuple(map(Q,contacts[k])) for k in self.contacts}
        for k,values in eta.items():
            need(len(values)==self.size and all(abs(v)<=r for v,r in zip(values,self.contacts[k])),'Unadmitted ordered contact')
        curves=[curve(row['cell'],z) for row,z in zip(self.rows,control)]
        need(all(abs(v)<=Q(row['cell']['native_curve_discrepancy']) for v,row in zip(delta,self.rows)),'Unadmitted gain discrepancy')
        need(all(0<=n/d+v<=g for (n,d),v,g in zip(curves,delta,self.gain_max)),
             'Gain outside inherited native magnitude premise')
        numerators=[];values=[]
        for i,(x,p) in enumerate(zip(skip,proposal)):
            j=i//self.extent;n,d=curves[j]
            h=x+control[j+self.channels]+sum(eta[k][i] for k in eta)
            a=d*(h+delta[j]*p)+n*p
            numerators.append(a);values.append(max(a,0)/d)
        return dict(source=self.source,parameter=self.parameter,original=str(t),
            denominators=[d for n,d in curves],numerators=numerators,values=values,
            guarantee='conditional on complete source-defined boundary and contacts',source_realizability_checked=False)

    def contract_conditioned(self,terms,bias,expansion,certificate,*,source,parameter,contact=0):
        self.check(source,parameter)
        need((certificate['source'],certificate['parameter'],certificate['law'])==(self.source,self.parameter,LAW),'Different field certificate')
        need((expansion['source'],expansion['parameter'])==(self.source,self.parameter),'Different source expansion')
        lo,hi=map(Q,certificate['original']);need(lo<=Q(expansion['original'])<=hi,'Original not covered by consumer guard')
        need(len(certificate['guards'])==self.size,'Incomplete response guard cover')
        combined={}
        for i,w in terms:
            need(type(i)is int and 0<=i<self.size,'Unbound response coordinate')
            combined[i]=combined.get(i,Q(0))+Q(w)
        by_channel=[Q(0)]*self.channels
        for i,w in combined.items():
            a=expansion['numerators'][i];kind=certificate['guards'][i]['kind']
            need(kind in ('linear','zero','unresolved'),'Unknown response condition')
            if kind=='linear':need(a>=0,'Actual state contradicts uniform nonnegative guard');v=a
            elif kind=='zero':need(a<=0,'Actual state contradicts uniform nonpositive guard');v=Q(0)
            else:v=max(a,0)
            by_channel[i//self.extent]+=w*v
        return Q(bias)+Q(contact)+sum((v/d for v,d in zip(by_channel,expansion['denominators'])),Q(0))
