"""Exact shared update with non-affine source control and multiple native charts.

This is a conditional mathematical interface. Its caller must bind all ports
and contacts to one admitted source construction; interval membership alone
does not establish that realization.
"""
from fractions import Fraction as Q
from . import rational_response_field as R
from .producer_native_rows import need

LAW='composed-common-source-rational-response-field/v1'
CONTACTS={'product','offset_add','skip_add'}


class Field:
    def __init__(self,*,source,parameter,original,size,channels,covers,index_factor,paired_component):
        need(isinstance(source,str) and source and isinstance(parameter,str) and parameter,'Source assignment required')
        need(isinstance(paired_component,str) and paired_component,'Paired source component binding required')
        self.source,self.parameter=source,parameter;self.paired_component=paired_component
        self.domain=tuple(map(Q,original));need(len(self.domain)==2 and self.domain[0]<self.domain[1],'Admitted original interval required')
        need(type(size)is int and type(channels)is int and size>0 and channels>0 and size%channels==0,'Complete spatial layout required')
        self.size,self.channels,self.extent=size,channels,size//channels;self.factor=Q(index_factor)
        need(self.factor>0,'Authenticated positive native range-index factor required')
        need((covers['source'],covers['parameter'])==(source,parameter),'Changed native-cover source')
        self.covers=covers['channels'];need(len(self.covers)==channels,'Complete native cover roster required')
        for i,row in enumerate(self.covers):
            need(row['channel']==i and row['status']=='SOURCE_ADMITTED_COMPLETE_NATIVE_COVER','Unadmitted native channel')
            cells=row['cells'];need(cells,'Missing native chart')
            target=tuple(map(Q,row['source_range']));intervals=sorted(tuple(map(Q,c['z'])) for c in cells)
            need(intervals[0][0]==target[0] and intervals[-1][1]==target[1] and
                 all(a[1]>=b[0] for a,b in zip(intervals,intervals[1:])),'Incomplete actual-source chart cover')
            for cell in cells:
                need(Q(cell['native_curve_discrepancy'])>=0,'Negative native correspondence allowance')
                db,_=R.B.poly_range(R.polynomial(cell['curve_denominator']))
                need(db.lower>0,'Positive complete comparison denominator required')

    def check(self,source,parameter,paired_component):
        need((source,parameter,paired_component)==(self.source,self.parameter,self.paired_component),'Changed source, original assignment or paired dependency')

    def selected(self,channel,argument):
        z=Q(argument);row=self.covers[channel];lo,hi=map(Q,row['source_range'])
        need(lo<=z<=hi,'Actual source argument exceeds admitted native cover')
        k=round(-self.factor*z)
        cells=[cell for cell in row['cells'] if cell['k']==k and Q(cell['z'][0])<=z<=Q(cell['z'][1])]
        need(len(cells)==1,'Native source-selected chart ownership is unproved or ambiguous')
        return cells[0]

    def expand(self,original,skip,proposal,control,discrepancy,contacts,*,source,parameter,paired_component):
        self.check(source,parameter,paired_component);t=Q(original)
        need(self.domain[0]<=t<=self.domain[1],'Original outside admitted source family')
        x,p,c,delta=map(lambda v:tuple(map(Q,v)),(skip,proposal,control,discrepancy))
        need(len(x)==len(p)==self.size and len(c)==2*self.channels and len(delta)==self.channels,'Complete coupled boundary required')
        need(set(contacts)==CONTACTS,'Every ordered update contact is required')
        eta={k:tuple(map(Q,v)) for k,v in contacts.items()};need(all(len(v)==self.size for v in eta.values()),'Complete contact extent required')
        selected=[self.selected(i,c[i]) for i in range(self.channels)]
        curves=[R.curve(cell,z) for cell,z in zip(selected,c)]
        need(all(abs(v)<=Q(cell['native_curve_discrepancy']) for cell,v in zip(selected,delta)),'Unadmitted native gain discrepancy')
        numerators=[];values=[];arguments=[]
        for i,(xi,pi) in enumerate(zip(x,p)):
            j=i//self.extent;n,d=curves[j]
            linear=xi+c[self.channels+j]+sum(v[i] for v in eta.values())
            a=d*(linear+delta[j]*pi)+n*pi
            numerators.append(a);arguments.append(a/d);values.append(max(a,0)/d)
        return dict(law=LAW,source=source,parameter=parameter,paired_component=paired_component,original=str(t),
            selected_indices=[c['k'] for c in selected],denominators=[d for n,d in curves],numerators=numerators,
            arguments=arguments,values=values,affine_control_required=False,
            source_realizability_checked=False,guarantee='conditional on complete paired source and native contacts')

    def contract(self,terms,bias,expansion,*,source,parameter,paired_component,contact=0):
        self.check(source,parameter,paired_component)
        need(expansion['law']==LAW and (expansion['source'],expansion['parameter'],expansion['paired_component'])==
             (source,parameter,paired_component),'Different source field expansion')
        need(self.domain[0]<=Q(expansion['original'])<=self.domain[1],'Expansion original outside admitted family')
        need(len(expansion['numerators'])==self.size and len(expansion['denominators'])==self.channels and
             all(Q(d)>0 for d in expansion['denominators']),'Complete positive-denominator field required')
        grouped=[Q(0)]*self.channels
        for i,w in terms:
            need(type(i)is int and 0<=i<self.size,'Unbound source response coordinate')
            grouped[i//self.extent]+=Q(w)*max(Q(expansion['numerators'][i]),0)
        return Q(bias)+Q(contact)+sum((v/Q(d) for v,d in zip(grouped,expansion['denominators'])),Q(0))
