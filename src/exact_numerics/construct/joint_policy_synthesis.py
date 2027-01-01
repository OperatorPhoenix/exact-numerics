"""All-channel native policy response and greatest shared-winner synthesis.

Consumes source-admitted native_policy_family.Chart objects. Feasibility is
checked by native upper inverses; a finite work limit is never an exclusion.
"""
from collections import deque
from dataclasses import dataclass,asdict
import time
import numpy as np
from . import native_policy_family as P

need=P.need


@dataclass(frozen=True,slots=True)
class Edge:
    original: int
    winner: int
    rival: int
    src: int
    dst: int
    w: int
    q: int
    strict: bool


def upper(edge,rank):
    value=np.add(P.scalar(edge.w),P.scalar(P.unrank(int(rank))),dtype=np.float32)
    need(np.isfinite(value),'Winner outside physical domain')
    return P.comparison_cut(edge.q,P.word(value),edge.strict)-1


def holds(edge,ranks):
    a=np.add(P.scalar(edge.q),P.scalar(P.unrank(int(ranks[edge.dst]))),dtype=np.float32)
    b=np.add(P.scalar(edge.w),P.scalar(P.unrank(int(ranks[edge.src]))),dtype=np.float32)
    return bool(a<b if edge.strict else a<=b)


def dominates(a,b):
    return (a.src,a.dst)==(b.src,b.dst) and P.units(a.q)>=P.units(b.q) and P.units(a.w)<=P.units(b.w) and a.strict>=b.strict


def reduce_edges(edges):
    groups={}
    for i,e in enumerate(edges):
        groups.setdefault((e.src,e.dst),[]).append(i)
    kept=[];cover=[None]*len(edges)
    for indices in groups.values():
        indices.sort(key=lambda i:(-P.units(edges[i].q),P.units(edges[i].w),-int(edges[i].strict),i))
        best={False:None,True:None}
        for i in indices:
            e=edges[i]
            candidates=[j for flag,j in best.items() if j is not None and flag>=e.strict and dominates(edges[j],e)]
            if candidates:
                cover[i]=min(candidates)
            else:
                kept.append(i);cover[i]=i
                old=best[e.strict]
                if old is None or P.units(e.w)<P.units(edges[old].w):
                    best[e.strict]=i
    kept_set=set(kept)
    need(all(j in kept_set and dominates(edges[j],edges[i]) for i,j in enumerate(cover)),
         'Pareto cover failed')
    return kept,cover


class Collection:
    def __init__(self,charts,primitive):
        need(charts,'Empty original family')
        first=charts[0]
        need(len({c.original for c in charts})==len(charts),'Repeated original identity')
        need(all(c.source==first.source and c.q.shape==first.q.shape and c.gather==first.gather for c in charts),
             'Contexts do not share one physical writer')
        self.charts=charts;self.primitive=primitive;self.channels=len(first.q)
        minima=np.minimum.reduce([c.q.min(axis=1) for c in charts])
        maxima=np.maximum.reduce([c.q.max(axis=1) for c in charts])
        self.domain=[P.finite_domain(np.asarray([a,b],np.float32)) for a,b in zip(minima,maxima,strict=True)]
        self.records=[];self.rosters=[]
        for chart in charts:
            chart.environment();records={}
            for position,i in enumerate(chart.roster):
                c=chart.groups[i];rows=records.setdefault(c,[])
                if not rows or chart.pre[i]>P.scalar(rows[-1][2]):
                    rows.append((i,position,P.word(chart.pre[i])))
            self.records.append(records)
            roster=np.full(len(chart.gather),-1,np.float32)
            roster[:len(chart.roster)]=chart.roster
            self.rosters.append(roster)

    def admitted(self,words):
        need(type(words) in (tuple,list) and len(words)==self.channels,'Whole shared bias vector required')
        ranks=[P.rank(w) for w in words]
        need(all(lo<=r<=hi for r,(lo,hi) in zip(ranks,self.domain,strict=True)),
             'A physical bias alias would be nonfinite')
        return np.asarray(words,np.uint32).view(np.float32)

    def winner(self,original,words):
        self.charts[original].environment();bias=self.admitted(words)
        champion=None
        for c,records in self.records[original].items():
            maximum=np.add(P.scalar(records[-1][2]),bias[c],dtype=np.float32)
            lo,hi=0,len(records)-1
            while lo<hi:
                mid=(lo+hi)//2
                if np.add(P.scalar(records[mid][2]),bias[c],dtype=np.float32)==maximum:
                    hi=mid
                else:
                    lo=mid+1
            index,position,_=records[lo]
            if champion is None or maximum>champion[0] or (maximum==champion[0] and position<champion[1]):
                champion=(maximum,position,index)
        return -1 if champion is None else champion[2]

    def query(self,original,words):
        bias=self.admitted(words);chart=self.charts[original]
        choice=self.winner(original,words)
        raw=np.add(chart.q,bias[:,None],dtype=np.float32)
        need(np.isfinite(raw).all(),'Physical guard failed')
        scores=raw.reshape(-1)[list(chart.gather)]
        node=dict(kind='ordered_probabilities',attrs=dict(temperature=chart.temperature),shape=[len(scores)])
        probability=self.primitive(node,[scores,self.rosters[original]],[])
        return dict(raw=raw,scores=scores,value=chart.values[0].copy(),raw_value=chart.values[1].copy(),
                    probabilities=probability,choice=np.asarray([choice],np.int32))

    def system(self,targets,lower,upper):
        need(len(targets)==len(self.charts),'Incomplete original specification')
        need(len(lower)==len(upper)==self.channels,'Bound dimension')
        low=[max(P.rank(w),d[0]) for w,d in zip(lower,self.domain,strict=True)]
        high=[min(P.rank(w),d[1]) for w,d in zip(upper,self.domain,strict=True)]
        need(all(a<=b for a,b in zip(low,high,strict=True)),'Empty requested physical box')
        edges=[]
        for j,(chart,target) in enumerate(zip(self.charts,targets,strict=True)):
            if not chart.roster:
                need(target==-1,'Empty-roster request is not -1');continue
            need(type(target) is int and target in chart.roster,'Requested move is not eligible')
            position=chart.roster.index(target)
            for at,rival in enumerate(chart.roster):
                if rival==target:
                    continue
                edges.append(Edge(j,target,rival,chart.groups[target],chart.groups[rival],
                                  P.word(chart.pre[target]),P.word(chart.pre[rival]),at<position))
        return System(edges,low,high,targets)


class System:
    def __init__(self,edges,low,high,targets=None):
        need(len(low)==len(high) and all(P.LOW<=a<=b<=P.HIGH for a,b in zip(low,high,strict=True)),
             'Invalid finite rank box')
        need(all(0<=e.src<len(low) and 0<=e.dst<len(low) for e in edges),'Foreign bias channel')
        self.edges,self.low,self.high,self.targets=edges,list(low),list(high),targets
        self.kept,self.cover=reduce_edges(edges)

    def packet(self):
        return dict(edges=[asdict(e) for e in self.edges],low=self.low,high=self.high,
                    targets=self.targets,kept=self.kept,cover=self.cover)

    def solve(self,max_evaluations=2000000,max_updates=100000,deadline=None):
        current=self.high.copy();updates=[];evaluations=0
        depend=[[] for _ in current]
        for i in self.kept:
            depend[self.edges[i].src].append(i)
        queue=deque(self.kept);queued=set(self.kept)
        while queue:
            if evaluations>=max_evaluations or len(updates)>=max_updates or (deadline is not None and time.perf_counter()>deadline):
                return dict(status='UNRESOLVED',current=current,updates=updates,evaluations=evaluations,
                            remaining=list(queue),reason='finite work limit, not source infeasibility')
            i=queue.popleft();queued.remove(i);edge=self.edges[i]
            cap=upper(edge,current[edge.src]);evaluations+=1
            if cap>=current[edge.dst]:
                continue
            old=current[edge.dst];current[edge.dst]=cap
            updates.append(dict(edge=i,old=old,new=cap))
            if cap<self.low[edge.dst]:
                return dict(status='INFEASIBLE',current=current,updates=updates,evaluations=evaluations,
                            violated_lower_channel=edge.dst)
            for later in depend[edge.dst]:
                if later not in queued:
                    queue.append(later);queued.add(later)
        need(all(holds(e,current) for e in self.edges),'Reduced solve failed complete original comparisons')
        return dict(status='GREATEST',current=current,updates=updates,evaluations=evaluations,
                    bias_words=[P.unrank(r) for r in current])


def replay(system,result):
    """Separate certificate replay: native endpoint inequalities, not upper()."""
    current=system.high.copy();checks=0
    kept_set=set(system.kept)
    for i,j in enumerate(system.cover):
        need(j in kept_set and dominates(system.edges[j],system.edges[i]),'Invalid dropped relation')
        checks+=1
    with np.errstate(all='ignore'):
        for number,update in enumerate(result['updates']):
            edge=system.edges[update['edge']];cap=update['new']
            need(current[edge.dst]==update['old'] and cap<update['old'],'Invalid descending step')
            target=np.add(P.scalar(edge.w),P.scalar(P.unrank(current[edge.src])),dtype=np.float32)
            def permitted(r):
                value=np.add(P.scalar(edge.q),P.scalar(P.unrank(r)),dtype=np.float32)
                return bool(value<target if edge.strict else value<=target)
            need(cap>=P.LOW-1 and cap<=P.HIGH,'Cap outside sentinel domain')
            need(cap==P.LOW-1 or permitted(cap),'Claimed cap not admitted')
            need(cap==P.HIGH or not permitted(cap+1),'Claimed cap is not greatest')
            current[edge.dst]=cap;checks+=2
            if cap<system.low[edge.dst]:
                need(number==len(result['updates'])-1 and result['status']=='INFEASIBLE','Early excluded interval')
        need(current==result['current'],'Certificate endpoint differs')
        if result['status']=='GREATEST':
            need(all(a<=b for a,b in zip(system.low,current,strict=True)),'Solution below box')
            need(all(holds(e,current) for e in system.edges),'Complete desired winner comparison fails')
            need(result['bias_words']==[P.unrank(r) for r in current],'Wrong returned physical words')
            checks+=len(system.edges)
        elif result['status']=='INFEASIBLE':
            need(any(a>b for a,b in zip(system.low,current,strict=True)),'Missing exclusion')
        else:
            need(result['status']=='UNRESOLVED' and all(a<=b for a,b in zip(system.low,current,strict=True)),
                 'Unresolved state misclassified')
    return dict(status='PASS',checks=checks,updates=len(result['updates']),disposition=result['status'])
