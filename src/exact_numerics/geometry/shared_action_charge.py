"""Exact feasibility and optimal spread for changing one ordered menu with a shared price."""
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from math import lcm


@dataclass(frozen=True)
class Menu:
    key: str
    actions: tuple
    scores: tuple

    def __post_init__(self):
        if not self.actions or len(self.actions) != len(self.scores) or len(set(self.actions)) != len(self.actions):
            raise ValueError("An ordered nonempty roster of distinct addresses and complete scores is required")
        if any(type(x) is not int for x in self.actions):
            raise ValueError("Supply integer action identities")
        if any(type(x) not in (int, Fraction) for x in self.scores):
            raise ValueError("Bind stored scores to exact rationals before the caller")

    def choose(self, charges):
        i = max(range(len(self.actions)), key=lambda j: self.scores[j]-charges.get(self.actions[j], 0))
        return self.actions[i]


@dataclass(frozen=True)
class Edge:
    row: str
    rival: int
    winner: int
    gap: int
    strict: bool
    length: int

    def account(self, grid):
        return dict(row=self.row, rival=self.rival, winner=self.winner,
                    bound=str(Fraction(self.gap, grid)), strict=self.strict)


class ProtectedMenus:
    """Zero is the original caller. Only the requested row changes its required winner."""

    def __init__(self, menus, precision=None):
        self.menus = {m.key: m for m in menus}
        if not menus or len(self.menus) != len(menus):
            raise ValueError("A complete set of distinctly identified menus is required")
        self.actions = sorted({a for m in menus for a in m.actions})
        self.grid = 1
        for m in menus:
            for s in m.scores:
                self.grid = lcm(self.grid, s.denominator)
        self.precision = len(self.actions)+1 if precision is None else precision
        if type(self.precision) is not int or self.precision <= len(self.actions):
            raise ValueError("Strict-price scale must exceed the number of distinct addresses")
        edges = {}
        for m in menus:
            for e in self._row(m,m.choose({})):
                if not (e.length >= 0):
                    raise AssertionError('e.length >= 0')
                edges.setdefault((e.rival,e.winner),[]).append(e)
        # Excluding one row can expose only the second tightest parallel edge.
        self.parallel = {k:sorted(es,key=lambda e:e.length)[:2] for k,es in edges.items()}
        self._last_key = None
        self._last_edges = None

    def _row(self, menu, winner):
        j = menu.actions.index(winner)
        for i,a in enumerate(menu.actions):
            if i == j:
                continue
            gap = (menu.scores[j]-menu.scores[i])*self.grid
            if not (gap.denominator == 1):
                raise AssertionError('gap.denominator == 1')
            yield Edge(menu.key,a,winner,int(gap),i<j,self.precision*int(gap)-int(i<j))

    def _protect(self, except_key):
        if self._last_key != except_key:
            out = {}
            for es in self.parallel.values():
                edge = next((e for e in es if e.row != except_key),None)
                if edge is not None:
                    out.setdefault(edge.rival,[]).append(edge)
            self._last_key,self._last_edges = except_key,out
        return self._last_edges

    def assess(self, key, winner):
        menu = self.menus[key]
        if winner not in menu.actions:
            raise ValueError("Requested action outside source roster")
        adjacency = self._protect(key)
        distances = {winner:0}
        previous = {}
        pending = [(0,winner)]
        while pending:
            length, a = heappop(pending)
            if length != distances[a]:
                continue
            for e in adjacency.get(a,()):
                v, candidate = e.winner, length+e.length
                if v not in distances or candidate < distances[v]:
                    distances[v],previous[v] = candidate,e
                    heappush(pending,(candidate,v))
        star = list(self._row(menu,winner))
        for e in star:
            if e.rival not in distances or distances[e.rival]+e.length >= 0:
                continue
            path = []
            v = e.rival
            while v != winner:
                edge = previous[v];path.append(edge);v = edge.rival
            cycle = [*reversed(path),e]
            if not (len(cycle) <= len(self.actions)):
                raise AssertionError('len(cycle) <= len(self.actions)')
            bound = Fraction(sum(c.gap for c in cycle),self.grid)
            strict = any(c.strict for c in cycle)
            if not (bound < 0 or (bound == 0 and strict)):
                raise AssertionError('bound < 0 or (bound == 0 and strict)')
            return dict(status="EMPTY",row=key,requested=winner,
                        cycle=[c.account(self.grid) for c in cycle],bound=str(bound),strict=strict)
        budget = max([0]+[-e.length for e in star])
        den = self.grid*self.precision
        charges = {a:Fraction(dist-budget,den) for a,dist in distances.items() if dist<budget}
        gap = max(menu.scores)-menu.scores[menu.actions.index(winner)]
        span = max(charges.get(a,0) for a in self.actions)-min(charges.get(a,0) for a in self.actions)
        earlier = any(s==max(menu.scores) for s in menu.scores[:menu.actions.index(winner)])
        if not (gap <= span <= gap + Fraction(1, den) and (span == gap) == (not earlier)):
            raise AssertionError('gap <= span <= gap + Fraction(1, den) and (span == gap) == (not earlier)')
        if not (menu.choose(charges) == winner):
            raise AssertionError('menu.choose(charges) == winner')
        return dict(status="FEASIBLE",row=key,requested=winner,infimum=str(gap),attained=not earlier,
                    witness_spread=str(span),charges={str(a):str(p) for a,p in sorted(charges.items())})


def verify(menus, result):
    """Independent check on every original comparison, or an uncompressed original cycle."""
    by_key = {m.key:m for m in menus}
    key, target = result["row"],result["requested"]
    if result["status"] == "FEASIBLE":
        prices = {int(a):Fraction(p) for a,p in result["charges"].items()}
        if not all(m.choose(prices)==(target if m.key==key else m.choose({})) for m in menus):
            raise ValueError("Charge violates a protected original choice")
        m = by_key[key]; j = m.actions.index(target)
        spread = [prices.get(a,0) for a in {a for row in menus for a in row.actions}]
        if not (Fraction(result['witness_spread']) == max(spread) - min(spread)):
            raise AssertionError("Fraction(result['witness_spread']) == max(spread) - min(spread)")
        if not (Fraction(result['infimum']) == max(m.scores) - m.scores[j]):
            raise AssertionError("Fraction(result['infimum']) == max(m.scores) - m.scores[j]")
        if not (result['attained'] == (max(m.scores) not in m.scores[:j])):
            raise AssertionError("result['attained'] == (max(m.scores) not in m.scores[:j])")
        return
    if not (result['status'] == 'EMPTY'):
        raise AssertionError("result['status'] == 'EMPTY'")
    cycle=result["cycle"]
    if not (cycle):
        raise AssertionError('cycle')
    bounds=[]
    for i,e in enumerate(cycle):
        m=by_key[e["row"]];w=target if m.key==key else m.choose({})
        j,k=m.actions.index(w),m.actions.index(e["rival"])
        b=Fraction(m.scores[j]-m.scores[k])
        if not (e['winner'] == w and w == cycle[(i + 1) % len(cycle)]['rival'] and (j != k)):
            raise AssertionError("e['winner'] == w and w == cycle[(i + 1) % len(cycle)]['rival'] and (j != k)")
        if not (Fraction(e['bound']) == b and e['strict'] == (k < j)):
            raise AssertionError("Fraction(e['bound']) == b and e['strict'] == (k < j)")
        bounds.append(b)
    strict=any(e["strict"] for e in cycle)
    if not (sum(bounds) == Fraction(result['bound']) and strict == result['strict']):
        raise AssertionError("sum(bounds) == Fraction(result['bound']) and strict == result['strict']")
    if not (sum(bounds) < 0 or (sum(bounds) == 0 and strict)):
        raise AssertionError('sum(bounds) < 0 or (sum(bounds) == 0 and strict)')
