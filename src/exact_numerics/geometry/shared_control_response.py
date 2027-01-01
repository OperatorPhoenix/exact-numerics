"""Exact signed rectifier projections on one shared gain/offset plane.

This compiles rational reference functions. It does not reassociate native
stores or admit a free control pair as an original input.
"""
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction as Q
import hashlib
import json


LAW = 'shared-gain-offset-signed-rectifier-map/v1'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def rational(value):
    need(type(value) is int or isinstance(value, Q), 'Exact rational input required')
    return Q(value)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Geometry:
    lines: tuple
    lower: Q
    upper: Q
    cuts: tuple
    orders: tuple
    prefixes: tuple
    masks: tuple
    identity: str

    @classmethod
    def build(cls, lines, lower=0, upper=1, *, budget=65536):
        need(type(budget) is int and budget > 0, 'Positive exact compiler ceiling required')
        lines = tuple(tuple(map(rational, row)) for row in lines)
        need(lines and all(len(row) == 2 for row in lines), 'Complete local operand pairs required')
        n = len(lines)
        need(n + n * (n - 1) // 2 <= budget, 'Pair construction ceiling exceeded; no map issued')
        lower, upper = rational(lower), rational(upper)
        need(lower <= upper, 'Reversed gain domain')
        cuts = {lower, upper}
        for i, (u, v) in enumerate(lines):
            for a, c in lines[:i]:
                if v != c:
                    g = (a - u) / (v - c)
                    if lower < g < upper:
                        cuts.add(g)
        cuts = tuple(sorted(cuts))
        probes = [(a + b) / 2 for a, b in zip(cuts, cuts[1:])]
        if not probes:
            probes = [lower]
        orders, prefixes, masks = [], [], {0}
        for g in probes:
            order = tuple(sorted(range(n), key=lambda i: (-lines[i][0] - lines[i][1] * g, i)))
            prefix, mask = [0], 0
            for i in order:
                mask |= 1 << i
                prefix.append(mask)
                masks.add(mask)
            need(len(masks) <= budget, 'Distinct prefix ceiling exceeded; no map issued')
            orders.append(order)
            prefixes.append(tuple(prefix))
        record = dict(law=LAW, lines=[[str(v) for v in row] for row in lines],
                      lower=str(lower), upper=str(upper), cuts=list(map(str, cuts)),
                      orders=orders, prefixes=prefixes)
        return cls(lines, lower, upper, cuts, tuple(orders), tuple(prefixes), tuple(sorted(masks)), digest(record))

    def locate(self, gain, offset):
        gain, offset = rational(gain), rational(offset)
        need(self.lower <= gain <= self.upper, 'Gain outside complete compiled strip')
        slab = min(max(bisect_right(self.cuts, gain) - 1, 0), len(self.orders) - 1)
        order = self.orders[slab]
        lo, hi, comparisons = 0, len(order), 0
        while lo < hi:
            mid = (lo + hi) // 2
            u, v = self.lines[order[mid]]
            comparisons += 1
            if -u - v * gain < offset:
                lo = mid + 1
            else:
                hi = mid
        return self.prefixes[slab][lo], slab, comparisons

    def project(self, weights):
        return Projection.build(self, weights)


@dataclass(frozen=True)
class Projection:
    geometry: Geometry
    weights: tuple
    moments: dict
    identity: str

    @classmethod
    def build(cls, geometry, weights):
        need(isinstance(geometry, Geometry), 'Compiled common-control geometry required')
        weights = tuple(tuple(map(rational, row)) for row in weights)
        need(weights and all(len(row) == len(geometry.lines) for row in weights),
             'Every signed consumer must bind the complete local site roster')
        moments = {}
        for mask in geometry.masks:
            indices = [i for i in range(len(geometry.lines)) if (mask >> i) & 1]
            moments[mask] = tuple((
                sum((row[i] * geometry.lines[i][0] for i in indices), Q(0)),
                sum((row[i] * geometry.lines[i][1] for i in indices), Q(0)),
                sum((row[i] for i in indices), Q(0))) for row in weights)
        identity = digest(dict(geometry=geometry.identity, weights=[[str(v) for v in row] for row in weights]))
        return cls(geometry, weights, moments, identity)

    def value(self, gain, offset):
        gain, offset = rational(gain), rational(offset)
        mask, _, _ = self.geometry.locate(gain, offset)
        return tuple(a + b * gain + c * offset for a, b, c in self.moments[mask])

    def rectangle(self, lower_offset, upper_offset):
        """Exact componentwise range on a control rectangle, not a source image."""
        bl, bh = rational(lower_offset), rational(upper_offset)
        need(bl <= bh, 'Reversed offset domain')
        gl, gh = self.geometry.lower, self.geometry.upper
        candidates = {(gl, bl), (gl, bh), (gh, bl), (gh, bh)}
        for i, (u, v) in enumerate(self.geometry.lines):
            for g in (gl, gh):
                b = -u - v * g
                if bl <= b <= bh:
                    candidates.add((g, b))
            if v:
                for b in (bl, bh):
                    g = (-u - b) / v
                    if gl <= g <= gh:
                        candidates.add((g, b))
            for a, c in self.geometry.lines[:i]:
                if v != c:
                    g = (a - u) / (v - c)
                    b = -u - v * g
                    if gl <= g <= gh and bl <= b <= bh:
                        candidates.add((g, b))
        rows = [(pair, self.value(*pair)) for pair in sorted(candidates)]
        extrema = []
        for j in range(len(self.weights)):
            low = min(rows, key=lambda row: (row[1][j], row[0]))
            high = max(rows, key=lambda row: (row[1][j], row[0]))
            extrema.append(dict(lower=low[1][j], upper=high[1][j],
                                lower_witness=low[0], upper_witness=high[0]))
        return dict(outputs=tuple(extrema), candidate_pairs=len(rows), original_attainment_claim=False)

    def account(self):
        return dict(law=LAW, geometry=self.geometry.identity, projection=self.identity,
                    sites=len(self.geometry.lines), consumers=len(self.weights),
                    gain_slabs=len(self.geometry.orders), distinct_prefixes=len(self.moments),
                    prefix_indices=sum(map(len, self.geometry.prefixes)),
                    rational_moments=3 * len(self.moments) * len(self.weights),
                    native_transfer_claim=False, original_admission_claim=False)
