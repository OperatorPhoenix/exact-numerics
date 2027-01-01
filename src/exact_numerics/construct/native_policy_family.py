"""Exact ordered policy response to one shared, bias-last native parameter.

Chart is conditional on its acquired pre-bias state. Source supplies that
state from the admitted unchanged program and checks the physical incidence.
No output table is used to derive a threshold or a winner program.
"""
from dataclasses import dataclass
import math
import numpy as np

F = np.float32
LOW, HIGH = 0x00800000, 0xff7fffff
OVERFLOW_UNITS = (1 << 278) - (1 << 253)  # exact value times 2**150


def need(condition, message):
    if not condition:
        raise ValueError(message)


def word(value):
    need(isinstance(value, np.float32), 'Expected an already stored binary32 scalar')
    return int(np.asarray(value).view(np.uint32))


def scalar(bits):
    need(type(bits) is int and 0 <= bits <= 0xffffffff and bits & 0x7f800000 != 0x7f800000,
         'Nonfinite or invalid binary32 word')
    return np.asarray(bits, dtype=np.uint32).view(F)[()]


def rank(bits):
    scalar(bits)
    return (~bits & 0xffffffff) if bits >> 31 else (bits ^ 0x80000000)


def unrank(index):
    need(type(index) is int and LOW <= index <= HIGH, 'Rank outside finite binary32 words')
    return (index ^ 0x80000000) if index >= 0x80000000 else (~index & 0xffffffff)


def units(bits):
    """An exact integer: the binary32 value multiplied by 2**150."""
    exponent, mantissa = (bits >> 23) & 255, bits & 0x7fffff
    need(exponent < 255, 'Nonfinite dyadic')
    value = mantissa << 1 if exponent == 0 else ((1 << 23) | mantissa) << exponent
    return -value if bits >> 31 else value


def first(boundary, closed):
    """First finite-word rank >= (or >) an exact integer in units of 2**-150."""
    need(type(boundary) is int and type(closed) is bool, 'Invalid dyadic half-line')
    lo, hi = LOW, HIGH + 1
    while lo < hi:
        mid = (lo + hi) // 2
        value = units(unrank(mid))
        if value > boundary or (closed and value == boundary):
            hi = mid
        else:
            lo = mid + 1
    return lo


def comparison_cut(q, target, weak):
    """First bias rank with RN32(q+b) >= target (weak) or > target."""
    scalar(q)
    scalar(target)
    need(type(weak) is bool, 'Invalid comparison kind')
    value = units(target)
    if weak:
        if target == 0xff7fffff:
            boundary = -OVERFLOW_UNITS
        elif value == 0:
            boundary = -1  # negative half minimum subnormal
        else:
            boundary = (value + units(unrank(rank(target)-1))) // 2
        closed = not bool(target & 1)
    else:
        if target == 0x7f7fffff:
            boundary = OVERFLOW_UNITS
        elif value == 0:
            boundary = 1
        else:
            boundary = (value + units(unrank(rank(target)+1))) // 2
        closed = bool(target & 1)
    return first(boundary-units(q), closed)


def finite_domain(values):
    need(values.dtype == F and values.ndim == 1 and values.size > 0
         and np.isfinite(values).all(), 'Invalid physical accumulator row')
    low = first(-OVERFLOW_UNITS-units(word(values.min())), False)
    high = first(OVERFLOW_UNITS-units(word(values.max())), True)-1
    need(low <= high, 'No finite physical bias domain')
    return low, high


@dataclass(frozen=True)
class Channel:
    domain: tuple
    threshold: int
    records: tuple
    outside: tuple | None
    before: int | None
    after: int | None

    def membership(self, bias_word):
        index = rank(bias_word)
        need(self.domain[0] <= index <= self.domain[1], 'Physical store would overflow')
        return index >= self.threshold


class Chart:
    """Sufficient numerical state; source admission is supplied by Source.acquire."""
    def __init__(self, prebias, bias, gather, roster, values, temperature, *,
                 source, original, environment):
        need(prebias.dtype == F and prebias.ndim == 2 and prebias.shape[1] > 0
             and np.isfinite(prebias).all(), 'Invalid pre-bias field')
        need(bias.dtype == F and bias.shape == (len(prebias),) and np.isfinite(bias).all(),
             'Invalid physical bias vector')
        need(type(gather) is tuple and all(type(i) is int and 0 <= i < prebias.size for i in gather),
             'Invalid gathered physical incidence')
        need(type(roster) is tuple and len(set(roster)) == len(roster)
             and all(type(i) is int and 0 <= i < len(gather) for i in roster),
             'Invalid complete ordered roster')
        need(len(values) == 2 and all(v.dtype == F and v.size == 1 and np.isfinite(v).all() for v in values),
             'Invalid protected values')
        need(type(temperature) in (int, float) and math.isfinite(temperature) and temperature > 0,
             'Invalid native temperature')
        need(callable(environment) and type(source) is str and type(original) is str,
             'Missing source/native admission')
        self.environment = environment
        self.environment()
        self.q, self.bias = prebias.copy(), bias.copy()
        self.gather, self.roster = gather, roster
        self.values = tuple(v.copy() for v in values)
        self.temperature, self.source, self.original = temperature, source, original
        self.raw = np.add(self.q, self.bias[:, None], dtype=F)
        need(np.isfinite(self.raw).all(), 'Original physical field is nonfinite')
        self.scores = self.raw.reshape(-1)[list(gather)]
        self.groups = tuple(i // prebias.shape[1] for i in gather)
        self.pre = self.q.reshape(-1)[list(gather)]
        self.channels = {}
        for a in (self.q, self.bias, self.raw, self.scores, self.pre, *self.values):
            a.flags.writeable = False

    def compile(self, channel):
        need(type(channel) is int and 0 <= channel < len(self.q), 'Invalid shared channel')
        if channel in self.channels:
            return self.channels[channel]
        domain = finite_domain(self.q[channel])
        outside, records, largest = None, [], None
        for position, i in enumerate(self.roster):
            if self.groups[i] == channel:
                if largest is None or self.pre[i] > largest:
                    largest = self.pre[i]
                    records.append((i, position, word(largest)))
            elif outside is None or self.scores[i] > scalar(outside[2]):
                outside = (i, position, word(self.scores[i]))
        before = after = None
        if not records:
            threshold = HIGH + 1
        elif outside is None:
            threshold = LOW
        else:
            for position, i in enumerate(self.roster):
                if self.groups[i] != channel:
                    continue
                q = word(self.pre[i])
                if position < outside[1]:
                    if before is None or self.pre[i] > scalar(before):
                        before = q
                elif after is None or self.pre[i] > scalar(after):
                    after = q
            threshold = min(comparison_cut(q, outside[2], weak)
                            for q, weak in ((before, True), (after, False)) if q is not None)
        answer = Channel(domain, threshold, tuple(records), outside, before, after)
        self.channels[channel] = answer
        return answer

    def winner(self, channel, bias_word):
        self.environment()
        model = self.compile(channel)
        admitted = model.membership(bias_word)
        if not model.records:
            return -1 if model.outside is None else model.outside[0]
        b = scalar(bias_word)
        maximum = np.add(scalar(model.records[-1][2]), b, dtype=F)
        lo, hi = 0, len(model.records)-1
        while lo < hi:
            mid = (lo+hi)//2
            if np.add(scalar(model.records[mid][2]), b, dtype=F) == maximum:
                hi = mid
            else:
                lo = mid+1
        inside = model.records[lo]
        if model.outside is None:
            selected = inside[0]
        else:
            oi, op, ow = model.outside
            selected = inside[0] if maximum > scalar(ow) or (maximum == scalar(ow) and inside[1] < op) else oi
        need(admitted == (selected >= 0 and self.groups[selected] == channel),
             'Threshold and complete winner disagree')
        return selected

    def query(self, channel, bias_word):
        selected = self.winner(channel, bias_word)
        raw = self.raw.copy()
        raw[channel] = np.add(self.q[channel], scalar(bias_word), dtype=F)
        need(np.isfinite(raw).all(), 'Nonfinite admitted endpoint')
        scores = raw.reshape(-1)[list(self.gather)]
        probability = np.zeros(len(scores), np.float64)
        if selected >= 0:
            with np.errstate(over='ignore', under='ignore'):
                exps = [math.exp(float(np.subtract(scores[i], scores[selected], dtype=F))/self.temperature)
                        for i in self.roster]
            total = sum(exps)
            for i, value in zip(self.roster, exps, strict=True):
                probability[i] = value/total
        return dict(raw=raw, scores=scores, value=self.values[0].copy(),
                    raw_value=self.values[1].copy(), probabilities=probability,
                    choice=np.asarray([selected], dtype=np.int32))


def intersect(requests):
    """Exact SAME-physical-parameter inclusion/exclusion feasibility."""
    need(requests, 'Empty shared-parameter request')
    source, channel = requests[0][0].source, requests[0][1]
    low, high = LOW, HIGH
    for chart, c, inside in requests:
        need(chart.source == source and c == channel and type(inside) is bool,
             'Requests do not share one physical parameter')
        model = chart.compile(c)
        low, high = max(low, model.domain[0]), min(high, model.domain[1])
        if inside:
            low = max(low, model.threshold)
        else:
            high = min(high, model.threshold-1)
    return None if low > high else (low, high)


class Source:
    """All-use admission and acquisition on the prepared spatial source."""
    def __init__(self, program, environment):
        from . import spatial_program as S
        self.S, self.program, self.environment = S, program, environment
        graph = program.graph
        S.validate(graph)
        self.digest = S.T.digest(graph)
        need(self.digest == 'b7936d01748fa8e3d880f097b33257c6bc3b10aa038de2d2bd02ea9f9386ad9b',
             'Unadmitted source for this binding')
        nodes = {n['id']:n for n in graph['nodes']}
        self.writer, self.gather_node = nodes['s0025'], nodes['s0058']
        self.choice_node, self.prob_node = nodes['s0077'], nodes['s0016']
        need(self.writer['kind'] == 'conv2d' and self.writer['parameters'] == ['w0033','w0026']
             and self.writer['inputs'] == ['s0005'] and self.writer['shape'] == [80,8,8],
             'Wrong physical writer')
        need([n['id'] for n in graph['nodes'] if 'w0026' in n['parameters']] == ['s0025'],
             'Unaccounted physical bias alias')
        affected = {'s0025'}
        for node in graph['nodes']:
            if any(i in affected for i in node['inputs']):
                affected.add(node['id'])
        need(affected == {'s0025','s0058','s0077','s0016'}, 'Unaccounted downstream observer')
        need(self.gather_node['inputs'] == ['s0025'] and self.choice_node['inputs'] == ['s0058','s0079']
             and self.prob_node['inputs'] == ['s0058','s0079'], 'Incomplete ordered consumer binding')
        self.gather = tuple(self.gather_node['attrs']['indices'])
        self.temperature = self.prob_node['attrs']['temperature']
        self.bias = program.params['w0026']

    def acquire(self, items):
        need(self.S.T.digest(self.program.graph) == self.digest,
             'Source changed after policy admission')
        for key, packed in self.program.graph['parameters'].items():
            expected = self.S.array(packed).reshape(packed['shape'])
            actual = self.program.params[key]
            need(actual.dtype == expected.dtype and actual.shape == expected.shape
                 and actual.tobytes() == expected.tobytes(), 'Parameter changed after admission: '+key)
        traces, account = self.program.run(items, mode='stock')
        charts = []
        for item, trace in zip(items, traces, strict=True):
            pre = self.S.primitive(self.writer, [trace['s0005']], [self.program.params['w0033']])
            chart = Chart(pre.reshape(80,64), self.bias, self.gather,
                tuple(self.S.ordered(trace['s0079'], 1858)), (trace['s0040'],trace['s0044']),
                self.temperature, source=self.digest,
                original=','.join(map(str,item['choices'])), environment=self.environment)
            need(chart.raw.tobytes() == trace['s0025'].tobytes()
                 and chart.scores.tobytes() == trace['s0058'].tobytes(),
                 'Acquired pre-bias field does not recover parent')
            charts.append(chart)
        return charts, traces, account
