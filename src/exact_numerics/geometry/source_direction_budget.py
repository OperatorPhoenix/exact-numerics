"""Exact scalar integration of ALREADY proved joint source-direction bounds.

This module does not establish source path, chart, event-completeness or native
correspondence premises. It integrates supplied bounds and preserves their
separate terms. No model execution, derivative nomination or optimization.
"""
from fractions import Fraction as Q
from .exact_affine_feasibility import number, need

LAW = 'complete-source-direction-budget/v1'


def interval(value):
    need(isinstance(value, (list, tuple)) and len(value) == 2,
         'Explicit lower and upper bounds required')
    lo, hi = map(number, value)
    need(lo <= hi, 'Reversed interval')
    return lo, hi


def scale(weight, value):
    a, b = weight * value[0], weight * value[1]
    return min(a, b), max(a, b)


def admitted(pieces, events, point):
    s = number(point)
    need(0 <= s <= 1, 'Unit comparison-path coordinate required')
    need(isinstance(pieces, (list, tuple)) and pieces, 'Complete density cover required')
    rows = []
    at = Q(0)
    for row in pieces:
        need(set(row) == {'left', 'right', 'density'}, 'Explicit density interval required')
        a, b = number(row['left']), number(row['right'])
        need(a == at and a < b <= 1, 'Gapped, overlapping or unordered density cover')
        rows.append((a, b, interval(row['density'])))
        at = b
    need(at == 1, 'Density cover does not reach the endpoint')
    jumps = []
    previous = Q(0)
    for row in events:
        need(set(row) == {'at', 'derivative_jump', 'value_jump', 'value_at_event'},
             'Every listed event needs a location and both jump contracts')
        t = number(row['at'])
        need(previous < t < 1, 'Merge coincident events in the whole comparison')
        need(row['value_at_event'] == 'right', 'Unpriced exceptional branch-tie value')
        jumps.append((t, interval(row['derivative_jump']), interval(row['value_jump'])))
        previous = t
    return s, rows, jumps


def finish(terms):
    lo = sum((v[0] for _, v in terms), Q(0))
    hi = sum((v[1] for _, v in terms), Q(0))
    return dict(law=LAW, bound=[str(lo), str(hi)],
                terms=[dict(role=k, bound=list(map(str, v))) for k, v in terms],
                arithmetic='exact rational integration of supplied scalar bounds',
                source_applicability_established=False,
                source_event_completeness_established=False,
                native_correspondence_established=False,
                original_choice_may_not_vary_between_terms=True)


def anchor(base, tangent, pieces, events, point, native_difference):
    """DC-G/H: lower density and jumps give the lower one-anchor budget."""
    s, rows, jumps = admitted(pieces, events, point)
    terms = [('anchor', interval(base)), ('directed_tangent', scale(s, interval(tangent)))]
    for j, (a, b, value) in enumerate(rows):
        b = min(b, s)
        if b > a:
            weight = s * (b-a) - (b*b-a*a) / 2
            terms.append((f'curvature:{j}', scale(weight, value)))
    for j, (t, derivative, value) in enumerate(jumps):
        if t <= s:
            terms.append((f'derivative_jump:{j}', scale(s-t, derivative)))
            terms.append((f'value_jump:{j}', value))
    terms.append(('native_difference', interval(native_difference)))
    return finish(terms)


def green(s, t):
    return min(s, t) * (1-max(s, t))


def green_integral(s, a, b):
    if b <= s:
        return (1-s) * (b*b-a*a) / 2
    if a >= s:
        return s * ((b-a) - (b*b-a*a) / 2)
    return ((1-s) * (s*s-a*a) / 2
            + s * ((b-s) - (b*b-s*s) / 2))


def chord(left, right, pieces, events, point, native_chord_difference):
    """DC-I: UPPER density and derivative jumps give the lower chord budget."""
    s, rows, jumps = admitted(pieces, events, point)
    terms = [('left_boundary', scale(1-s, interval(left))),
             ('right_boundary', scale(s, interval(right)))]
    for j, (a, b, value) in enumerate(rows):
        terms.append((f'curvature:{j}', scale(-green_integral(s, a, b), value)))
    for j, (t, derivative, value) in enumerate(jumps):
        terms.append((f'derivative_jump:{j}', scale(-green(s, t), derivative)))
        terms.append((f'value_jump:{j}', scale(Q(int(s >= t))-s, value)))
    terms.append(('native_chord_difference', interval(native_chord_difference)))
    return finish(terms)
