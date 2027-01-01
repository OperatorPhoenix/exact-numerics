"""Exact source-permutation incidences and complete threshold corrections.

These proof operations never evaluate a model or native numerical primitive.
An original is a single admitted choice, not a convex mixture of permutations.
Native operand congruence requires the complete ordered stencil, not just its
weighted sum. Source/native contacts and future obligations remain external.
"""
from fractions import Fraction as Q
import numpy as np

LAW = 'original-permutation-spatial-defect/v1'


def exchange(size, a, b):
    if not (type(size) is int and size > 0 and type(a) is int and type(b) is int
            and 0 <= a < size and 0 <= b < size):
        raise ValueError('Finite site exchange required')
    p = list(range(size)); p[a], p[b] = p[b], p[a]
    return p


def select_permutation(permutations, theta):
    if (len(theta) != len(permutations) or any(v not in (0, 1) for v in theta)
            or sum(theta) != 1):
        raise ValueError('One actual common original required; mixtures refused')
    p = list(permutations[theta.index(1)])
    if sorted(p) != list(range(len(p))):
        raise ValueError('Bijective site permutation required')
    return p


def shift(rows, cols, dr, dc):
    """S_delta x at (r,c) is x at (r+dr,c+dc), or the source padding zero."""
    if any(type(x) is not int for x in (rows, cols, dr, dc)) or min(rows, cols) < 1:
        raise ValueError('Integer stencil geometry required')
    s = np.zeros((rows*cols, rows*cols), dtype=np.int64)
    for r in range(rows):
        for c in range(cols):
            if 0 <= r+dr < rows and 0 <= c+dc < cols:
                s[r*cols+c, (r+dr)*cols+c+dc] = 1
    return s


def stencil_exchange(rows, cols, kernel, a, b):
    if type(kernel) is not int or kernel < 1 or kernel % 2 != 1:
        raise ValueError('Complete odd source kernel required')
    n = rows*cols; p = exchange(n, a, b)
    u = np.zeros(n, dtype=np.int64)
    if a != b:
        u[a], u[b] = 1, -1
    bad = np.zeros(n, dtype=bool); pieces = []
    for dr in range(-(kernel//2), kernel//2+1):
        for dc in range(-(kernel//2), kernel//2+1):
            s = shift(rows, cols, dr, dc)
            comm = s[:, p] - s[p, :]
            factored = np.outer(u, u @ s) - np.outer(s @ u, u)
            if not np.array_equal(comm, factored):
                raise AssertionError('PS-C incidence mismatch')
            mean_numerator = comm.sum(axis=0)
            if not np.array_equal(mean_numerator, -(s @ u).sum()*u):
                raise AssertionError('PS-E signed mean mismatch')
            sites = np.flatnonzero(np.any(comm != 0, axis=1)).tolist()
            bad[sites] = True
            rr, cc = np.nonzero(comm)
            pieces.append(dict(offset=[dr, dc], bad_rows=sites,
                commutator=[[int(r), int(c), int(comm[r, c])] for r, c in zip(rr, cc)],
                column_profile_difference=int((s @ u).sum())))
    return dict(exchange=[a, b], permutation=p, kernel=kernel,
                bad_rows=np.flatnonzero(bad).tolist(), pieces=pieces)


def propagate_defect(sites, stencil):
    """Conditional spatial support; shared gains/offsets must be the SAME."""
    n = len(stencil['permutation']); side = int(n**0.5)
    if side*side != n or any(type(x) is not int or not 0 <= x < n for x in sites):
        raise ValueError('Admitted square spatial support required')
    mark = np.zeros(n, dtype=np.int64); mark[list(sites)] = 1
    out = set(stencil['bad_rows'])
    for part in stencil['pieces']:
        s = shift(side, side, *part['offset'])
        out.update(np.flatnonzero(s @ mark).tolist())
    return sorted(out)


def crossing(reference, defect):
    """The exact convex ReLU correction, including the declared zero tie."""
    a, e = Q(reference), Q(defect)
    k = max(Q(0), -a-e) if a > 0 else max(Q(0), a+e)
    if max(Q(0), a+e)-max(Q(0), a) != int(a > 0)*e+k:
        raise AssertionError('PS-G crossing mismatch')
    return k
