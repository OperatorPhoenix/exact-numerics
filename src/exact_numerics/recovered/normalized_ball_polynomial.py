# TAKEN IN, BYTE FOR BYTE, FROM CODEX (lane FK, track S, 2026-11-02). Everything below the line of dashes is Codex's
# exact rational sign-cover reader, unchanged: source commit 20d492ceb9 (branch codex/normalized-quartic-law), path
# tools/atlas_tools/construct/normalized_ball_polynomial.py, git blob ab926d764c1ae82ac12896815196193506f3f62b, sha256
# 1a142394ad90d89464ad0f0232dcdfcad66c566eff5b01621916399f24b9303f (the bytes after the dashed line; the gate
# `--recovered-readout-check` recomputes it). Its mathematics is Codex's NQ (NormalizedQuartic{Core,Scale,Rule,Ball}.lean,
# PolynomialSignCover.lean at 20d492ceb9) deciding NR (NormalizedReadBall.threshold_iff / strict_threshold_iff at
# 9a6774be2e). Its exact SymPy QQ root isolation is a NAMED DEPENDENCY (SymPy 1.14.0 at intake); every certificate
# records the backend string. The kernel's consumer is `recovered/readout.py` (`funnel_ball`, `ball_read`).
# ----------------------------------------------------------------------------------------------------------------------
"""Exact rational sign-cover certificate for the complete normalized ball read.

Mathematics: NormalizedQuartic{Core,Scale,Rule,Ball}.lean and
PolynomialSignCover.lean. Trust: SymPy's exact QQ root algorithms (not a
Lean-extracted isolator). Inputs bind an enclosing ball, not source reachability.
Native errors, all-rival aggregation and subsequent state remain caller duties.
"""
from fractions import Fraction
try:
    import sympy as S
except ImportError:
    S = None  # type: ignore[assignment]

LAW = 'normalized-ball-polynomial/v1'
PARAMETERS = ('B', 'P', 'R', 'r', 'D', 'epsilon', 'b', 'c')
NAMES = ('z', 'Q', 'Q-H', 'K', 'J', 'V')
Z = None if S is None else S.Symbol('z')


def _q(value):
    if isinstance(value, (float, bool)):
        raise ValueError('Use an exact integer or rational string; decode native values explicitly')
    try:
        q = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError('Invalid exact rational') from exc
    return S.Rational(q.numerator, q.denominator)


def _parameters(values):
    if set(values) != set(PARAMETERS):
        raise ValueError('Exact source-ball parameters required')
    p = {k: _q(values[k]) for k in PARAMETERS}
    B, P, R, r, D, eps, _, _ = (p[k] for k in PARAMETERS)
    if not (B >= 0 and R >= 0 and r >= 0 and D > 0 and D.q == 1 and eps > 0):
        raise ValueError('Invalid source-ball/normalization premises')
    if B*R-P**2 < 0:
        raise ValueError('Incompatible shared reference Gram data')
    return p


def _polynomials(p):
    B, P, R, r, D, eps, b, c = (p[k] for k in PARAMETERS)
    H, F, tau = B*R-P**2, D*B, c-b
    Q = B*r**2-(Z-P)**2
    K = F*Z**2-tau**2*(F*eps+Z**2+H+Q)
    J = K**2-4*tau**4*H*Q
    V = tau**2*(F*eps+Z**2)-F*Z**2
    ps = tuple(S.Poly(v, Z, domain=S.QQ) for v in (Z, Q, Q-H, K, J, V))
    product = S.Poly(1, Z, domain=S.QQ)
    for poly in ps:
        if not poly.is_zero:
            product *= poly
    return ps, product.sqf_part().monic(), tau


def _sign(x):
    return int(bool(x > 0))-int(bool(x < 0))


def _holds(signs, tau, strict):
    z, _, qh, k, j, v = signs
    good = (lambda s: s > 0) if strict else (lambda s: s >= 0)
    if tau > 0:
        return good(z) and good(k) and good(j)
    if tau == 0:
        return good(z)
    if z >= 0:
        return True
    if qh >= 0:
        return good(v)
    return good(-k) and good(j)


def _check_roots(g, roots):
    if int(g.count_roots(-S.oo, S.oo)) != len(roots):
        raise ValueError('Incomplete real-root cover')
    for i, (lo, hi) in enumerate(roots):
        if lo > hi or (i and roots[i-1][1] >= lo):
            raise ValueError('Root intervals must be ordered and strictly disjoint')
        if lo == hi:
            if g.eval(lo) != 0:
                raise ValueError('Invalid rational root')
        elif g.eval(lo) == 0 or g.eval(hi) == 0 or g.count_roots(lo, hi) != 1:
            raise ValueError('Invalid exact isolating interval')


def _isolate(g):
    # Repeat isolation only if rational interval endpoints still touch.
    # A bounded refusal remains a failure, never an approximate certificate.
    for attempt in range(64):
        eps = None if attempt == 0 else S.Rational(1, 16**attempt)
        pairs = g.intervals(eps=eps)
        if any(mult != 1 for _, mult in pairs):
            raise ValueError('Square-free isolator returned repeated roots')
        roots = [tuple(bounds) for bounds, _ in pairs]
        try:
            _check_roots(g, roots)
        except ValueError:
            continue
        return roots, attempt+1
    raise ValueError('Exact root separation did not complete within its declared bound')


def _rows(ps, g, roots, tau, strict):
    rows = []
    # Each open cell is between actual algebraic roots, not between the
    # rational interval endpoints. The rational gap supplies a witness in it.
    witnesses = ([roots[0][0]-1] if roots else [S.Rational(0)])
    witnesses += [(roots[i-1][1]+roots[i][0])/2 for i in range(1, len(roots))]
    if roots:
        witnesses += [roots[-1][1]+1]
    for i, witness in enumerate(witnesses):
        signs = [_sign(poly.eval(witness)) for poly in ps]
        rows.append(dict(kind='open-cell', index=i, witness=str(witness), signs=signs,
                         admitted=signs[1] >= 0, predicate=_holds(signs, tau, strict)))
    for i, (lo, hi) in enumerate(roots):
        signs = []
        for poly in ps:
            if poly.is_zero:
                sg = 0
            elif lo == hi:
                sg = _sign(poly.eval(lo))
            elif g.gcd(poly).count_roots(lo, hi) == 1:
                sg = 0
            else:
                # All poly's roots are roots of g; the sole g-root is not
                # one of poly's. Thus the midpoint has the exact root sign.
                sg = _sign(poly.eval((lo+hi)/2))
            signs.append(sg)
        rows.append(dict(kind='root', index=i, signs=signs, admitted=signs[1] >= 0,
                         predicate=_holds(signs, tau, strict)))
    return rows


def certify(parameters, *, strict=False):
    """Produce a complete sign certificate, including a certified negative result.

    A negative row concerns the enclosing ball, not an authenticated source
    counterexample. For exact ball equivalence the carrier must admit the
    perpendicular unit in NormalizedReadBall; this API does not assert it.
    """
    if type(strict) is not bool:
        raise ValueError('strict must be Boolean')
    p = _parameters(parameters)
    out = dict(law=LAW, backend=f'sympy/{S.__version__}/QQ',
               parameters={k: str(p[k]) for k in PARAMETERS}, strict=strict)
    if p['B'] == 0:
        out.update(kind='constant', threshold_holds=bool(p['b'] > p['c'] if strict else p['b'] >= p['c']))
        return out
    ps, g, tau = _polynomials(p)
    roots, attempts = _isolate(g)
    rows = _rows(ps, g, roots, tau, strict)
    out.update(kind='sign-cover', polynomials={k: [str(c) for c in poly.all_coeffs()]
                                               for k, poly in zip(NAMES, ps)},
               product=[str(c) for c in g.all_coeffs()],
               roots=[[str(lo), str(hi)] for lo, hi in roots],
               isolation_attempts=attempts, rows=rows,
               threshold_holds=all(row['predicate'] for row in rows if row['admitted']))
    return out


def verify(certificate, expected_parameters, *, strict=False):
    """Recheck exact cover and signs against explicitly supplied source bindings.

    This verifies the serialized certificate using the same declared exact
    arithmetic dependency. It is not an independent implementation of SymPy.
    """
    p = _parameters(expected_parameters)
    if type(strict) is not bool or certificate.get('strict') is not strict:
        raise ValueError('Strict/weak observation contract changed')
    if certificate.get('law') != LAW or certificate.get('backend') != f'sympy/{S.__version__}/QQ':
        raise ValueError('Unrecognized method/arithmetic backend')
    if certificate.get('parameters') != {k: str(p[k]) for k in PARAMETERS}:
        raise ValueError('Source bindings changed')
    if p['B'] == 0:
        if certificate != certify(expected_parameters, strict=strict):
            raise ValueError('Invalid constant certificate')
    else:
        if certificate.get('kind') != 'sign-cover':
            raise ValueError('Sign cover required')
        ps, g, tau = _polynomials(p)
        if certificate.get('polynomials') != {k: [str(c) for c in poly.all_coeffs()] for k, poly in zip(NAMES, ps)}:
            raise ValueError('Polynomial binding changed')
        if certificate.get('product') != [str(c) for c in g.all_coeffs()]:
            raise ValueError('Root product changed')
        try:
            roots = [tuple(_q(x) for x in bounds) for bounds in certificate['roots']]
            if any(len(bounds) != 2 for bounds in roots):
                raise ValueError('Malformed interval')
            _check_roots(g, roots)
        except (KeyError, TypeError) as exc:
            raise ValueError('Malformed root cover') from exc
        rows = _rows(ps, g, roots, tau, strict)
        if certificate.get('rows') != rows:
            raise ValueError('Sign/coverage rows changed')
        holds = all(row['predicate'] for row in rows if row['admitted'])
        if certificate.get('threshold_holds') is not holds:
            raise ValueError('Invalid threshold verdict')
    return dict(verified=True, threshold_holds=certificate['threshold_holds'],
                scope='complete enclosing-ball threshold under the declared geometric premises',
                actual_source_reachability=False, native_correspondence=False)
