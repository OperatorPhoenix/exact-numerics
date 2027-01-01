"""Decide bias-uniform attention-row identification for finite rational key and value tables.

Each candidate sign vector must be attainable both as a mass-preserving, zero-write
perturbation and as the sign vector of an affine score on the fixed keys. The exact
mixed-affine solver supplies original-space witnesses or checked Farkas contradictions.
"""

from itertools import product

from exact_numerics.geometry import exact_affine_feasibility as affine


def _table(table, name):
    if not isinstance(table, (tuple, list)) or not table:
        raise ValueError(f"{name} requires a nonempty address roster")
    if not all(isinstance(row, (tuple, list)) for row in table):
        raise ValueError(f"{name} rows must be sequences")
    width = len(table[0])
    if any(len(row) != width for row in table):
        raise ValueError(f"{name} must be rectangular")
    return tuple(tuple(affine.number(x) for x in row) for row in table)


def _row(coefficients, strict):
    return {"coefficients": tuple(coefficients), "bias": 0, "strict": strict}


def _require_sign(coefficients, sign):
    if sign:
        return [_row([sign * x for x in coefficients], True)]
    return [_row(coefficients, False), _row([-x for x in coefficients], False)]


def _mixed_signs(n):
    # Zero total excludes patterns of one sign. Negating a witness lets its first
    # nonzero entry be positive. Generate those representatives directly.
    for first in range(n - 1):
        for rest in product((-1, 0, 1), repeat=n - first - 1):
            if -1 in rest:
                yield (0,) * first + (1,) + rest


def analyze(keys, values, *, pattern_budget=512, row_budget=20000, pair_budget=200000):
    """Classify equal-write identifiability for all common biases at these fixed tables.

    A witness is an exact sign match and implies a collision for some choice of
    common bias. Positive classification includes an exclusion for every candidate
    up to simultaneous sign reversal. Any undecided candidate keeps the result open.
    """
    keys = _table(keys, "keys")
    values = _table(values, "values")
    n = len(keys)
    if len(values) != n:
        raise ValueError("key and value address rosters must have the same size")
    if type(pattern_budget) is not int or pattern_budget < 0:
        raise ValueError("pattern_budget must be a nonnegative integer")
    if type(row_budget) is not int or row_budget <= 0 or type(pair_budget) is not int or pair_budget < 0:
        raise ValueError("row_budget must be positive and pair_budget nonnegative")
    options = {"row_budget": row_budget, "pair_budget": pair_budget}
    total_patterns = (3**n - 2 * 2**n + 1) // 2
    if total_patterns and pattern_budget == 0:
        return {"status": "UNRESOLVED", "total_patterns": total_patterns,
                "excluded": [], "undecided": [], "reason": "pattern budget"}
    fixed = _require_sign((1,) * n, 0)
    for coordinate in zip(*values, strict=True):
        fixed.extend(_require_sign(coordinate, 0))
    excluded, undecided = [], []
    for index, pattern in enumerate(_mixed_signs(n)):
        if index == pattern_budget:
            return {"status": "UNRESOLVED", "total_patterns": total_patterns,
                    "excluded": excluded, "undecided": undecided, "reason": "pattern budget"}
        key_rows = []
        for key, sign in zip(keys, pattern, strict=True):
            key_rows.extend(_require_sign((1, *key), sign))
        key_case = affine.certify(key_rows, len(keys[0]) + 1, **options)
        if key_case["status"] == "EMPTY":
            excluded.append({"pattern": pattern, "side": "keys", "receipt": key_case})
            continue
        value_rows = list(fixed)
        for i, sign in enumerate(pattern):
            axis = tuple(int(i == j) for j in range(n))
            value_rows.extend(_require_sign(axis, sign))
        value_case = affine.certify(value_rows, n, **options)
        if value_case["status"] == "EMPTY":
            excluded.append({"pattern": pattern, "side": "values", "receipt": value_case})
            continue
        if key_case["status"] == value_case["status"] == "FEASIBLE":
            return {"status": "COLLISION_FOR_SOME_BIAS", "pattern": pattern,
                    "affine_score": key_case["certificate"]["witness"],
                    "null_perturbation": value_case["certificate"]["witness"],
                    "key_receipt": key_case, "value_receipt": value_case}
        undecided.append({"pattern": pattern, "keys": key_case, "values": value_case})
    return {"status": "UNRESOLVED" if undecided else "IDENTIFIES_AT_EVERY_BIAS",
            "total_patterns": total_patterns, "excluded": excluded, "undecided": undecided}
