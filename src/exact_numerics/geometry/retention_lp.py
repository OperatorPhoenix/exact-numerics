"""Alternating convex polish: the Section 20.4 pipeline as a loop.

THE OBJECTIVE MATTERS.  Maximizing the *minimum* wall is the natural reading
of "common margin" and it is correct on a feasible packet: on the solved d16
table both phases return it unchanged at 1024/1024.  On an INFEASIBLE packet
it is catastrophic, because the minimax point is dominated by the walls that
cannot be paid and trades away everything else to buy a little on them.
Measured at the matching-19 endpoint, minimax collapsed 718/1024 to 64.  The
objective below is therefore the hinge -- minimize total violation of a unit
margin -- which charges failures separately rather than letting the worst wall
dominate. Decoder and potentials are left unbounded so the unit threshold stays
scale-meaningful.

The plain hinge is still not enough.  Its minimizer is free to be moderately
wrong everywhere rather than right on the cells already paid, and measured at
matching-19 it also collapsed 718 to 64.  So the phases RETAIN: every cell the
source already classifies is a hard constraint at unit margin, and slack is
allowed only on the cells that are currently wrong. That is Section 8's
retention discipline written as a linear packet. Floating LP feasibility is
not the receipt: literal protected-set inclusion is checked after materializing
every candidate.

Section 20.3 measured that at the right masks the value phase has ample room --
61x the discovered margin at the d16 solution's own chamber -- and Section 21.5
measured that gradient steps leave a saturated chamber immediately.  The
instrument that follows is not a better optimizer but an alternation of the two
convex phases the theory already proves:

  phase U : one declared mask and decoder fixed, maximize the common terminal
            margin over the potentials, subject to keeping every gate in the
            closure of its current side. Every wall is affine in (u, v) on
            that chart, so this is an LP.
  phase W : hidden table fixed, maximize the common margin over the decoder.
            This is Theorem 17.1's packet, convex and mask-free.

Phase U stays in the declared chart closure; a fresh literal read types any
gate-wall landing. Acceptance is never the LP value: a stage is taken only
when a fresh literal native read improves, preserves every previously-correct
cell, and introduces no new output-tie location.

This is an authorized candidate author.  Only a promoted dyadic endpoint that
passes an independent integer read is evidence.
"""

from __future__ import annotations

import numpy as np
try:
    from scipy.optimize import linprog
except ImportError:
    linprog = None  # type: ignore[assignment]
try:
    from scipy.sparse import coo_matrix
except ImportError:
    coo_matrix = None  # type: ignore[assignment]


from .facts import generate_facts  # noqa: F401  (re-exported for callers)
from .native import native_read


def hidden_tables(w_up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    width = w_up.shape[0]
    n = w_up.shape[1] // 2
    pre = w_up[:, :n].T[:, None, :] + w_up[:, n:].T[None, :, :]
    return pre, np.maximum(pre, 0.0)


def literal_argmax_and_tie_masks(
    w_up: np.ndarray,
    w_down: np.ndarray,
    relation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return presented-cell argmax-correct and output-tie masks.

    The first mask deliberately follows the ordinary literal ``argmax``
    convention; it is not called a strict-paid mask. The second mask keeps
    tie locations explicit so acceptance cannot relocate a pre-existing tie
    onto a new class-0 cell and count that tie-break as progress.
    """

    _, hidden = hidden_tables(w_up)
    rel = np.asarray(relation, dtype=np.int64)
    logits = hidden @ np.asarray(w_down).T
    presented = rel >= 0
    correct = presented & (logits.argmax(axis=2) == rel)
    row_max = np.max(logits, axis=2, keepdims=True)
    tied = presented & (np.sum(logits == row_max, axis=2) > 1)
    return correct, tied


def _validate_polish_carrier(
    *, w_up: np.ndarray, w_down: np.ndarray, facts
) -> None:
    """Require the native fact list and relation mask to name one carrier."""

    relation = np.asarray(facts.relation, dtype=np.int64)
    inputs = np.asarray(facts.inputs, dtype=np.int64)
    targets = np.asarray(facts.targets, dtype=np.int64)
    if relation.ndim != 2 or relation.shape[0] != relation.shape[1]:
        raise ValueError("facts.relation must be a square matrix")
    n = int(relation.shape[0])
    if inputs.ndim != 2 or inputs.shape[1] != 2:
        raise ValueError("facts.inputs must have shape (N, 2)")
    if targets.ndim != 1 or targets.shape[0] != inputs.shape[0]:
        raise ValueError("facts.targets must align one-for-one with facts.inputs")
    if np.any(inputs < 0) or np.any(inputs >= n):
        raise ValueError("facts.inputs contains a coordinate outside facts.relation")
    if np.unique(inputs, axis=0).shape[0] != inputs.shape[0]:
        raise ValueError("facts.inputs must not contain duplicate cells")
    presented = relation >= 0
    if int(np.count_nonzero(presented)) != inputs.shape[0]:
        raise ValueError(
            "facts.relation presented cells must equal the native fact list"
        )
    if not np.array_equal(relation[inputs[:, 0], inputs[:, 1]], targets):
        raise ValueError("facts.targets does not match facts.relation at facts.inputs")

    up = np.asarray(w_up)
    down = np.asarray(w_down)
    if up.ndim != 2 or up.shape[1] != 2 * n:
        raise ValueError("w_up must have shape (width, 2*relation_side)")
    width = int(up.shape[0])
    if down.shape != (width, width):
        raise ValueError("w_down must have shape (width, width)")
    if np.any(targets < 0) or np.any(targets >= width):
        raise ValueError("facts.targets contains a class outside the decoder")


def phase_u(
    *,
    w_up: np.ndarray,
    w_down: np.ndarray,
    relation: np.ndarray,
    correct_mask: np.ndarray,
    bound: float = 1.0,
) -> np.ndarray | None:
    """Retain every already-correct cell; pay down violation on the rest."""

    width = w_up.shape[0]
    n = w_up.shape[1] // 2
    pre, _ = hidden_tables(w_up)
    mask = pre > 0.0

    size = width * n
    correct = np.asarray(correct_mask, dtype=bool)
    loose = int((~correct & (relation >= 0)).sum())
    nvar = 2 * size + loose
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    index = 0
    slack_of: dict[tuple[int, int], int] = {}
    for a in range(n):
        for b in range(n):
            if relation[a, b] >= 0 and not correct[a, b]:
                slack_of[(a, b)] = len(slack_of)
    for a in range(n):
        for b in range(n):
            target = int(relation[a, b])
            if target < 0:
                continue
            active = np.flatnonzero(mask[a, b])
            slack = slack_of.get((a, b))
            for rival in range(width):
                if rival == target:
                    continue
                coefficient = w_down[target, active] - w_down[rival, active]
                for unit, weight in zip(active, coefficient):
                    if weight == 0.0:
                        continue
                    rows.append(index)
                    cols.append(unit * n + a)
                    vals.append(-float(weight))
                    rows.append(index)
                    cols.append(size + unit * n + b)
                    vals.append(-float(weight))
                if slack is not None:
                    rows.append(index)
                    cols.append(2 * size + slack)
                    vals.append(-1.0)
                index += 1
    wall_rows = index
    # Gate consistency keeps every preactivation on its present side.
    for a in range(n):
        for b in range(n):
            for unit in range(width):
                sign = -1.0 if mask[a, b, unit] else 1.0
                rows.append(index)
                cols.append(unit * n + a)
                vals.append(sign)
                rows.append(index)
                cols.append(size + unit * n + b)
                vals.append(sign)
                index += 1

    matrix = coo_matrix((vals, (rows, cols)), shape=(index, nvar)).tocsr()
    upper = np.zeros(index)
    upper[:wall_rows] = -1.0
    objective = np.concatenate((np.zeros(2 * size), np.ones(loose)))
    result = linprog(
        objective,
        A_ub=matrix,
        b_ub=upper,
        bounds=[(None, None)] * (2 * size) + [(0.0, None)] * loose,
        method="highs",
    )
    if result.status != 0:
        return None
    return np.concatenate(
        (
            result.x[:size].reshape(width, n),
            result.x[size : 2 * size].reshape(width, n),
        ),
        axis=1,
    )


def phase_w(
    *,
    w_up: np.ndarray,
    relation: np.ndarray,
    correct_mask: np.ndarray,
    bound: float = 1.0,
) -> np.ndarray | None:
    """Theorem 17.1's packet, retaining every already-correct cell."""

    width = w_up.shape[0]
    n = w_up.shape[1] // 2
    _, hidden = hidden_tables(w_up)

    correct = np.asarray(correct_mask, dtype=bool)
    loose = int((~correct & (relation >= 0)).sum())
    nvar = width * width + loose
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    index = 0
    slack_of: dict[tuple[int, int], int] = {}
    for a in range(n):
        for b in range(n):
            if relation[a, b] >= 0 and not correct[a, b]:
                slack_of[(a, b)] = len(slack_of)
    for a in range(n):
        for b in range(n):
            target = int(relation[a, b])
            if target < 0:
                continue
            activation = hidden[a, b]
            support = np.flatnonzero(activation)
            slack = slack_of.get((a, b))
            for rival in range(width):
                if rival == target:
                    continue
                for unit in support:
                    rows.append(index)
                    cols.append(target * width + unit)
                    vals.append(-float(activation[unit]))
                    rows.append(index)
                    cols.append(rival * width + unit)
                    vals.append(float(activation[unit]))
                if slack is not None:
                    rows.append(index)
                    cols.append(width * width + slack)
                    vals.append(-1.0)
                index += 1

    matrix = coo_matrix((vals, (rows, cols)), shape=(index, nvar)).tocsr()
    objective = np.concatenate((np.zeros(width * width), np.ones(loose)))
    result = linprog(
        objective,
        A_ub=matrix,
        b_ub=-np.ones(index),
        bounds=[(None, None)] * (width * width) + [(0.0, None)] * loose,
        method="highs",
    )
    if result.status != 0:
        return None
    return result.x[: width * width].reshape(width, width)


def polish(
    *,
    w_up: np.ndarray,
    w_down: np.ndarray,
    facts,
    rounds: int,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Alternate the convex phases under literal retention and tie-location gates."""

    _validate_polish_carrier(w_up=w_up, w_down=w_down, facts=facts)
    best_up, best_down = w_up.copy(), w_down.copy()
    read = native_read(facts.inputs, facts.targets, best_up, best_down)
    best = read.correct
    best_ties = read.tie_count
    best_correct_mask, best_tie_mask = literal_argmax_and_tie_masks(
        best_up, best_down, facts.relation
    )
    history = [
        {
            "round": 0,
            "phase": "source",
            "correct": best,
            "ties": best_ties,
            "retained": True,
            "no_new_ties": True,
            "accepted": True,
        }
    ]
    if verbose:
        print(f"  source: {best}/{read.total}")

    for step in range(1, rounds + 1):
        for name, candidate in (
            (
                "W",
                lambda: (
                    best_up,
                    phase_w(
                        w_up=best_up,
                        relation=facts.relation,
                        correct_mask=correct_mask,
                    ),
                ),
            ),
            (
                "U",
                lambda: (
                    phase_u(
                        w_up=best_up,
                        w_down=best_down,
                        relation=facts.relation,
                        correct_mask=correct_mask,
                    ),
                    best_down,
                ),
            ),
        ):
            # A phase accepted earlier in this same round becomes the new
            # literal source immediately.  Refresh the protected set before
            # constructing and checking the next phase; otherwise phase U
            # could trade away a cell just paid by phase W (or conversely).
            correct_mask = best_correct_mask
            up, down = candidate()
            if up is None or down is None:
                continue
            fresh = native_read(facts.inputs, facts.targets, up, down)
            fresh_correct_mask, fresh_tie_mask = literal_argmax_and_tie_masks(
                up, down, facts.relation
            )
            retained = bool(np.all(fresh_correct_mask[correct_mask]))
            no_new_ties = bool(np.all(~fresh_tie_mask | best_tie_mask))
            accepted = bool(
                fresh.correct > best
                and retained
                and no_new_ties
            )
            history.append(
                {
                    "round": step,
                    "phase": name,
                    "correct": fresh.correct,
                    "ties": fresh.tie_count,
                    "retained": retained,
                    "no_new_ties": no_new_ties,
                    "accepted": accepted,
                }
            )
            # A cell whose activation vector is entirely zero has all-zero
            # logits, so argmax awards it to class 0 and the native count calls
            # it correct.  That is a tie-break artifact, not a paid cell, and the
            # LP will happily manufacture it. A count-only guard can still move
            # an old tie onto a new class-0 cell, so acceptance forbids every new
            # tie location.
            if accepted:
                best, best_ties = fresh.correct, fresh.tie_count
                best_up, best_down = up, down
                best_correct_mask = fresh_correct_mask
                best_tie_mask = fresh_tie_mask
                if verbose:
                    print(
                        f"  round {step} phase {name}: {best}/{fresh.total} "
                        f"ACCEPTED (ties {fresh.tie_count})"
                    )
            elif verbose:
                print(
                    f"  round {step} phase {name}: {fresh.correct} "
                    f"ties {fresh.tie_count} (kept {best})"
                )
        if best == facts.targets.size:
            break
    return best_up, best_down, history


