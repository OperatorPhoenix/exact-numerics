"""Witness-local symbolic colored actions from an exact support DAG.

Projection of a support function onto

``x(p,q) = sum_i base_forms[i](p) e_i + q * axis``

is a convex piecewise-affine function of ``q`` whose slopes are rational
constants and whose intercepts are rational linear forms in ``p``.  This
module propagates those symbolic line envelopes through Minkowski sums and
convex hulls while recording every witness-local comparison covector.  The
result is a native colored action schema from the compact support program;
no recurrent activation chart or ambient support vertex set is formed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterable, Sequence

from .dc_support import (
    ColoredSupportClassifier,
    DCSupportRefusal,
    DCSupportResidual,
    SupportArena,
    TargetIndicatorSupportClassifier,
)
from .exact_polyhedral import canonical_oriented_row_nd


ExactRow = tuple[Fraction, ...]


@dataclass(frozen=True)
class SymbolicSupportLine:
    slope: Fraction
    intercept: ExactRow


@dataclass(frozen=True)
class SymbolicSupportEnvelope:
    lines: tuple[SymbolicSupportLine, ...]
    starts: tuple[ExactRow | None, ...]


@dataclass(frozen=True)
class SymbolicColoredSegment:
    lower: ExactRow | None
    upper: ExactRow | None
    slope: Fraction
    intercept: ExactRow
    color: int


@dataclass(frozen=True)
class SymbolicActionInterval:
    lower: ExactRow | None
    upper: ExactRow | None
    color: int


@dataclass(frozen=True)
class SymbolicColoredSupportAction:
    axis: ExactRow
    base_forms: tuple[ExactRow, ...]
    witness: ExactRow
    conditions: tuple[ExactRow, ...]
    class_envelopes: tuple[SymbolicSupportEnvelope, ...]
    raw_segments: tuple[SymbolicColoredSegment, ...]
    action_segments: tuple[SymbolicActionInterval, ...]
    projected_node_envelopes: int
    maximum_node_lines: int
    reused_node_envelopes: int = 0
    recomputed_node_envelopes: int = 0
    recomputed_node_ids: tuple[int, ...] = ()
    recomputed_colored_envelope: bool = False
    node_conditions: tuple[ExactRow, ...] = ()
    colored_conditions: tuple[ExactRow, ...] = ()
    upstream_conditions: tuple[ExactRow, ...] = ()
    final_hull_conditions: tuple[ExactRow, ...] = ()


@dataclass(frozen=True)
class SymbolicTargetIndicatorBoundary:
    """One target/rest action boundary with exact ambient validity forms."""

    endpoint_form: ExactRow
    tied_value_form: ExactRow
    lower_group: int
    upper_group: int
    coefficient: int
    lower_line: SymbolicSupportLine
    upper_line: SymbolicSupportLine


@dataclass(frozen=True)
class SymbolicTargetIndicatorAction:
    """One witness-local target action emitted by the grouped support DAG."""

    support_action: SymbolicColoredSupportAction
    target: int
    target_group: int
    intervals: tuple[SymbolicActionInterval, ...]
    boundaries: tuple[SymbolicTargetIndicatorBoundary, ...]


@dataclass(frozen=True)
class SymbolicFixedClassAction:
    """One terminal colored action over immutable class envelopes."""

    axis: ExactRow
    base_forms: tuple[ExactRow, ...]
    witness: ExactRow
    conditions: tuple[ExactRow, ...]
    raw_segments: tuple[SymbolicColoredSegment, ...]
    action_segments: tuple[SymbolicActionInterval, ...]
    recomputed_colored_envelope: bool


@dataclass(frozen=True)
class SymbolicSupportPrefixState:
    """One exact witness-local packet for selected support-DAG prefix roots."""

    axis: ExactRow
    base_forms: tuple[ExactRow, ...]
    witness: ExactRow
    root_ids: tuple[int, ...]
    root_envelopes: tuple[SymbolicSupportEnvelope, ...]
    conditions: tuple[ExactRow, ...]
    projected_node_envelopes: int
    maximum_node_lines: int
    reused_node_envelopes: int
    recomputed_node_envelopes: int
    recomputed_node_ids: tuple[int, ...]


@dataclass(frozen=True)
class SymbolicSupportRootState:
    """Exact upper envelopes of an explicit finite root-line library."""

    axis: ExactRow
    base_forms: tuple[ExactRow, ...]
    witness: ExactRow
    root_ids: tuple[int, ...]
    root_envelopes: tuple[SymbolicSupportEnvelope, ...]
    root_conditions: tuple[tuple[ExactRow, ...], ...]
    conditions: tuple[ExactRow, ...]
    candidate_lines: int
    maximum_root_lines: int


@dataclass(frozen=True)
class SymbolicFixedClassFaceGerm:
    """The first fixed-class decision schema reached from one face side."""

    action: SymbolicFixedClassAction
    face_point: ExactRow
    witness: ExactRow
    refinement_steps: int
    face_zero_conditions: tuple[ExactRow, ...]


@dataclass(frozen=True)
class SymbolicSupportFaceGerm:
    """The first exact support-action schema reached from one face side.

    A finite step across a schema facet can cross comparison walls which are
    authored only after the first branch changes.  ``refinement_steps`` moves
    the witness back toward the face until every condition of the returned
    schema is nonnegative on that face.  The resulting segment therefore
    contains no hidden intermediate support schema.
    """

    action: SymbolicColoredSupportAction
    face_point: ExactRow
    witness: ExactRow
    refinement_steps: int
    face_zero_conditions: tuple[ExactRow, ...]


@dataclass(frozen=True)
class SymbolicSupportSegmentWalk:
    """Every exact support-action schema met on one rational segment."""

    start: ExactRow
    endpoint: ExactRow
    germs: tuple[SymbolicSupportFaceGerm, ...]
    boundary_parameters: tuple[Fraction, ...]
    boundary_points: tuple[ExactRow, ...]


class _Collector:
    def __init__(self, witness: ExactRow) -> None:
        self.witness = witness
        self.conditions: set[ExactRow] = set()
        self._values: dict[ExactRow, Fraction] = {}
        self._primitive: dict[ExactRow, ExactRow] = {}

    def value(self, row: ExactRow) -> Fraction:
        found = self._values.get(row)
        if found is not None:
            return found
        result = sum(
            (a * b for a, b in zip(row, self.witness, strict=True)),
            Fraction(0),
        )
        self._values[row] = result
        return result

    def positive(self, row: ExactRow) -> bool:
        if not any(row):
            return False
        primitive = self._primitive.get(row)
        if primitive is None:
            primitive = canonical_oriented_row_nd(row, dimension=len(row))
            self._primitive[row] = primitive
        value = self.value(primitive)
        if value == 0:
            raise DCSupportResidual("the symbolic support witness lies on an action wall")
        self.conditions.add(primitive if value > 0 else _negate(primitive))
        return value > 0


@dataclass(frozen=True)
class _EnvelopeCache:
    envelope: SymbolicSupportEnvelope
    conditions: tuple[ExactRow, ...]
    child_versions: tuple[int, ...]
    version: int


@dataclass(frozen=True)
class _ColoredEnvelopeCache:
    envelope: SymbolicSupportEnvelope
    colors: tuple[int | None, ...]
    conditions: tuple[ExactRow, ...]
    child_versions: tuple[int, ...]


def _zero(dimension: int) -> ExactRow:
    return (Fraction(0),) * dimension


def _add(left: ExactRow, right: ExactRow) -> ExactRow:
    return tuple(a + b for a, b in zip(left, right, strict=True))


def _subtract(left: ExactRow, right: ExactRow) -> ExactRow:
    return tuple(a - b for a, b in zip(left, right, strict=True))


def _negate(row: ExactRow) -> ExactRow:
    return tuple(-value for value in row)


def _scale(value: Fraction, row: ExactRow) -> ExactRow:
    return tuple(value * item for item in row)


def _line_scale(line: SymbolicSupportLine, value: Fraction) -> SymbolicSupportLine:
    return SymbolicSupportLine(value * line.slope, _scale(value, line.intercept))


def _crossing(left: SymbolicSupportLine, right: SymbolicSupportLine) -> ExactRow:
    denominator = right.slope - left.slope
    if denominator <= 0:
        raise DCSupportResidual("symbolic support slopes are not strictly ordered")
    return _scale(Fraction(1, 1) / denominator, _subtract(left.intercept, right.intercept))


def _ordered_forms(
    forms: Iterable[ExactRow],
    collector: _Collector,
) -> tuple[ExactRow, ...]:
    packet = tuple(sorted(set(forms), key=lambda row: (collector.value(row), row)))
    for left, right in zip(packet, packet[1:]):
        difference = _subtract(right, left)
        if not collector.positive(difference):
            raise DCSupportResidual("one symbolic support breakpoint order reversed")
    return packet


def _upper_envelope(
    offered: Iterable[tuple[SymbolicSupportLine, int | None]],
    collector: _Collector,
) -> tuple[SymbolicSupportEnvelope, tuple[int | None, ...]]:
    best: dict[Fraction, tuple[SymbolicSupportLine, int | None]] = {}
    for line, color in offered:
        found = best.get(line.slope)
        if found is None:
            best[line.slope] = (line, color)
            continue
        prior, prior_color = found
        difference = _subtract(line.intercept, prior.intercept)
        if not any(difference):
            if color is not None and (prior_color is None or color < prior_color):
                best[line.slope] = (line, color)
        elif collector.positive(difference):
            best[line.slope] = (line, color)
    if not best:
        raise DCSupportRefusal("a symbolic support envelope is empty")

    stack: list[SymbolicSupportLine] = []
    colors: list[int | None] = []
    starts: list[ExactRow | None] = []
    for _slope, (line, color) in sorted(best.items()):
        start = None
        while stack:
            candidate = _crossing(stack[-1], line)
            previous = starts[-1]
            if previous is None or collector.positive(_subtract(candidate, previous)):
                start = candidate
                break
            stack.pop()
            colors.pop()
            starts.pop()
        if not stack:
            start = None
        stack.append(line)
        colors.append(color)
        starts.append(start)
    if starts[0] is not None:
        raise DCSupportResidual("a symbolic support envelope lost its negative tail")
    for left, right in zip(starts[1:], starts[2:]):
        if left is None or right is None or collector.value(left) >= collector.value(right):
            raise DCSupportResidual("a symbolic support envelope has invalid breakpoints")
    return SymbolicSupportEnvelope(tuple(stack), tuple(starts)), tuple(colors)


def _scale_envelope(
    envelope: SymbolicSupportEnvelope,
    coefficient: Fraction,
) -> SymbolicSupportEnvelope:
    if coefficient <= 0:
        raise DCSupportRefusal("a symbolic support scale must be positive")
    return SymbolicSupportEnvelope(
        tuple(_line_scale(line, coefficient) for line in envelope.lines),
        envelope.starts,
    )


def _active_line_at(
    envelope: SymbolicSupportEnvelope,
    start: ExactRow | None,
    collector: _Collector,
) -> SymbolicSupportLine:
    if start is None:
        return envelope.lines[0]
    value = collector.value(start)
    index = 0
    for candidate, boundary in enumerate(envelope.starts[1:], start=1):
        if boundary is None or collector.value(boundary) > value:
            break
        index = candidate
    return envelope.lines[index]


def _sum_envelopes(
    left: SymbolicSupportEnvelope,
    right: SymbolicSupportEnvelope,
    collector: _Collector,
) -> SymbolicSupportEnvelope:
    breaks = _ordered_forms(
        (
            start
            for start in left.starts[1:] + right.starts[1:]
            if start is not None
        ),
        collector,
    )
    lines = []
    for start in (None,) + breaks:
        first = _active_line_at(left, start, collector)
        second = _active_line_at(right, start, collector)
        lines.append(
            SymbolicSupportLine(
                first.slope + second.slope,
                _add(first.intercept, second.intercept),
            )
        )
    envelope, _colors = _upper_envelope(((line, None) for line in lines), collector)
    return envelope


def _leaf_line(
    row: ExactRow,
    axis: ExactRow,
    base_forms: tuple[ExactRow, ...],
) -> SymbolicSupportLine:
    slope = sum((a * b for a, b in zip(row, axis, strict=True)), Fraction(0))
    gap_dimension = len(base_forms[0])
    intercept = tuple(
        sum(
            (
                row[coordinate] * base_forms[coordinate][index]
                for coordinate in range(len(row))
            ),
            Fraction(0),
        )
        for index in range(gap_dimension)
    )
    return SymbolicSupportLine(slope, intercept)


def _merge_action_segments(
    segments: tuple[SymbolicColoredSegment, ...],
) -> tuple[SymbolicActionInterval, ...]:
    merged: list[SymbolicActionInterval] = []
    for segment in segments:
        if merged and merged[-1].color == segment.color:
            prior = merged[-1]
            if prior.upper != segment.lower:
                raise DCSupportResidual("adjacent symbolic color segments do not meet")
            merged[-1] = SymbolicActionInterval(
                prior.lower,
                segment.upper,
                prior.color,
            )
        else:
            merged.append(SymbolicActionInterval(segment.lower, segment.upper, segment.color))
    return tuple(merged)


class SymbolicSupportPrefixCompiler:
    """Incrementally compile only a topological prefix of a support DAG.

    The selected roots must be nodes of one arena.  Because support nodes are
    interned in topological order, compiling through the largest root owns all
    of their dependencies while leaving every later recurrent block and the
    terminal colored hull untouched.
    """

    def __init__(
        self,
        arena: SupportArena,
        roots: Sequence[int],
        *,
        axis: Sequence[Any],
        base_forms: Sequence[Sequence[Any]],
    ) -> None:
        direction = tuple(Fraction(value) for value in axis)
        forms = tuple(tuple(Fraction(value) for value in row) for row in base_forms)
        root_ids = tuple(int(root) for root in roots)
        if (
            len(direction) != arena.dimension
            or len(forms) != arena.dimension
            or not forms
            or not forms[0]
            or any(len(row) != len(forms[0]) for row in forms)
            or not root_ids
            or len(set(root_ids)) != len(root_ids)
            or any(not 0 <= root < len(arena.nodes) for root in root_ids)
        ):
            raise DCSupportRefusal("the symbolic support prefix compiler is ill-typed")
        self.arena = arena
        self.roots = root_ids
        self.direction = direction
        self.forms = forms
        self.gap_dimension = len(forms[0])
        self.last_node = max(root_ids)
        self._nodes: list[_EnvelopeCache | None] = [None] * (self.last_node + 1)
        self._next_version = 1

    @staticmethod
    def _conditions_hold(
        conditions: tuple[ExactRow, ...],
        witness: ExactRow,
        values: dict[ExactRow, Fraction],
    ) -> bool:
        for row in conditions:
            value = values.get(row)
            if value is None:
                value = sum(
                    (a * b for a, b in zip(row, witness, strict=True)),
                    Fraction(0),
                )
                values[row] = value
            if value <= 0:
                return False
        return True

    def compile(self, witness: Sequence[Any]) -> SymbolicSupportPrefixState:
        point = tuple(Fraction(value) for value in witness)
        if len(point) != self.gap_dimension:
            raise DCSupportRefusal("the symbolic support prefix witness has the wrong dimension")
        zero_line = SymbolicSupportLine(Fraction(0), _zero(self.gap_dimension))
        zero = SymbolicSupportEnvelope((zero_line,), (None,))
        versions: list[int] = []
        values: dict[ExactRow, Fraction] = {}
        reused = 0
        recomputed = 0
        recomputed_ids: list[int] = []
        maximum_lines = 0

        for identifier, node in enumerate(self.arena.nodes[: self.last_node + 1]):
            child_ids = (
                tuple(child for _coefficient, child in node.terms)
                if node.kind == "sum"
                else tuple(node.children) if node.kind == "hull" else ()
            )
            child_versions = tuple(versions[child] for child in child_ids)
            prior = self._nodes[identifier]
            if (
                prior is not None
                and prior.child_versions == child_versions
                and self._conditions_hold(prior.conditions, point, values)
            ):
                current = prior
                reused += 1
            else:
                collector = _Collector(point)
                if node.kind == "leaf":
                    envelope = SymbolicSupportEnvelope(
                        (_leaf_line(node.row, self.direction, self.forms),),
                        (None,),
                    )
                elif node.kind == "sum":
                    envelope = zero
                    for coefficient, child in node.terms:
                        child_cache = self._nodes[child]
                        if child_cache is None:  # pragma: no cover - topological invariant
                            raise DCSupportResidual("one prefix support child is absent")
                        envelope = _sum_envelopes(
                            envelope,
                            _scale_envelope(child_cache.envelope, coefficient),
                            collector,
                        )
                elif node.kind == "hull":
                    envelope, _colors = _upper_envelope(
                        (
                            (line, None)
                            for child in node.children
                            for line in self._nodes[child].envelope.lines  # type: ignore[union-attr]
                        ),
                        collector,
                    )
                else:  # pragma: no cover - construction invariant
                    raise DCSupportResidual("one prefix support node has an unknown kind")
                conditions = tuple(sorted(collector.conditions))
                version = (
                    prior.version
                    if prior is not None and prior.envelope == envelope
                    else self._next_version
                )
                if prior is None or prior.envelope != envelope:
                    self._next_version += 1
                current = _EnvelopeCache(
                    envelope=envelope,
                    conditions=conditions,
                    child_versions=child_versions,
                    version=version,
                )
                self._nodes[identifier] = current
                recomputed += 1
                recomputed_ids.append(identifier)
            versions.append(current.version)
            maximum_lines = max(maximum_lines, len(current.envelope.lines))

        root_caches = tuple(self._nodes[root] for root in self.roots)
        if any(cache is None for cache in root_caches):  # pragma: no cover
            raise DCSupportResidual("one requested prefix root is absent")
        conditions = tuple(
            sorted(
                {
                    row
                    for cache in self._nodes
                    if cache is not None
                    for row in cache.conditions
                }
            )
        )
        if not self._conditions_hold(conditions, point, values):
            raise DCSupportResidual("one prefix support condition rejects its witness")
        return SymbolicSupportPrefixState(
            axis=self.direction,
            base_forms=self.forms,
            witness=point,
            root_ids=self.roots,
            root_envelopes=tuple(cache.envelope for cache in root_caches),  # type: ignore[union-attr]
            conditions=conditions,
            projected_node_envelopes=self.last_node + 1,
            maximum_node_lines=maximum_lines,
            reused_node_envelopes=reused,
            recomputed_node_envelopes=recomputed,
            recomputed_node_ids=tuple(recomputed_ids),
        )


class SymbolicSupportRootCompiler:
    """Compile only the exposed envelopes of a finite root-line library.

    The prefix compiler owns how a support DAG constructs candidate lines.
    Once those candidates have been derived, this compiler forgets every
    latent construction choice and retains only the exact root support
    functions.  Its conditions are therefore the physical comparison basis
    of those roots, rather than the union of all intermediate DAG choices.
    """

    def __init__(
        self,
        roots: Sequence[int],
        candidates: Sequence[Sequence[SymbolicSupportLine]],
        *,
        axis: Sequence[Any],
        base_forms: Sequence[Sequence[Any]],
    ) -> None:
        direction = tuple(Fraction(value) for value in axis)
        forms = tuple(tuple(Fraction(value) for value in row) for row in base_forms)
        root_ids = tuple(int(root) for root in roots)
        packet = tuple(
            tuple(sorted(set(lines), key=lambda line: (line.slope, line.intercept)))
            for lines in candidates
        )
        if (
            len(direction) != len(forms)
            or not forms
            or not forms[0]
            or any(len(row) != len(forms[0]) for row in forms)
            or not root_ids
            or len(root_ids) != len(set(root_ids))
            or len(packet) != len(root_ids)
            or any(not lines for lines in packet)
            or any(
                len(line.intercept) != len(forms[0])
                for lines in packet
                for line in lines
            )
        ):
            raise DCSupportRefusal("the symbolic support root compiler is ill-typed")
        self.roots = root_ids
        self.candidates = packet
        self.direction = direction
        self.forms = forms
        self.gap_dimension = len(forms[0])

    def compile(self, witness: Sequence[Any]) -> SymbolicSupportRootState:
        point = tuple(Fraction(value) for value in witness)
        if len(point) != self.gap_dimension:
            raise DCSupportRefusal("the symbolic support root witness has the wrong dimension")
        envelopes = []
        per_root_conditions = []
        conditions: set[ExactRow] = set()
        maximum_lines = 0
        for candidates in self.candidates:
            collector = _Collector(point)
            envelope, _colors = _upper_envelope(
                ((line, None) for line in candidates),
                collector,
            )
            envelopes.append(envelope)
            per_root_conditions.append(tuple(sorted(collector.conditions)))
            conditions.update(collector.conditions)
            maximum_lines = max(maximum_lines, len(envelope.lines))
        ordered_conditions = tuple(sorted(conditions))
        if not SymbolicSupportPrefixCompiler._conditions_hold(
            ordered_conditions,
            point,
            {},
        ):
            raise DCSupportResidual("one root-library condition rejects its witness")
        return SymbolicSupportRootState(
            axis=self.direction,
            base_forms=self.forms,
            witness=point,
            root_ids=self.roots,
            root_envelopes=tuple(envelopes),
            root_conditions=tuple(per_root_conditions),
            conditions=ordered_conditions,
            candidate_lines=sum(len(lines) for lines in self.candidates),
            maximum_root_lines=maximum_lines,
        )


class SymbolicSupportActionCompiler:
    """Incremental exact compiler for nearby symbolic support actions.

    Every cached node envelope carries the oriented comparison rows that
    justified it.  If its child envelopes are unchanged and all of those rows
    remain strictly positive at a new witness, the cached envelope is the
    literal result of the same exact branch decisions.  Otherwise only that
    node and its causal downstream are recomputed.
    """

    def __init__(
        self,
        classifier: ColoredSupportClassifier,
        *,
        axis: Sequence[Any],
        base_forms: Sequence[Sequence[Any]],
    ) -> None:
        arena = classifier.arena
        direction = tuple(Fraction(value) for value in axis)
        forms = tuple(tuple(Fraction(value) for value in row) for row in base_forms)
        if (
            len(direction) != arena.dimension
            or len(forms) != arena.dimension
            or not forms
            or not any(direction)
            or not forms[0]
            or any(len(row) != len(forms[0]) for row in forms)
        ):
            raise DCSupportRefusal("the incremental symbolic support projection is ill-typed")
        self.classifier = classifier
        self.arena = arena
        self.direction = direction
        self.forms = forms
        self.gap_dimension = len(forms[0])
        self._nodes: list[_EnvelopeCache | None] = [None] * len(arena.nodes)
        self._colored: _ColoredEnvelopeCache | None = None
        self._next_version = 1

    def _conditions_hold(
        self,
        conditions: tuple[ExactRow, ...],
        witness: ExactRow,
        values: dict[ExactRow, Fraction],
    ) -> bool:
        for row in conditions:
            value = values.get(row)
            if value is None:
                value = sum(
                    (a * b for a, b in zip(row, witness, strict=True)),
                    Fraction(0),
                )
                values[row] = value
            if value <= 0:
                return False
        return True

    def action(self, witness: Sequence[Any]) -> SymbolicColoredSupportAction:
        point = tuple(Fraction(value) for value in witness)
        if len(point) != self.gap_dimension:
            raise DCSupportRefusal("the incremental symbolic support witness has the wrong dimension")

        zero_line = SymbolicSupportLine(Fraction(0), _zero(self.gap_dimension))
        zero = SymbolicSupportEnvelope((zero_line,), (None,))
        versions: list[int] = []
        values: dict[ExactRow, Fraction] = {}
        reused = 0
        recomputed = 0
        recomputed_node_ids: list[int] = []
        maximum_lines = 0

        for identifier, node in enumerate(self.arena.nodes):
            child_ids = (
                tuple(child for _coefficient, child in node.terms)
                if node.kind == "sum"
                else tuple(node.children) if node.kind == "hull" else ()
            )
            child_versions = tuple(versions[child] for child in child_ids)
            prior = self._nodes[identifier]
            if (
                prior is not None
                and prior.child_versions == child_versions
                and self._conditions_hold(prior.conditions, point, values)
            ):
                current = prior
                reused += 1
            else:
                collector = _Collector(point)
                if node.kind == "leaf":
                    envelope = SymbolicSupportEnvelope(
                        (_leaf_line(node.row, self.direction, self.forms),),
                        (None,),
                    )
                elif node.kind == "sum":
                    envelope = zero
                    for coefficient, child in node.terms:
                        child_cache = self._nodes[child]
                        if child_cache is None:  # pragma: no cover - topological invariant
                            raise DCSupportResidual("one incremental support child is absent")
                        envelope = _sum_envelopes(
                            envelope,
                            _scale_envelope(child_cache.envelope, coefficient),
                            collector,
                        )
                elif node.kind == "hull":
                    envelope, _colors = _upper_envelope(
                        (
                            (line, None)
                            for child in node.children
                            for line in self._nodes[child].envelope.lines  # type: ignore[union-attr]
                        ),
                        collector,
                    )
                else:  # pragma: no cover - construction invariant
                    raise DCSupportResidual("an incremental support node has an unknown kind")
                conditions = tuple(sorted(collector.conditions))
                if prior is not None and prior.envelope == envelope:
                    version = prior.version
                else:
                    version = self._next_version
                    self._next_version += 1
                current = _EnvelopeCache(
                    envelope=envelope,
                    conditions=conditions,
                    child_versions=child_versions,
                    version=version,
                )
                self._nodes[identifier] = current
                recomputed += 1
                recomputed_node_ids.append(identifier)
            versions.append(current.version)
            maximum_lines = max(maximum_lines, len(current.envelope.lines))

        class_caches = tuple(self._nodes[node] for node in self.classifier.class_supports)
        if any(cache is None for cache in class_caches):  # pragma: no cover
            raise DCSupportResidual("one incremental class envelope is absent")
        class_envelopes = tuple(cache.envelope for cache in class_caches)  # type: ignore[union-attr]
        class_versions = tuple(cache.version for cache in class_caches)  # type: ignore[union-attr]
        prior_colored = self._colored
        recomputed_colored = False
        if (
            prior_colored is not None
            and prior_colored.child_versions == class_versions
            and self._conditions_hold(prior_colored.conditions, point, values)
        ):
            colored = prior_colored.envelope
            colors = prior_colored.colors
        else:
            recomputed_colored = True
            collector = _Collector(point)
            colored, colors = _upper_envelope(
                (
                    (line, color)
                    for color, envelope in enumerate(class_envelopes)
                    for line in envelope.lines
                ),
                collector,
            )
            self._colored = _ColoredEnvelopeCache(
                envelope=colored,
                colors=colors,
                conditions=tuple(sorted(collector.conditions)),
                child_versions=class_versions,
            )
        if any(color is None for color in colors):
            raise DCSupportResidual("one incremental colored segment lost its color")

        raw_segments = tuple(
            SymbolicColoredSegment(
                lower=colored.starts[index],
                upper=(
                    colored.starts[index + 1]
                    if index + 1 < len(colored.starts)
                    else None
                ),
                slope=line.slope,
                intercept=line.intercept,
                color=int(colors[index]),
            )
            for index, line in enumerate(colored.lines)
        )
        node_conditions = tuple(
            sorted(
                row
                for cache in self._nodes
                if cache is not None
                for row in cache.conditions
            )
        )
        node_conditions = tuple(sorted(set(node_conditions)))
        upstream_conditions = tuple(
            sorted(
                {
                    row
                    for identifier, cache in enumerate(self._nodes)
                    if cache is not None and identifier != self.classifier.envelope
                    for row in cache.conditions
                }
            )
        )
        final_hull_cache = self._nodes[self.classifier.envelope]
        if final_hull_cache is None:  # pragma: no cover - topological invariant
            raise DCSupportResidual("the final support hull envelope is absent")
        final_hull_conditions = final_hull_cache.conditions
        if set(node_conditions) != set(upstream_conditions) | set(final_hull_conditions):
            raise DCSupportResidual("the symbolic support condition factorization is incomplete")
        colored_conditions = (
            self._colored.conditions if self._colored is not None else ()
        )
        conditions = tuple(sorted(set(node_conditions) | set(colored_conditions)))
        if not self._conditions_hold(conditions, point, values):
            raise DCSupportResidual("one reused symbolic support condition is not strict")
        return SymbolicColoredSupportAction(
            axis=self.direction,
            base_forms=self.forms,
            witness=point,
            conditions=conditions,
            class_envelopes=class_envelopes,
            raw_segments=raw_segments,
            action_segments=_merge_action_segments(raw_segments),
            projected_node_envelopes=len(self._nodes),
            maximum_node_lines=maximum_lines,
            reused_node_envelopes=reused,
            recomputed_node_envelopes=recomputed,
            recomputed_node_ids=tuple(recomputed_node_ids),
            recomputed_colored_envelope=recomputed_colored,
            node_conditions=node_conditions,
            colored_conditions=colored_conditions,
            upstream_conditions=upstream_conditions,
            final_hull_conditions=final_hull_conditions,
        )


class SymbolicTargetIndicatorActionCompiler:
    """Incremental target/rest action compiler with native priority intact.

    The supplied quotient has at most three ordered class supports.  This
    wrapper maps their colored action to a binary target indicator only after
    the exact grouped hull has been formed.  Wrong-group transitions are
    merged, while every target transition retains its endpoint, tied support
    value, orientation, and the complete underlying support-action conditions.
    """

    def __init__(
        self,
        quotient: TargetIndicatorSupportClassifier,
        *,
        axis: Sequence[Any],
        base_forms: Sequence[Sequence[Any]],
    ) -> None:
        self.quotient = quotient
        self.compiler = SymbolicSupportActionCompiler(
            quotient.grouped,
            axis=axis,
            base_forms=base_forms,
        )

    def action(self, witness: Sequence[Any]) -> SymbolicTargetIndicatorAction:
        grouped = self.compiler.action(witness)
        target_group = self.quotient.target_group

        intervals: list[SymbolicActionInterval] = []
        for interval in grouped.action_segments:
            active = int(interval.color == target_group)
            if intervals and intervals[-1].color == active:
                prior = intervals[-1]
                if prior.upper != interval.lower:
                    raise DCSupportResidual(
                        "two adjacent target-indicator intervals do not meet"
                    )
                intervals[-1] = SymbolicActionInterval(
                    prior.lower,
                    interval.upper,
                    active,
                )
            else:
                intervals.append(
                    SymbolicActionInterval(interval.lower, interval.upper, active)
                )

        boundaries = []
        for left, right in zip(grouped.raw_segments, grouped.raw_segments[1:]):
            if left.upper is None or left.upper != right.lower:
                raise DCSupportResidual(
                    "one grouped symbolic action has a broken boundary"
                )
            lower_active = int(left.color == target_group)
            upper_active = int(right.color == target_group)
            coefficient = lower_active - upper_active
            if coefficient == 0:
                continue
            endpoint = left.upper
            tied_value = tuple(
                left.intercept[index] + left.slope * endpoint[index]
                for index in range(len(endpoint))
            )
            if tied_value != tuple(
                right.intercept[index] + right.slope * endpoint[index]
                for index in range(len(endpoint))
            ):
                raise DCSupportResidual(
                    "one target-indicator boundary lost its exact tied value"
                )
            boundaries.append(
                SymbolicTargetIndicatorBoundary(
                    endpoint_form=endpoint,
                    tied_value_form=tied_value,
                    lower_group=int(left.color),
                    upper_group=int(right.color),
                    coefficient=coefficient,
                    lower_line=SymbolicSupportLine(left.slope, left.intercept),
                    upper_line=SymbolicSupportLine(right.slope, right.intercept),
                )
            )
        if len(boundaries) + 1 != len(intervals):
            raise DCSupportResidual(
                "the target-indicator boundary and interval rosters disagree"
            )
        return SymbolicTargetIndicatorAction(
            support_action=grouped,
            target=self.quotient.target,
            target_group=target_group,
            intervals=tuple(intervals),
            boundaries=tuple(boundaries),
        )


class FixedClassSupportActionCompiler:
    """Compile only the final colored hull over fixed class envelopes.

    The caller owns an exact domain on which ``class_envelopes`` remain the
    literal ten class-support functions.  No lower support node, authored
    upstream condition, or recurrent state is copied into a returned action.
    """

    def __init__(
        self,
        *,
        axis: Sequence[Any],
        base_forms: Sequence[Sequence[Any]],
        class_envelopes: Sequence[SymbolicSupportEnvelope],
    ) -> None:
        direction = tuple(Fraction(value) for value in axis)
        forms = tuple(tuple(Fraction(value) for value in row) for row in base_forms)
        envelopes = tuple(class_envelopes)
        if (
            not direction
            or len(forms) != len(direction)
            or not forms
            or not forms[0]
            or any(len(row) != len(forms[0]) for row in forms)
            or not envelopes
            or any(
                not envelope.lines
                or len(envelope.lines) != len(envelope.starts)
                or envelope.starts[0] is not None
                for envelope in envelopes
            )
        ):
            raise DCSupportRefusal("the fixed-class action compiler is ill-typed")
        self.direction = direction
        self.forms = forms
        self.gap_dimension = len(forms[0])
        self.class_envelopes = envelopes
        self._colored: _ColoredEnvelopeCache | None = None
        self.calls = 0
        self.recomputations = 0

    @staticmethod
    def _conditions_hold(
        conditions: tuple[ExactRow, ...],
        witness: ExactRow,
    ) -> bool:
        return all(
            sum((a * b for a, b in zip(row, witness, strict=True)), Fraction(0)) > 0
            for row in conditions
        )

    def action(self, witness: Sequence[Any]) -> SymbolicFixedClassAction:
        self.calls += 1
        point = tuple(Fraction(value) for value in witness)
        if len(point) != self.gap_dimension:
            raise DCSupportRefusal("the fixed-class action witness has the wrong dimension")
        prior = self._colored
        recomputed = False
        if prior is not None and self._conditions_hold(prior.conditions, point):
            colored = prior.envelope
            colors = prior.colors
        else:
            recomputed = True
            self.recomputations += 1
            collector = _Collector(point)
            colored, colors = _upper_envelope(
                (
                    (line, color)
                    for color, envelope in enumerate(self.class_envelopes)
                    for line in envelope.lines
                ),
                collector,
            )
            prior = _ColoredEnvelopeCache(
                envelope=colored,
                colors=colors,
                conditions=tuple(sorted(collector.conditions)),
                child_versions=(),
            )
            self._colored = prior
        if any(color is None for color in colors):
            raise DCSupportResidual("one fixed-class colored segment lost its color")
        raw_segments = tuple(
            SymbolicColoredSegment(
                lower=colored.starts[index],
                upper=(colored.starts[index + 1] if index + 1 < len(colored.starts) else None),
                slope=line.slope,
                intercept=line.intercept,
                color=int(colors[index]),
            )
            for index, line in enumerate(colored.lines)
        )
        if not self._conditions_hold(prior.conditions, point):
            raise DCSupportResidual("one fixed-class decision condition is not strict")
        return SymbolicFixedClassAction(
            axis=self.direction,
            base_forms=self.forms,
            witness=point,
            conditions=prior.conditions,
            raw_segments=raw_segments,
            action_segments=_merge_action_segments(raw_segments),
            recomputed_colored_envelope=recomputed,
        )


def fixed_class_support_face_germ(
    compiler: FixedClassSupportActionCompiler,
    *,
    face_point: Sequence[Any],
    interior_point: Sequence[Any],
    domain_rows: Sequence[Sequence[Any]] = (),
    maximum_refinements: int = 128,
) -> SymbolicFixedClassFaceGerm:
    """Recover the first final-hull schema on one side of an exact face."""

    face = tuple(Fraction(value) for value in face_point)
    current = tuple(Fraction(value) for value in interior_point)
    fixed_rows = tuple(tuple(Fraction(value) for value in row) for row in domain_rows)
    if (
        not face
        or len(current) != len(face)
        or any(len(row) != len(face) for row in fixed_rows)
        or maximum_refinements <= 0
        or current == face
    ):
        raise DCSupportRefusal("the fixed-class face germ is ill-typed")
    refinements = 0
    while refinements <= maximum_refinements:
        try:
            action = compiler.action(current)
        except DCSupportResidual as error:
            if "witness lies on an action wall" not in str(error):
                raise
            current = tuple(
                (left + right) / 2
                for left, right in zip(face, current, strict=True)
            )
            refinements += 1
            continue
        rows = action.conditions + fixed_rows
        violations = []
        for row in rows:
            face_value = sum(
                (a * b for a, b in zip(row, face, strict=True)),
                Fraction(0),
            )
            if face_value >= 0:
                continue
            current_value = sum(
                (a * b for a, b in zip(row, current, strict=True)),
                Fraction(0),
            )
            if current_value <= 0:
                raise DCSupportResidual("one fixed-class germ condition is not strict")
            violations.append(-face_value / (current_value - face_value))
        if not violations:
            zero = tuple(
                sorted(
                    row
                    for row in rows
                    if sum(
                        (a * b for a, b in zip(row, face, strict=True)),
                        Fraction(0),
                    )
                    == 0
                )
            )
            return SymbolicFixedClassFaceGerm(
                action=action,
                face_point=face,
                witness=current,
                refinement_steps=refinements,
                face_zero_conditions=zero,
            )
        fraction = min(violations) / 2
        if not 0 < fraction < 1:
            raise DCSupportResidual("one hidden fixed-class wall has an invalid root")
        current = tuple(
            left + fraction * (right - left)
            for left, right in zip(face, current, strict=True)
        )
        refinements += 1
    raise DCSupportRefusal("the fixed-class face germ exceeded its exact refinement cap")


def symbolic_colored_support_action(
    classifier: ColoredSupportClassifier,
    *,
    axis: Sequence[Any],
    base_forms: Sequence[Sequence[Any]],
    witness: Sequence[Any],
) -> SymbolicColoredSupportAction:
    """Compile one exact witness-local colored support action in gap space."""
    return SymbolicSupportActionCompiler(
        classifier,
        axis=axis,
        base_forms=base_forms,
    ).action(witness)


def symbolic_support_face_germ(
    classifier: ColoredSupportClassifier,
    *,
    axis: Sequence[Any],
    base_forms: Sequence[Sequence[Any]],
    face_point: Sequence[Any],
    interior_point: Sequence[Any],
    domain_rows: Sequence[Sequence[Any]] = (),
    maximum_refinements: int = 128,
    compiler: SymbolicSupportActionCompiler | None = None,
) -> SymbolicSupportFaceGerm:
    """Recover the first exact symbolic action schema on one side of a face.

    ``interior_point`` only proposes a side.  A newly formed schema may reveal
    comparison walls between that proposal and ``face_point`` which were not
    authored in the schema on the other side.  Every such wall has an exact
    rational root on the segment.  Moving to half the earliest root and
    recompiling must eventually reach the first finite sign atom.  Refusal at
    the explicit cap is typed; the cap is not a completeness premise.
    """

    face = tuple(Fraction(value) for value in face_point)
    current = tuple(Fraction(value) for value in interior_point)
    fixed_rows = tuple(
        tuple(Fraction(value) for value in row) for row in domain_rows
    )
    if (
        not face
        or len(current) != len(face)
        or any(len(row) != len(face) for row in fixed_rows)
        or maximum_refinements <= 0
    ):
        raise DCSupportRefusal("the symbolic support face germ is ill-typed")
    if current == face:
        raise DCSupportRefusal("the symbolic support face germ has no selected side")

    refinements = 0
    while refinements <= maximum_refinements:
        try:
            action = (
                symbolic_colored_support_action(
                    classifier,
                    axis=axis,
                    base_forms=base_forms,
                    witness=current,
                )
                if compiler is None
                else compiler.action(current)
            )
        except DCSupportResidual as error:
            if "witness lies on an action wall" not in str(error):
                raise
            current = tuple(
                (left + right) / 2
                for left, right in zip(face, current, strict=True)
            )
            refinements += 1
            continue

        rows = action.conditions + fixed_rows
        violations = []
        for row in rows:
            face_value = sum(
                (a * b for a, b in zip(row, face, strict=True)),
                Fraction(0),
            )
            if face_value >= 0:
                continue
            current_value = sum(
                (a * b for a, b in zip(row, current, strict=True)),
                Fraction(0),
            )
            if current_value <= 0:
                raise DCSupportResidual(
                    "one oriented germ condition is not strict at its witness"
                )
            violations.append(
                -face_value / (current_value - face_value)
            )
        if not violations:
            zero = tuple(
                sorted(
                    row
                    for row in rows
                    if sum(
                        (a * b for a, b in zip(row, face, strict=True)),
                        Fraction(0),
                    )
                    == 0
                )
            )
            return SymbolicSupportFaceGerm(
                action=action,
                face_point=face,
                witness=current,
                refinement_steps=refinements,
                face_zero_conditions=zero,
            )
        fraction = min(violations) / 2
        if not 0 < fraction < 1:
            raise DCSupportResidual("one hidden germ wall has an invalid segment root")
        current = tuple(
            left + fraction * (right - left)
            for left, right in zip(face, current, strict=True)
        )
        refinements += 1
    raise DCSupportRefusal(
        "the symbolic support face germ exceeded its exact refinement cap"
    )


def _segment_parameter(start: ExactRow, endpoint: ExactRow, point: ExactRow) -> Fraction:
    pivot = next(
        (index for index, (left, right) in enumerate(zip(start, endpoint, strict=True)) if left != right),
        None,
    )
    if pivot is None:
        raise DCSupportRefusal("the symbolic support segment has zero length")
    parameter = (point[pivot] - start[pivot]) / (endpoint[pivot] - start[pivot])
    if any(
        value != left + parameter * (right - left)
        for value, left, right in zip(point, start, endpoint, strict=True)
    ):
        raise DCSupportResidual("one support germ left its declared exact segment")
    return parameter


def symbolic_support_segment_walk(
    classifier: ColoredSupportClassifier,
    *,
    axis: Sequence[Any],
    base_forms: Sequence[Sequence[Any]],
    start: Sequence[Any],
    endpoint: Sequence[Any],
    domain_rows: Sequence[Sequence[Any]] = (),
    maximum_schemas: int = 128,
    compiler: SymbolicSupportActionCompiler | None = None,
) -> SymbolicSupportSegmentWalk:
    """Enumerate the finite exact support schemas on ``(start, endpoint]``.

    The walk is one-dimensional and analytic.  Each current schema supplies
    exact linear conditions; their first root toward the endpoint owns the
    next boundary.  ``symbolic_support_face_germ`` then resolves any newly
    authored walls infinitesimally beyond that boundary.  No direction sample
    or ambient support vertex is introduced.
    """

    left = tuple(Fraction(value) for value in start)
    right = tuple(Fraction(value) for value in endpoint)
    fixed_rows = tuple(
        tuple(Fraction(value) for value in row) for row in domain_rows
    )
    if maximum_schemas <= 0:
        raise DCSupportRefusal("the symbolic support segment cap is invalid")
    active_compiler = compiler or SymbolicSupportActionCompiler(
        classifier,
        axis=axis,
        base_forms=base_forms,
    )
    first = symbolic_support_face_germ(
        classifier,
        axis=axis,
        base_forms=base_forms,
        face_point=left,
        interior_point=right,
        domain_rows=fixed_rows,
        compiler=active_compiler,
    )
    germs = [first]
    boundaries: list[Fraction] = []
    boundary_points: list[ExactRow] = []
    while len(germs) <= maximum_schemas:
        current = germs[-1]
        current_t = _segment_parameter(left, right, current.witness)
        _segment_parameter(left, right, current.face_point)
        if not 0 < current_t <= 1:
            raise DCSupportResidual("one support germ has an invalid segment parameter")
        roots = []
        for row in current.action.conditions + fixed_rows:
            current_value = sum(
                (a * b for a, b in zip(row, current.witness, strict=True)),
                Fraction(0),
            )
            endpoint_value = sum(
                (a * b for a, b in zip(row, right, strict=True)),
                Fraction(0),
            )
            if current_value <= 0:
                raise DCSupportResidual("one walked support schema is not strict")
            if endpoint_value == 0:
                raise DCSupportRefusal(
                    "the requested support segment endpoint lies on a later wall"
                )
            if endpoint_value < 0:
                fraction = current_value / (current_value - endpoint_value)
                root = current_t + fraction * (1 - current_t)
                if not current_t < root < 1:
                    raise DCSupportResidual("one support segment root is out of order")
                roots.append(root)
        if not roots:
            return SymbolicSupportSegmentWalk(
                start=left,
                endpoint=right,
                germs=tuple(germs),
                boundary_parameters=tuple(boundaries),
                boundary_points=tuple(boundary_points),
            )
        boundary_t = min(roots)
        boundary = tuple(
            a + boundary_t * (b - a)
            for a, b in zip(left, right, strict=True)
        )
        proposal_t = (boundary_t + 1) / 2
        proposal = tuple(
            a + proposal_t * (b - a)
            for a, b in zip(left, right, strict=True)
        )
        following = symbolic_support_face_germ(
            classifier,
            axis=axis,
            base_forms=base_forms,
            face_point=boundary,
            interior_point=proposal,
            domain_rows=fixed_rows,
            compiler=active_compiler,
        )
        following_t = _segment_parameter(left, right, following.witness)
        if following_t <= boundary_t:
            raise DCSupportResidual("the support segment walk made no progress")
        boundaries.append(boundary_t)
        boundary_points.append(boundary)
        germs.append(following)
    raise DCSupportRefusal("the symbolic support segment exceeded its exact schema cap")


__all__ = [
    "FixedClassSupportActionCompiler",
    "SymbolicActionInterval",
    "SymbolicColoredSegment",
    "SymbolicColoredSupportAction",
    "SymbolicFixedClassAction",
    "SymbolicFixedClassFaceGerm",
    "SymbolicSupportFaceGerm",
    "SymbolicSupportActionCompiler",
    "SymbolicSupportPrefixCompiler",
    "SymbolicSupportPrefixState",
    "SymbolicSupportRootCompiler",
    "SymbolicSupportRootState",
    "SymbolicSupportSegmentWalk",
    "SymbolicTargetIndicatorAction",
    "SymbolicTargetIndicatorActionCompiler",
    "SymbolicTargetIndicatorBoundary",
    "SymbolicSupportEnvelope",
    "SymbolicSupportLine",
    "fixed_class_support_face_germ",
    "symbolic_colored_support_action",
    "symbolic_support_face_germ",
    "symbolic_support_segment_walk",
]
