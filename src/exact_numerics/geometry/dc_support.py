"""Compact exact difference-of-support-functions programs.

Every bias-free finite ReLU network is a difference of two convex,
positively-homogeneous piecewise-linear functions.  Writing a convex function
as the support function ``h_P`` of a finite polytope gives the exact rules

``sum c_i (h_Pi-h_Qi) = h_(sum positive supports)-h_(sum negative supports)``

and

``relu(h_P-h_Q) = h_conv(P union Q)-h_Q``.

The arena below stores those Minkowski-sum and convex-hull operations as a
small DAG.  It never expands a support polytope into its vertices.  Exact
evaluation returns both the support value and one attaining vertex, making
the DAG a separation oracle for certified polyhedral subcones.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb, factorial
from typing import Any, Iterable, Sequence


ExactRow = tuple[Fraction, ...]


class DCSupportRefusal(ValueError):
    """The requested exact support program is ill-typed."""


class DCSupportResidual(AssertionError):
    """An exact support-program identity failed."""


@dataclass(frozen=True)
class SupportNode:
    """One interned support-function operation."""

    kind: str
    row: ExactRow = ()
    terms: tuple[tuple[Fraction, int], ...] = ()
    children: tuple[int, ...] = ()


@dataclass(frozen=True)
class DCForm:
    """The exact scalar function ``h_positive - h_negative``."""

    positive: int
    negative: int


@dataclass(frozen=True)
class DCMinkowskiCancellation:
    """One exact common-summand reduction of a DC support form.

    Convex-hull nodes remain opaque atoms.  Only literal Minkowski sums are
    flattened, so the cancellation uses solely
    ``h_(A+C)-h_(B+C)=h_A-h_B`` and introduces no geometric equivalence test.
    """

    source: DCForm
    reduced: DCForm
    positive_atoms_before: int
    negative_atoms_before: int
    common_atoms: int
    positive_atoms_after: int
    negative_atoms_after: int
    factored_hulls: int


@dataclass(frozen=True)
class SupportEvaluation:
    """One exact support value and an attaining polytope vertex."""

    value: Fraction
    vertex: ExactRow


@dataclass(frozen=True)
class PermutahedronEvaluation:
    """Stable exact support read of the standard permutahedron."""

    value: Fraction
    vertex: ExactRow
    ascending_order: tuple[int, ...]
    target: int
    tied: bool


@dataclass(frozen=True)
class TargetRankTruthCone:
    """One convex piece of a target-rank color region.

    ``higher`` names the coordinates strictly above ``target``.  No order is
    imposed within ``higher`` or within ``lower``.  Consequently one packet
    crystallizes ``len(higher)! * len(lower)!`` chambers of the full braid
    fan while retaining exactly the target-rank truth color.
    """

    dimension: int
    target_rank: int
    target: int
    higher: tuple[int, ...]
    lower: tuple[int, ...]
    rows: tuple[ExactRow, ...]
    witness: ExactRow
    gaussian_mass: Fraction
    braid_chambers: int


@dataclass(frozen=True)
class SupportLineEnvelope:
    """Exact upper envelope of affine lines on one scalar fiber."""

    lines: tuple[ExactRow, ...]
    starts: tuple[Fraction | None, ...]

    def evaluate(self, parameter: Any) -> Fraction:
        q = Fraction(parameter)
        index = 0
        for candidate, start in enumerate(self.starts[1:], start=1):
            if start is None or q < start:
                break
            index = candidate
        slope, intercept = self.lines[index]
        return slope * q + intercept


@dataclass(frozen=True)
class SupportVertexLine:
    """One scalar support line together with an exact attaining vertex."""

    slope: Fraction
    intercept: Fraction
    vertex: ExactRow


@dataclass(frozen=True)
class SupportVertexLineEnvelope:
    """One-dimensional support envelope with every active vertex retained."""

    lines: tuple[SupportVertexLine, ...]
    starts: tuple[Fraction | None, ...]


@dataclass(frozen=True)
class ColoredSupportLineSegment:
    """One open full-dimensional color interval on a scalar fiber."""

    lower: Fraction | None
    upper: Fraction | None
    slope: Fraction
    intercept: Fraction
    color: int


@dataclass(frozen=True)
class ColoredSupportLinePartition:
    """Complete exact colored support action along ``base + q * axis``."""

    axis: ExactRow
    base: ExactRow
    class_envelopes: tuple[SupportLineEnvelope, ...]
    segments: tuple[ColoredSupportLineSegment, ...]


@dataclass(frozen=True)
class ColoredSupportVertexLineSegment:
    """One colored scalar interval with its exact attaining support vertex."""

    lower: Fraction | None
    upper: Fraction | None
    slope: Fraction
    intercept: Fraction
    color: int
    vertex: ExactRow


@dataclass(frozen=True)
class ColoredSupportVertexLinePartition:
    """A colored line partition retaining the ambient mixed-edge owners."""

    axis: ExactRow
    base: ExactRow
    class_envelopes: tuple[SupportVertexLineEnvelope, ...]
    segments: tuple[ColoredSupportVertexLineSegment, ...]


@dataclass(frozen=True)
class ExactReluRNNDCProgram:
    """One complete compact DC program for all terminal logits."""

    arena: "SupportArena"
    hidden: tuple[DCForm, ...]
    logits: tuple[DCForm, ...]
    time_steps: int
    hidden_width: int
    input_dimension: int

    def margin(self, left: int, right: int) -> DCForm:
        if not (0 <= left < len(self.logits) and 0 <= right < len(self.logits)):
            raise DCSupportRefusal("one requested logit index is out of range")
        return self.arena.combine(((Fraction(1), self.logits[left]), (Fraction(-1), self.logits[right])))


@dataclass(frozen=True)
class ColoredSupportClassifier:
    """One common-denominator convex presentation of several DC scores.

    If score ``i`` is ``h_Pi-h_Qi``, set ``Q=sum_i Qi`` and
    ``Ai=Pi+sum_(j!=i) Qj``.  Then every score is ``h_Ai-h_Q`` and the common
    term cancels from argmax.  Prediction is therefore the first color whose
    support reaches the envelope ``h_conv(union_i Ai)``.
    """

    arena: "SupportArena"
    common_negative: int
    class_supports: tuple[int, ...]
    envelope: int

    def evaluate(self, point: Sequence[Any]) -> tuple[tuple[Fraction, ...], int]:
        packets = self.arena.evaluate_many(
            (self.common_negative,) + self.class_supports + (self.envelope,),
            point,
        )
        common = packets[0].value
        support_values = tuple(packet.value for packet in packets[1:-1])
        if packets[-1].value != max(support_values):
            raise DCSupportResidual("the colored support envelope changed value")
        logits = tuple(value - common for value in support_values)
        maximum = max(support_values)
        winner = next(index for index, value in enumerate(support_values) if value == maximum)
        return logits, winner


@dataclass(frozen=True)
class TargetIndicatorSupportClassifier:
    """Exact native-priority quotient of a colored support classifier.

    For target ``t``, the original class supports are replaced by at most
    three ordered supports: the hull of classes below ``t``, class ``t``, and
    the hull of classes above ``t``.  The groups remain in native class order,
    so first-index tie breaking is preserved exactly.  Only the target group
    is distinguished; every other group has the same behavioral value.
    """

    source: ColoredSupportClassifier
    grouped: ColoredSupportClassifier
    target: int
    target_group: int
    groups: tuple[tuple[int, ...], ...]

    def evaluate(self, point: Sequence[Any]) -> tuple[tuple[Fraction, ...], int, bool]:
        """Return native logits/winner and the exact target indicator."""

        logits, winner = self.source.evaluate(point)
        _grouped_logits, grouped_winner = self.grouped.evaluate(point)
        expected_group = next(
            index for index, members in enumerate(self.groups) if winner in members
        )
        if grouped_winner != expected_group:
            raise DCSupportResidual(
                "the target-priority quotient changed the native winner group"
            )
        return logits, winner, grouped_winner == self.target_group


@dataclass(frozen=True)
class TargetIndicatorBoundarySeparation:
    """One exact support-attainment counterexample in truth-gap coordinates."""

    owner: str
    root: int
    declared_vertex: ExactRow
    attaining_vertex: ExactRow
    residual: Fraction
    cut: ExactRow


@dataclass(frozen=True)
class TargetIndicatorBoundaryPredicate:
    """Compact global validity predicate for one target/rest support edge.

    The boundary is valid exactly where the declared target and wrong support
    vertices attain their group supports, tie, and attain the global colored
    envelope.  Each attainment test is one exact support-DAG evaluation; no
    normal cone, context cell, or competing vertex roster is materialized.
    """

    target: int
    target_node: int
    wrong_group_node: int
    global_node: int
    target_vertex: ExactRow
    wrong_vertex: ExactRow
    coefficient: int

    def projective_boundary_point(
        self,
        parameter: Sequence[Any],
        *,
        axis: Sequence[Any],
        base_forms: Sequence[Sequence[Any]],
    ) -> ExactRow:
        """Map one truth-gap point to this boundary's exact ambient point."""

        p = tuple(Fraction(value) for value in parameter)
        direction = tuple(Fraction(value) for value in axis)
        forms = tuple(tuple(Fraction(value) for value in row) for row in base_forms)
        endpoint = self.endpoint_form(axis=direction, base_forms=forms)
        if len(p) != len(endpoint):
            raise DCSupportRefusal("a target-boundary parameter has the wrong dimension")
        q = sum((value * coordinate for value, coordinate in zip(endpoint, p, strict=True)), Fraction(0))
        return tuple(
            sum(
                (forms[index][local] * p[local] for local in range(len(p))),
                Fraction(0),
            )
            + direction[index] * q
            for index in range(len(forms))
        )

    def separations(
        self,
        arena: "SupportArena",
        parameter: Sequence[Any],
        *,
        axis: Sequence[Any],
        base_forms: Sequence[Sequence[Any]],
    ) -> tuple[TargetIndicatorBoundarySeparation, ...]:
        """Return exact violated attainment cuts, without expanding a polytope.

        Each failed support read supplies one attaining vertex ``u``.  If the
        declared vertex is ``v`` and ``x(p)`` is the boundary chart, validity
        requires ``(v-u).x(p) >= 0``.  Pulling that row back through ``x``
        yields a homogeneous rational cut in truth-gap coordinates.
        """

        p = tuple(Fraction(value) for value in parameter)
        direction = tuple(Fraction(value) for value in axis)
        forms = tuple(tuple(Fraction(value) for value in row) for row in base_forms)
        endpoint = self.endpoint_form(axis=direction, base_forms=forms)
        point = self.projective_boundary_point(
            p,
            axis=direction,
            base_forms=forms,
        )
        evaluations = arena.evaluate_many(
            (self.target_node, self.wrong_group_node, self.global_node),
            point,
        )
        owners = (
            ("target", self.target_node, self.target_vertex),
            ("wrong", self.wrong_group_node, self.wrong_vertex),
            ("global", self.global_node, self.target_vertex),
        )
        result = []
        for (owner, root, declared), evaluation in zip(owners, evaluations, strict=True):
            declared_value = sum(
                (a * b for a, b in zip(declared, point, strict=True)),
                Fraction(0),
            )
            residual = evaluation.value - declared_value
            if residual < 0:
                raise DCSupportResidual(
                    "one declared boundary vertex exceeds its support function"
                )
            if residual == 0:
                continue
            delta = tuple(
                left - right
                for left, right in zip(
                    declared,
                    evaluation.vertex,
                    strict=True,
                )
            )
            cut = tuple(
                sum(
                    (
                        delta[index]
                        * (forms[index][local] + direction[index] * endpoint[local])
                        for index in range(len(delta))
                    ),
                    Fraction(0),
                )
                for local in range(len(p))
            )
            if not any(cut) or sum(
                (value * coordinate for value, coordinate in zip(cut, p, strict=True)),
                Fraction(0),
            ) != -residual:
                raise DCSupportResidual(
                    "one support counterexample did not pull back to its exact cut"
                )
            result.append(
                TargetIndicatorBoundarySeparation(
                    owner=owner,
                    root=root,
                    declared_vertex=declared,
                    attaining_vertex=evaluation.vertex,
                    residual=residual,
                    cut=cut,
                )
            )
        return tuple(result)

    def endpoint_form(
        self,
        *,
        axis: Sequence[Any],
        base_forms: Sequence[Sequence[Any]],
    ) -> ExactRow:
        """Recover the exact common-offset endpoint from ambient vertices."""

        direction = tuple(Fraction(value) for value in axis)
        forms = tuple(tuple(Fraction(value) for value in row) for row in base_forms)
        if (
            len(direction) != len(self.target_vertex)
            or len(forms) != len(direction)
            or not forms
            or any(len(row) != len(forms[0]) for row in forms)
        ):
            raise DCSupportRefusal("a target-boundary chart has the wrong shape")
        delta = tuple(
            left - right
            for left, right in zip(
                self.target_vertex,
                self.wrong_vertex,
                strict=True,
            )
        )
        slope = sum(
            (a * b for a, b in zip(delta, direction, strict=True)),
            Fraction(0),
        )
        if slope == 0:
            raise DCSupportRefusal(
                "a target-boundary ambient edge is parallel to the projective fiber"
            )
        return tuple(
            -sum(
                (delta[index] * forms[index][local] for index in range(len(delta))),
                Fraction(0),
            )
            / slope
            for local in range(len(forms[0]))
        )

    def residuals(
        self,
        arena: "SupportArena",
        point: Sequence[Any],
    ) -> tuple[Fraction, Fraction, Fraction, Fraction]:
        x = tuple(Fraction(value) for value in point)
        if len(x) != arena.dimension:
            raise DCSupportRefusal("a target-boundary predicate point has the wrong shape")
        target_value, wrong_value, global_value = arena.evaluate_many(
            (self.target_node, self.wrong_group_node, self.global_node),
            x,
        )
        target_linear = sum(
            (a * b for a, b in zip(self.target_vertex, x, strict=True)),
            Fraction(0),
        )
        wrong_linear = sum(
            (a * b for a, b in zip(self.wrong_vertex, x, strict=True)),
            Fraction(0),
        )
        residuals = (
            target_value.value - target_linear,
            wrong_value.value - wrong_linear,
            global_value.value - target_linear,
            target_linear - wrong_linear,
        )
        if any(value < 0 for value in residuals[:3]):
            raise DCSupportResidual(
                "one declared target-boundary vertex exceeds its support function"
            )
        return residuals

    def contains_boundary_point(
        self,
        arena: "SupportArena",
        point: Sequence[Any],
    ) -> bool:
        return all(value == 0 for value in self.residuals(arena, point))


class SupportArena:
    """Interned exact support-function DAG with no vertex expansion."""

    def __init__(self, dimension: int) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise DCSupportRefusal("support dimension must be a positive integer")
        self.dimension = dimension
        self._nodes: list[SupportNode] = []
        self._index: dict[SupportNode, int] = {}
        self.zero = self.leaf((Fraction(0),) * dimension)

    @property
    def nodes(self) -> tuple[SupportNode, ...]:
        return tuple(self._nodes)

    def _intern(self, node: SupportNode) -> int:
        found = self._index.get(node)
        if found is not None:
            return found
        identifier = len(self._nodes)
        self._nodes.append(node)
        self._index[node] = identifier
        return identifier

    def leaf(self, row: Sequence[Any]) -> int:
        body = tuple(Fraction(value) for value in row)
        if len(body) != self.dimension:
            raise DCSupportRefusal("one support vertex has the wrong dimension")
        return self._intern(SupportNode("leaf", row=body))

    def minkowski_sum(self, terms: Iterable[tuple[Fraction, int]]) -> int:
        combined: dict[int, Fraction] = {}
        for raw_scale, child in terms:
            scale = Fraction(raw_scale)
            if scale < 0:
                raise DCSupportRefusal("support polytopes admit only positive scaling")
            if scale == 0:
                continue
            if not 0 <= child < len(self._nodes):
                raise DCSupportRefusal("one support-sum child is unknown")
            combined[child] = combined.get(child, Fraction(0)) + scale
        packet = tuple((scale, child) for child, scale in sorted(combined.items()) if scale)
        if not packet:
            return self.zero
        if len(packet) == 1 and packet[0][0] == 1:
            return packet[0][1]
        return self._intern(SupportNode("sum", terms=packet))

    def convex_hull(self, children: Iterable[int]) -> int:
        packet = tuple(sorted(set(children)))
        if not packet or any(not 0 <= child < len(self._nodes) for child in packet):
            raise DCSupportRefusal("one support-hull child roster is empty or unknown")
        if len(packet) == 1:
            return packet[0]
        return self._intern(SupportNode("hull", children=packet))

    def linear(self, row: Sequence[Any]) -> DCForm:
        return DCForm(self.leaf(row), self.zero)

    def combine(self, terms: Iterable[tuple[Fraction, DCForm]]) -> DCForm:
        positive: list[tuple[Fraction, int]] = []
        negative: list[tuple[Fraction, int]] = []
        for raw_coefficient, form in terms:
            coefficient = Fraction(raw_coefficient)
            if coefficient > 0:
                positive.append((coefficient, form.positive))
                negative.append((coefficient, form.negative))
            elif coefficient < 0:
                positive.append((-coefficient, form.negative))
                negative.append((-coefficient, form.positive))
        return DCForm(self.minkowski_sum(positive), self.minkowski_sum(negative))

    def cancel_common_minkowski(
        self,
        form: DCForm,
        *,
        factor_common_hulls: bool = False,
    ) -> DCMinkowskiCancellation:
        """Cancel every literal common Minkowski atom in one DC form.

        This is deliberately narrower than polytope simplification.  A sum
        node is recursively flattened with exact rational multiplicities;
        leaves and hulls are retained as typed atoms.  Equal atom identifiers
        then cancel coefficientwise between the positive and negative roots.
        """

        if any(
            not 0 <= node < len(self._nodes)
            for node in (form.positive, form.negative)
        ):
            raise DCSupportRefusal("one DC cancellation root is unknown")

        memo: dict[int, dict[int, Fraction]] = {}
        factored_hulls = 0

        def atoms(root: int) -> dict[int, Fraction]:
            nonlocal factored_hulls
            found = memo.get(root)
            if found is not None:
                return dict(found)
            node = self._nodes[root]
            if node.kind == "sum":
                result: dict[int, Fraction] = {}
                for coefficient, child in node.terms:
                    for identifier, child_scale in atoms(child).items():
                        result[identifier] = (
                            result.get(identifier, Fraction(0))
                            + coefficient * child_scale
                        )
                result = {
                    identifier: scale
                    for identifier, scale in result.items()
                    if scale
                }
            elif node.kind == "hull" and factor_common_hulls:
                children = tuple(atoms(child) for child in node.children)
                common_ids = set(children[0]).intersection(
                    *(set(child) for child in children[1:])
                )
                common = {
                    identifier: min(child[identifier] for child in children)
                    for identifier in common_ids
                }
                residual_children = []
                for child in children:
                    residual_children.append(
                        self.minkowski_sum(
                            (
                                scale - common.get(identifier, Fraction(0)),
                                identifier,
                            )
                            for identifier, scale in child.items()
                            if scale - common.get(identifier, Fraction(0))
                        )
                    )
                core = self.convex_hull(residual_children)
                result = dict(common)
                if core != self.zero:
                    result[core] = result.get(core, Fraction(0)) + 1
                if common:
                    factored_hulls += 1
            else:
                result = {} if root == self.zero else {root: Fraction(1)}
            memo[root] = result
            return dict(result)

        positive = atoms(form.positive)
        negative = atoms(form.negative)
        positive_before = len(positive)
        negative_before = len(negative)
        common = set(positive) & set(negative)
        for identifier in common:
            removed = min(positive[identifier], negative[identifier])
            positive[identifier] -= removed
            negative[identifier] -= removed
        positive = {
            identifier: scale for identifier, scale in positive.items() if scale
        }
        negative = {
            identifier: scale for identifier, scale in negative.items() if scale
        }
        reduced = DCForm(
            self.minkowski_sum(
                (scale, identifier) for identifier, scale in positive.items()
            ),
            self.minkowski_sum(
                (scale, identifier) for identifier, scale in negative.items()
            ),
        )
        return DCMinkowskiCancellation(
            source=form,
            reduced=reduced,
            positive_atoms_before=positive_before,
            negative_atoms_before=negative_before,
            common_atoms=len(common),
            positive_atoms_after=len(positive),
            negative_atoms_after=len(negative),
            factored_hulls=factored_hulls,
        )

    def relu(self, form: DCForm) -> DCForm:
        return DCForm(self.convex_hull((form.positive, form.negative)), form.negative)

    def evaluate_many(
        self,
        nodes: Sequence[int],
        point: Sequence[Any],
    ) -> tuple[SupportEvaluation, ...]:
        """Evaluate several DAG roots with one shared exact memo."""

        x = tuple(Fraction(value) for value in point)
        roots = tuple(int(node) for node in nodes)
        if len(x) != self.dimension or any(
            not 0 <= node < len(self._nodes) for node in roots
        ):
            raise DCSupportRefusal("one support evaluation has the wrong shape")
        memo: dict[int, SupportEvaluation] = {}

        def visit(identifier: int) -> SupportEvaluation:
            found = memo.get(identifier)
            if found is not None:
                return found
            current = self._nodes[identifier]
            if current.kind == "leaf":
                result = SupportEvaluation(
                    sum((a * b for a, b in zip(current.row, x, strict=True)), Fraction(0)),
                    current.row,
                )
            elif current.kind == "sum":
                children = tuple((scale, visit(child)) for scale, child in current.terms)
                vertex = tuple(
                    sum((scale * child.vertex[index] for scale, child in children), Fraction(0))
                    for index in range(self.dimension)
                )
                result = SupportEvaluation(
                    sum((scale * child.value for scale, child in children), Fraction(0)),
                    vertex,
                )
            elif current.kind == "hull":
                result = max(
                    (visit(child) for child in current.children),
                    key=lambda packet: (packet.value, packet.vertex),
                )
            else:  # pragma: no cover - construction invariant
                raise DCSupportResidual("an interned support node has an unknown kind")
            memo[identifier] = result
            return result

        return tuple(visit(node) for node in roots)

    def evaluate(self, node: int, point: Sequence[Any]) -> SupportEvaluation:
        return self.evaluate_many((node,), point)[0]

    def evaluate_forms(
        self,
        forms: Sequence[DCForm],
        point: Sequence[Any],
    ) -> tuple[Fraction, ...]:
        roots = tuple(
            node
            for form in forms
            for node in (form.positive, form.negative)
        )
        packets = self.evaluate_many(roots, point)
        return tuple(
            packets[2 * index].value - packets[2 * index + 1].value
            for index in range(len(forms))
        )

    def evaluate_form(self, form: DCForm, point: Sequence[Any]) -> Fraction:
        return self.evaluate_forms((form,), point)[0]

    def active_difference(self, form: DCForm, point: Sequence[Any]) -> ExactRow:
        positive, negative = self.evaluate_many(
            (form.positive, form.negative),
            point,
        )
        return tuple(a - b for a, b in zip(positive.vertex, negative.vertex, strict=True))

    def colored_classifier(self, forms: Sequence[DCForm]) -> ColoredSupportClassifier:
        """Put several DC scores over one exact common support denominator."""

        packet = tuple(forms)
        if not packet:
            raise DCSupportRefusal("a colored classifier needs at least one score")
        negatives = tuple(form.negative for form in packet)
        common = self.minkowski_sum((Fraction(1), node) for node in negatives)
        colored = tuple(
            self.minkowski_sum(
                ((Fraction(1), form.positive),)
                + tuple(
                    (Fraction(1), negative)
                    for other, negative in enumerate(negatives)
                    if other != index
                )
            )
            for index, form in enumerate(packet)
        )
        envelope = self.convex_hull(colored)
        return ColoredSupportClassifier(self, common, colored, envelope)


def target_indicator_support_classifier(
    classifier: ColoredSupportClassifier,
    *,
    target: int,
) -> TargetIndicatorSupportClassifier:
    """Quotient native colors to ``target`` versus ordered wrong groups.

    The lower and higher wrong classes are kept as separate convex hulls only
    to preserve the source classifier's first-index tie policy.  Within each
    wrong group, the first attaining class is immaterial to the target
    indicator.  The original global envelope remains a literal envelope of
    the grouped supports, so no support vertex or normal fan is formed.
    """

    classes = classifier.class_supports
    selected = int(target)
    if not 0 <= selected < len(classes):
        raise DCSupportRefusal("the target support color is out of range")

    groups: list[tuple[int, ...]] = []
    supports: list[int] = []
    if selected:
        groups.append(tuple(range(selected)))
        supports.append(classifier.arena.convex_hull(classes[:selected]))
    target_group = len(groups)
    groups.append((selected,))
    supports.append(classes[selected])
    if selected + 1 < len(classes):
        groups.append(tuple(range(selected + 1, len(classes))))
        supports.append(classifier.arena.convex_hull(classes[selected + 1 :]))

    grouped = ColoredSupportClassifier(
        arena=classifier.arena,
        common_negative=classifier.common_negative,
        class_supports=tuple(supports),
        envelope=classifier.envelope,
    )
    if tuple(index for group in groups for index in group) != tuple(range(len(classes))):
        raise DCSupportResidual("the target-priority quotient lost a source color")
    return TargetIndicatorSupportClassifier(
        source=classifier,
        grouped=grouped,
        target=selected,
        target_group=target_group,
        groups=tuple(groups),
    )


def _upper_line_envelope(lines: Iterable[Sequence[Any]]) -> SupportLineEnvelope:
    """Canonical exact maximum of finitely many affine scalar functions."""

    best: dict[Fraction, Fraction] = {}
    for offered in lines:
        body = tuple(Fraction(value) for value in offered)
        if len(body) != 2:
            raise DCSupportRefusal("one scalar support line is not slope/intercept")
        slope, intercept = body
        if slope not in best or intercept > best[slope]:
            best[slope] = intercept
    if not best:
        raise DCSupportRefusal("a scalar support envelope is empty")

    stack: list[ExactRow] = []
    starts: list[Fraction | None] = []
    for slope, intercept in sorted(best.items()):
        start: Fraction | None = None
        while stack:
            previous_slope, previous_intercept = stack[-1]
            crossing = (previous_intercept - intercept) / (slope - previous_slope)
            previous_start = starts[-1]
            if previous_start is None or crossing > previous_start:
                start = crossing
                break
            stack.pop()
            starts.pop()
        if not stack:
            start = None
        stack.append((slope, intercept))
        starts.append(start)
    if starts[0] is not None or any(
        left is None or right is None or left >= right
        for left, right in zip(starts[1:], starts[2:], strict=False)
    ):
        raise DCSupportResidual("a scalar support envelope has invalid breakpoints")
    return SupportLineEnvelope(tuple(stack), tuple(starts))


def _scale_line_envelope(
    envelope: SupportLineEnvelope,
    coefficient: Fraction,
) -> SupportLineEnvelope:
    scale = Fraction(coefficient)
    if scale <= 0:
        raise DCSupportRefusal("a support-line scale must be positive")
    return SupportLineEnvelope(
        tuple((scale * slope, scale * intercept) for slope, intercept in envelope.lines),
        envelope.starts,
    )


def _sum_line_envelopes(
    left: SupportLineEnvelope,
    right: SupportLineEnvelope,
) -> SupportLineEnvelope:
    """Exact pointwise sum of two convex piecewise-affine functions."""

    breaks = tuple(
        sorted(
            {
                start
                for start in left.starts[1:] + right.starts[1:]
                if start is not None
            }
        )
    )
    left_index = right_index = 0
    lines: list[ExactRow] = []
    for start in (None,) + breaks:
        if start is not None:
            while (
                left_index + 1 < len(left.starts)
                and left.starts[left_index + 1] is not None
                and left.starts[left_index + 1] <= start
            ):
                left_index += 1
            while (
                right_index + 1 < len(right.starts)
                and right.starts[right_index + 1] is not None
                and right.starts[right_index + 1] <= start
            ):
                right_index += 1
        left_line = left.lines[left_index]
        right_line = right.lines[right_index]
        lines.append(
            (
                left_line[0] + right_line[0],
                left_line[1] + right_line[1],
            )
        )
    return _upper_line_envelope(lines)


def _upper_vertex_line_envelope(
    lines: Iterable[SupportVertexLine],
) -> SupportVertexLineEnvelope:
    best: dict[Fraction, SupportVertexLine] = {}
    for line in lines:
        if len(line.vertex) == 0:
            raise DCSupportRefusal("one scalar support line lost its ambient vertex")
        prior = best.get(line.slope)
        if prior is None or (line.intercept, line.vertex) > (prior.intercept, prior.vertex):
            best[line.slope] = line
    if not best:
        raise DCSupportRefusal("a scalar support-vertex envelope is empty")
    stack: list[SupportVertexLine] = []
    starts: list[Fraction | None] = []
    for slope, line in sorted(best.items()):
        start: Fraction | None = None
        while stack:
            previous = stack[-1]
            crossing = (previous.intercept - line.intercept) / (slope - previous.slope)
            previous_start = starts[-1]
            if previous_start is None or crossing > previous_start:
                start = crossing
                break
            stack.pop()
            starts.pop()
        if not stack:
            start = None
        stack.append(line)
        starts.append(start)
    if starts[0] is not None or any(
        left is None or right is None or left >= right
        for left, right in zip(starts[1:], starts[2:], strict=False)
    ):
        raise DCSupportResidual("a scalar support-vertex envelope has invalid breakpoints")
    return SupportVertexLineEnvelope(tuple(stack), tuple(starts))


def merge_support_vertex_line_envelopes(
    envelopes: Sequence[SupportVertexLineEnvelope],
) -> SupportVertexLineEnvelope:
    """Return the exact upper envelope of several vertex-owned envelopes.

    A line discarded inside one source envelope cannot become exposed after
    taking a maximum with additional envelopes.  Consequently the active
    lines retained by the inputs are a complete exact candidate roster for
    the merged support.  This is the one-dimensional convex-hull action used
    by target-versus-ordered-rest reads; it does not expand either ambient
    support polytope.
    """

    packet = tuple(envelopes)
    if not packet:
        raise DCSupportRefusal("a merged support-vertex envelope is empty")
    return _upper_vertex_line_envelope(
        line for envelope in packet for line in envelope.lines
    )


def _scale_vertex_line_envelope(
    envelope: SupportVertexLineEnvelope,
    coefficient: Fraction,
) -> SupportVertexLineEnvelope:
    scale = Fraction(coefficient)
    if scale <= 0:
        raise DCSupportRefusal("a support-vertex line scale must be positive")
    return SupportVertexLineEnvelope(
        tuple(
            SupportVertexLine(
                scale * line.slope,
                scale * line.intercept,
                tuple(scale * value for value in line.vertex),
            )
            for line in envelope.lines
        ),
        envelope.starts,
    )


def _sum_vertex_line_envelopes(
    left: SupportVertexLineEnvelope,
    right: SupportVertexLineEnvelope,
) -> SupportVertexLineEnvelope:
    breaks = tuple(
        sorted(
            {
                start
                for start in left.starts[1:] + right.starts[1:]
                if start is not None
            }
        )
    )
    left_index = right_index = 0
    lines: list[SupportVertexLine] = []
    for start in (None,) + breaks:
        if start is not None:
            while (
                left_index + 1 < len(left.starts)
                and left.starts[left_index + 1] is not None
                and left.starts[left_index + 1] <= start
            ):
                left_index += 1
            while (
                right_index + 1 < len(right.starts)
                and right.starts[right_index + 1] is not None
                and right.starts[right_index + 1] <= start
            ):
                right_index += 1
        left_line = left.lines[left_index]
        right_line = right.lines[right_index]
        lines.append(
            SupportVertexLine(
                left_line.slope + right_line.slope,
                left_line.intercept + right_line.intercept,
                tuple(
                    a + b
                    for a, b in zip(left_line.vertex, right_line.vertex, strict=True)
                ),
            )
        )
    return _upper_vertex_line_envelope(lines)


def support_vertex_line_envelopes(
    arena: SupportArena,
    nodes: Sequence[int],
    *,
    axis: Sequence[Any],
    base: Sequence[Any],
) -> tuple[SupportVertexLineEnvelope, ...]:
    """Project support roots to a line while retaining active exact vertices."""

    direction = tuple(Fraction(value) for value in axis)
    offset = tuple(Fraction(value) for value in base)
    roots = tuple(int(node) for node in nodes)
    if (
        len(direction) != arena.dimension
        or len(offset) != arena.dimension
        or not any(direction)
        or any(not 0 <= node < len(arena.nodes) for node in roots)
    ):
        raise DCSupportRefusal("one scalar support-vertex projection is ill-typed")
    zero_line = SupportVertexLine(
        Fraction(0),
        Fraction(0),
        (Fraction(0),) * arena.dimension,
    )
    zero = SupportVertexLineEnvelope((zero_line,), (None,))
    envelopes: list[SupportVertexLineEnvelope] = []
    for node in arena.nodes:
        if node.kind == "leaf":
            envelopes.append(
                SupportVertexLineEnvelope(
                    (
                        SupportVertexLine(
                            sum(
                                (value * coordinate for value, coordinate in zip(node.row, direction, strict=True)),
                                Fraction(0),
                            ),
                            sum(
                                (value * coordinate for value, coordinate in zip(node.row, offset, strict=True)),
                                Fraction(0),
                            ),
                            node.row,
                        ),
                    ),
                    (None,),
                )
            )
        elif node.kind == "sum":
            result = zero
            for coefficient, child in node.terms:
                result = _sum_vertex_line_envelopes(
                    result,
                    _scale_vertex_line_envelope(envelopes[child], coefficient),
                )
            envelopes.append(result)
        elif node.kind == "hull":
            envelopes.append(
                _upper_vertex_line_envelope(
                    line
                    for child in node.children
                    for line in envelopes[child].lines
                )
            )
        else:  # pragma: no cover - construction invariant
            raise DCSupportResidual("a scalar support-vertex projection met an unknown node kind")
    result = tuple(envelopes[node] for node in roots)
    for with_vertices in result:
        stripped = SupportLineEnvelope(
            tuple((line.slope, line.intercept) for line in with_vertices.lines),
            with_vertices.starts,
        )
        for line in with_vertices.lines:
            if (
                sum((a * b for a, b in zip(line.vertex, direction, strict=True)), Fraction(0))
                != line.slope
                or sum((a * b for a, b in zip(line.vertex, offset, strict=True)), Fraction(0))
                != line.intercept
            ):
                raise DCSupportResidual("one retained support vertex does not own its line")
        if stripped.lines != tuple((line.slope, line.intercept) for line in with_vertices.lines):
            raise DCSupportResidual("one support-vertex line strip changed")
    return result


def reachable_support_vertex_line_envelopes(
    arena: SupportArena,
    nodes: Sequence[int],
    *,
    axis: Sequence[Any],
    base: Sequence[Any],
) -> tuple[SupportVertexLineEnvelope, ...]:
    """Project only the ancestor closure of selected support roots.

    The returned envelopes are exactly the same objects as
    :func:`support_vertex_line_envelopes` would select.  Unrelated interned
    history is never evaluated, which is load-bearing after construction-local
    common-factor rewrites add alternative roots to a shared arena.
    """

    direction = tuple(Fraction(value) for value in axis)
    offset = tuple(Fraction(value) for value in base)
    roots = tuple(int(node) for node in nodes)
    all_nodes = arena.nodes
    if (
        len(direction) != arena.dimension
        or len(offset) != arena.dimension
        or not any(direction)
        or any(not 0 <= node < len(all_nodes) for node in roots)
    ):
        raise DCSupportRefusal("one reachable support-line projection is ill-typed")
    reachable: set[int] = set()

    def mark(identifier: int) -> None:
        if identifier in reachable:
            return
        reachable.add(identifier)
        node = all_nodes[identifier]
        if node.kind == "sum":
            for _coefficient, child in node.terms:
                mark(child)
        elif node.kind == "hull":
            for child in node.children:
                mark(child)

    for root in roots:
        mark(root)
    zero_line = SupportVertexLine(
        Fraction(0),
        Fraction(0),
        (Fraction(0),) * arena.dimension,
    )
    zero = SupportVertexLineEnvelope((zero_line,), (None,))
    envelopes: dict[int, SupportVertexLineEnvelope] = {}
    for identifier in sorted(reachable):
        node = all_nodes[identifier]
        if node.kind == "leaf":
            result = SupportVertexLineEnvelope(
                (
                    SupportVertexLine(
                        sum(
                            (
                                value * coordinate
                                for value, coordinate in zip(
                                    node.row, direction, strict=True
                                )
                            ),
                            Fraction(0),
                        ),
                        sum(
                            (
                                value * coordinate
                                for value, coordinate in zip(
                                    node.row, offset, strict=True
                                )
                            ),
                            Fraction(0),
                        ),
                        node.row,
                    ),
                ),
                (None,),
            )
        elif node.kind == "sum":
            result = zero
            for coefficient, child in node.terms:
                result = _sum_vertex_line_envelopes(
                    result,
                    _scale_vertex_line_envelope(envelopes[child], coefficient),
                )
        elif node.kind == "hull":
            result = _upper_vertex_line_envelope(
                line
                for child in node.children
                for line in envelopes[child].lines
            )
        else:  # pragma: no cover - SupportArena construction invariant
            raise DCSupportResidual(
                "a reachable support-line projection met an unknown node kind"
            )
        envelopes[identifier] = result

    selected = tuple(envelopes[root] for root in roots)
    for envelope in selected:
        for line in envelope.lines:
            if (
                sum(
                    (a * b for a, b in zip(line.vertex, direction, strict=True)),
                    Fraction(0),
                )
                != line.slope
                or sum(
                    (a * b for a, b in zip(line.vertex, offset, strict=True)),
                    Fraction(0),
                )
                != line.intercept
            ):
                raise DCSupportResidual(
                    "one reachable support-line vertex lost its exact projection"
                )
    return selected


def support_line_envelopes(
    arena: SupportArena,
    nodes: Sequence[int],
    *,
    axis: Sequence[Any],
    base: Sequence[Any],
) -> tuple[SupportLineEnvelope, ...]:
    """Project support-DAG roots onto ``base + q * axis`` exactly.

    Linear projection commutes with both Minkowski sum and convex hull.  The
    resulting one-dimensional support functions therefore retain only their
    upper affine envelopes; no ambient support vertex or activation cell is
    expanded.
    """

    direction = tuple(Fraction(value) for value in axis)
    offset = tuple(Fraction(value) for value in base)
    roots = tuple(int(node) for node in nodes)
    if (
        len(direction) != arena.dimension
        or len(offset) != arena.dimension
        or not any(direction)
        or any(not 0 <= node < len(arena.nodes) for node in roots)
    ):
        raise DCSupportRefusal("one scalar support projection is ill-typed")

    envelopes: list[SupportLineEnvelope] = []
    zero = _upper_line_envelope(((Fraction(0), Fraction(0)),))
    for node in arena.nodes:
        if node.kind == "leaf":
            envelopes.append(
                _upper_line_envelope(
                    (
                        (
                            sum(
                                (value * coordinate for value, coordinate in zip(node.row, direction, strict=True)),
                                Fraction(0),
                            ),
                            sum(
                                (value * coordinate for value, coordinate in zip(node.row, offset, strict=True)),
                                Fraction(0),
                            ),
                        ),
                    )
                )
            )
        elif node.kind == "sum":
            result = zero
            for coefficient, child in node.terms:
                result = _sum_line_envelopes(
                    result,
                    _scale_line_envelope(envelopes[child], coefficient),
                )
            envelopes.append(result)
        elif node.kind == "hull":
            envelopes.append(
                _upper_line_envelope(
                    line
                    for child in node.children
                    for line in envelopes[child].lines
                )
            )
        else:  # pragma: no cover - construction invariant
            raise DCSupportResidual("a scalar support projection met an unknown node kind")
    return tuple(envelopes[node] for node in roots)


def colored_support_line_partition(
    classifier: ColoredSupportClassifier,
    *,
    axis: Sequence[Any],
    base: Sequence[Any],
) -> ColoredSupportLinePartition:
    """Return the exact native-color partition of one affine input line."""

    direction = tuple(Fraction(value) for value in axis)
    offset = tuple(Fraction(value) for value in base)
    class_envelopes = support_line_envelopes(
        classifier.arena,
        classifier.class_supports,
        axis=direction,
        base=offset,
    )

    best: dict[Fraction, tuple[Fraction, int]] = {}
    for color, envelope in enumerate(class_envelopes):
        for slope, intercept in envelope.lines:
            found = best.get(slope)
            if found is None or intercept > found[0] or (
                intercept == found[0] and color < found[1]
            ):
                best[slope] = (intercept, color)

    stack: list[tuple[Fraction, Fraction, int]] = []
    starts: list[Fraction | None] = []
    for slope, (intercept, color) in sorted(best.items()):
        start: Fraction | None = None
        while stack:
            previous_slope, previous_intercept, _previous_color = stack[-1]
            crossing = (previous_intercept - intercept) / (slope - previous_slope)
            previous_start = starts[-1]
            if previous_start is None or crossing > previous_start:
                start = crossing
                break
            stack.pop()
            starts.pop()
        if not stack:
            start = None
        stack.append((slope, intercept, color))
        starts.append(start)

    segments = tuple(
        ColoredSupportLineSegment(
            lower=starts[index],
            upper=starts[index + 1] if index + 1 < len(starts) else None,
            slope=slope,
            intercept=intercept,
            color=color,
        )
        for index, (slope, intercept, color) in enumerate(stack)
    )
    return ColoredSupportLinePartition(
        axis=direction,
        base=offset,
        class_envelopes=class_envelopes,
        segments=segments,
    )


def colored_support_vertex_line_partition(
    classifier: ColoredSupportClassifier,
    *,
    axis: Sequence[Any],
    base: Sequence[Any],
) -> ColoredSupportVertexLinePartition:
    """Return the native color partition with every ambient vertex retained.

    This is extensionally identical to :func:`colored_support_line_partition`.
    Its extra field is provenance, not a different selector: first color wins
    an exact cross-class tie, while the existing per-class vertex owner has
    already resolved same-slope duplicates deterministically.
    """

    direction = tuple(Fraction(value) for value in axis)
    offset = tuple(Fraction(value) for value in base)
    class_envelopes = support_vertex_line_envelopes(
        classifier.arena,
        classifier.class_supports,
        axis=direction,
        base=offset,
    )
    best: dict[Fraction, tuple[SupportVertexLine, int]] = {}
    for color, envelope in enumerate(class_envelopes):
        for line in envelope.lines:
            found = best.get(line.slope)
            if found is None or line.intercept > found[0].intercept or (
                line.intercept == found[0].intercept and color < found[1]
            ):
                best[line.slope] = (line, color)

    stack: list[tuple[SupportVertexLine, int]] = []
    starts: list[Fraction | None] = []
    for slope, (line, color) in sorted(best.items()):
        start: Fraction | None = None
        while stack:
            previous, _previous_color = stack[-1]
            crossing = (previous.intercept - line.intercept) / (
                line.slope - previous.slope
            )
            previous_start = starts[-1]
            if previous_start is None or crossing > previous_start:
                start = crossing
                break
            stack.pop()
            starts.pop()
        if not stack:
            start = None
        stack.append((line, color))
        starts.append(start)

    segments = tuple(
        ColoredSupportVertexLineSegment(
            lower=starts[index],
            upper=starts[index + 1] if index + 1 < len(starts) else None,
            slope=line.slope,
            intercept=line.intercept,
            color=color,
            vertex=line.vertex,
        )
        for index, (line, color) in enumerate(stack)
    )
    stripped = colored_support_line_partition(
        classifier,
        axis=direction,
        base=offset,
    )
    if tuple(
        (segment.lower, segment.upper, segment.slope, segment.intercept, segment.color)
        for segment in segments
    ) != tuple(
        (segment.lower, segment.upper, segment.slope, segment.intercept, segment.color)
        for segment in stripped.segments
    ):
        raise DCSupportResidual(
            "the ambient-vertex colored partition changed the native line action"
        )
    return ColoredSupportVertexLinePartition(
        axis=direction,
        base=offset,
        class_envelopes=class_envelopes,
        segments=segments,
    )


def permutahedron_support(
    point: Sequence[Any],
    *,
    target_rank: int = 2,
) -> PermutahedronEvaluation:
    """Evaluate the standard permutahedron and its target-rank color.

    The vertex set consists of all permutations of ``0,...,d-1``.  The
    rearrangement inequality assigns increasing coefficients to increasing
    coordinates.  Hence its normal fan is the complete coordinate-order fan,
    while the coordinate receiving coefficient ``d-target_rank`` is exactly
    the requested rank label.  Input-index order totalizes equal coordinates.
    """

    x = tuple(Fraction(value) for value in point)
    dimension = len(x)
    if (
        dimension == 0
        or isinstance(target_rank, bool)
        or not isinstance(target_rank, int)
        or not 1 <= target_rank <= dimension
    ):
        raise DCSupportRefusal("the permutahedron support request is ill-typed")
    order = tuple(sorted(range(dimension), key=lambda index: (x[index], index)))
    vertex = [Fraction(0)] * dimension
    for coefficient, coordinate in enumerate(order):
        vertex[coordinate] = Fraction(coefficient)
    packet = tuple(vertex)
    return PermutahedronEvaluation(
        value=sum((a * b for a, b in zip(packet, x, strict=True)), Fraction(0)),
        vertex=packet,
        ascending_order=order,
        target=order[-target_rank],
        tied=len(set(x)) != dimension,
    )


def target_rank_truth_cones(
    dimension: int,
    *,
    target_rank: int = 2,
) -> tuple[TargetRankTruthCone, ...]:
    """Return the coarsest labelled convex rank-cone roster.

    For a fixed target coordinate ``t`` and a fixed set ``H`` of
    ``target_rank-1`` coordinates above it, the truth region is

    ``x_h >= x_t >= x_l`` for every ``h in H`` and ``l not in H union {t}``.

    These full-dimensional cones have disjoint interiors and cover the input
    space up to coordinate ties.  Exchangeability gives every cone mass
    ``1 / (dimension * choose(dimension-1, target_rank-1))`` under any iid
    continuous coordinate law, including the standard Gaussian.  The full
    coordinate-order fan is therefore unnecessary for a target-rank color
    valuation.
    """

    if (
        isinstance(dimension, bool)
        or not isinstance(dimension, int)
        or dimension <= 0
        or isinstance(target_rank, bool)
        or not isinstance(target_rank, int)
        or not 1 <= target_rank <= dimension
    ):
        raise DCSupportRefusal("the target-rank truth-cone request is ill-typed")

    per_cone_mass = Fraction(1, dimension * comb(dimension - 1, target_rank - 1))
    result: list[TargetRankTruthCone] = []
    for target in range(dimension):
        others = tuple(index for index in range(dimension) if index != target)
        for higher in combinations(others, target_rank - 1):
            higher_set = set(higher)
            lower = tuple(index for index in others if index not in higher_set)
            rows = tuple(
                tuple(
                    Fraction(int(coordinate == upper) - int(coordinate == target))
                    for coordinate in range(dimension)
                )
                for upper in higher
            ) + tuple(
                tuple(
                    Fraction(int(coordinate == target) - int(coordinate == below))
                    for coordinate in range(dimension)
                )
                for below in lower
            )
            witness = tuple(
                Fraction(1 if coordinate in higher_set else 0 if coordinate == target else -1)
                for coordinate in range(dimension)
            )
            result.append(
                TargetRankTruthCone(
                    dimension=dimension,
                    target_rank=target_rank,
                    target=target,
                    higher=tuple(higher),
                    lower=lower,
                    rows=rows,
                    witness=witness,
                    gaussian_mass=per_cone_mass,
                    braid_chambers=factorial(len(higher)) * factorial(len(lower)),
                )
            )
    return tuple(result)


def convex_hull_vertices_2d(points: Iterable[Sequence[Any]]) -> tuple[ExactRow, ...]:
    """Return the exact counterclockwise extreme-vertex cycle in R2."""

    packet = sorted(set(tuple(Fraction(value) for value in point) for point in points))
    if any(len(point) != 2 for point in packet):
        raise DCSupportRefusal("an exact support polygon point left R2")
    if len(packet) <= 1:
        return tuple(packet)

    def cross(left: ExactRow, middle: ExactRow, right: ExactRow) -> Fraction:
        return (
            (middle[0] - left[0]) * (right[1] - left[1])
            - (middle[1] - left[1]) * (right[0] - left[0])
        )

    lower: list[ExactRow] = []
    for point in packet:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[ExactRow] = []
    for point in reversed(packet):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return tuple(lower[:-1] + upper[:-1])


def minkowski_sum_polygon_vertices_2d(
    left: Sequence[Sequence[Any]],
    right: Sequence[Sequence[Any]],
) -> tuple[ExactRow, ...]:
    """Return the exact convex cycle of an R2 Minkowski sum.

    Full-dimensional convex polygon edge directions are already cyclically
    sorted, so their sums are obtained by one linear merge.  Points and
    segments use the small exact Cartesian fallback.  This avoids the
    quadratic vertex-product expansion that defeats compact support-DAG
    projections even though a planar Minkowski sum has at most ``n+m``
    vertices.
    """

    first = convex_hull_vertices_2d(left)
    second = convex_hull_vertices_2d(right)
    if not first or not second:
        raise DCSupportRefusal("a Minkowski polygon operand is empty")

    def add(a: ExactRow, b: ExactRow) -> ExactRow:
        return (a[0] + b[0], a[1] + b[1])

    if len(first) < 3 or len(second) < 3:
        return convex_hull_vertices_2d(add(a, b) for a in first for b in second)

    def rotate(packet: tuple[ExactRow, ...]) -> tuple[ExactRow, ...]:
        start = min(range(len(packet)), key=lambda index: (packet[index][1], packet[index][0]))
        return packet[start:] + packet[:start]

    def edges(packet: tuple[ExactRow, ...]) -> tuple[ExactRow, ...]:
        return tuple(
            (
                packet[(index + 1) % len(packet)][0] - packet[index][0],
                packet[(index + 1) % len(packet)][1] - packet[index][1],
            )
            for index in range(len(packet))
        )

    first = rotate(first)
    second = rotate(second)
    first_edges = edges(first)
    second_edges = edges(second)
    i = j = 0
    current = add(first[0], second[0])
    points = [current]
    while i < len(first_edges) or j < len(second_edges):
        if i == len(first_edges):
            step = second_edges[j]
            j += 1
        elif j == len(second_edges):
            step = first_edges[i]
            i += 1
        else:
            left_edge = first_edges[i]
            right_edge = second_edges[j]
            cross = left_edge[0] * right_edge[1] - left_edge[1] * right_edge[0]
            if cross > 0:
                step = left_edge
                i += 1
            elif cross < 0:
                step = right_edge
                j += 1
            else:
                step = add(left_edge, right_edge)
                i += 1
                j += 1
        current = add(current, step)
        points.append(current)
    if points[-1] != points[0]:
        raise DCSupportResidual("the exact Minkowski edge merge did not close")
    return convex_hull_vertices_2d(points[:-1])


def support_polygon_vertices_2d(arena: SupportArena, node: int) -> tuple[ExactRow, ...]:
    """Expand one exact R2 support DAG root, pruning after every operation."""

    if arena.dimension != 2 or not 0 <= node < len(arena.nodes):
        raise DCSupportRefusal("the exact support-polygon request is ill-typed")
    memo: dict[int, tuple[ExactRow, ...]] = {}

    def scale(coefficient: Fraction, row: ExactRow) -> ExactRow:
        return tuple(coefficient * value for value in row)

    def visit(identifier: int) -> tuple[ExactRow, ...]:
        found = memo.get(identifier)
        if found is not None:
            return found
        current = arena.nodes[identifier]
        if current.kind == "leaf":
            result = (current.row,)
        elif current.kind == "hull":
            result = convex_hull_vertices_2d(
                point for child in current.children for point in visit(child)
            )
        elif current.kind == "sum":
            result: tuple[ExactRow, ...] = ((Fraction(0), Fraction(0)),)
            for coefficient, child in current.terms:
                child_vertices = tuple(scale(coefficient, point) for point in visit(child))
                result = minkowski_sum_polygon_vertices_2d(
                    result,
                    child_vertices,
                )
        else:  # pragma: no cover - construction invariant
            raise DCSupportResidual("an exact support polygon met an unknown node kind")
        memo[identifier] = result
        return result

    return visit(node)


def compile_bias_free_relu_rnn_dc(
    input_weights: Sequence[Any],
    recurrent_weights: Sequence[Sequence[Any]],
    output_weights: Sequence[Sequence[Any]],
    *,
    time_steps: int,
) -> ExactReluRNNDCProgram:
    """Compile all terminal logits of a scalar-input bias-free ReLU RNN."""

    w_in = tuple(Fraction(value) for value in input_weights)
    w_hh = tuple(tuple(Fraction(value) for value in row) for row in recurrent_weights)
    w_out = tuple(tuple(Fraction(value) for value in row) for row in output_weights)
    width = len(w_in)
    if (
        isinstance(time_steps, bool)
        or not isinstance(time_steps, int)
        or time_steps <= 0
        or width == 0
        or len(w_hh) != width
        or any(len(row) != width for row in w_hh)
        or not w_out
        or any(len(row) != width for row in w_out)
    ):
        raise DCSupportRefusal("the recurrent DC compiler received incompatible shapes")

    arena = SupportArena(time_steps)
    zero_form = DCForm(arena.zero, arena.zero)
    hidden = tuple(zero_form for _ in range(width))
    for time in range(time_steps):
        unit = tuple(Fraction(int(index == time)) for index in range(time_steps))
        next_hidden: list[DCForm] = []
        for target in range(width):
            terms: list[tuple[Fraction, DCForm]] = [(w_in[target], arena.linear(unit))]
            terms.extend((w_hh[target][source], hidden[source]) for source in range(width))
            next_hidden.append(arena.relu(arena.combine(terms)))
        hidden = tuple(next_hidden)

    logits = tuple(
        arena.combine((row[unit], hidden[unit]) for unit in range(width))
        for row in w_out
    )
    return ExactReluRNNDCProgram(
        arena=arena,
        hidden=hidden,
        logits=logits,
        time_steps=time_steps,
        hidden_width=width,
        input_dimension=time_steps,
    )
