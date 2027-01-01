"""Exact validator for finite region-local action-cover proofs.

The proof language is a binary affine split tree.  The validator derives every
child polyhedron from its parent, so a caller cannot assert that children cover
their parent.  Feasible leaves are tied to a caller-supplied *complete compiled
action owner* at a strict rational seed, and exact nonnegative multiplier
packets prove that the derived leaf rows imply every condition returned by that
owner.  Infeasible leaves pay an exact Farkas contradiction.  Every positive /
negative feasible-leaf pair induced by an internal split pays either a public
SupportDAG transition at a relative-interior face seed or an exact Farkas
certificate that the pair does not meet.

This module neither discovers the split tree nor enumerates a global candidate
domain.  Candidate completeness descends from the complete action compiled at
each covered leaf.  The public owner adapter supplied to ``validate`` is part
of the certificate identity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from fractions import Fraction
import hashlib
import json
from typing import Any, Callable, Mapping, Sequence, TypeAlias


ExactRow: TypeAlias = tuple[Fraction, ...]


class RegionLocalCoverageProofRefusal(ValueError):
    """A proof packet, owner snapshot, or exact certificate is invalid."""


@dataclass(frozen=True)
class RegionLocalAffineRow:
    """The closed affine halfspace ``normal.x + offset >= 0``."""

    normal: Sequence[Any]
    offset: Any


@dataclass(frozen=True)
class RegionLocalCoverageRegion:
    dimension: int
    h_rows: Sequence[RegionLocalAffineRow]


@dataclass(frozen=True)
class RegionLocalActionCondition:
    condition_id: str
    row: RegionLocalAffineRow


@dataclass(frozen=True)
class RegionLocalCompiledAction:
    """Complete owner output at one strict leaf seed.

    ``conditions`` is the owner's complete local action-condition roster.
    ``candidate_roster_digest`` binds the complete target-candidate roster in
    that compiled action without asking this validator to enumerate global
    target/wrong pairs.
    """

    owner_id: str
    mechanical_state_digest: str
    target_chain_digest: str
    candidate_roster_digest: str
    conditions: Sequence[RegionLocalActionCondition]
    action_digest: str


@dataclass(frozen=True)
class RegionLocalCompiledTransition:
    """Public SupportDAG transition binding for one internal facet."""

    owner_id: str
    support_dag_transition_digest: str
    positive_action_digest: str
    negative_action_digest: str
    split_row_digest: str
    face_seed_digest: str
    transition_digest: str


@dataclass(frozen=True)
class RegionLocalImplicationCertificate:
    """Prove ``condition = sum(lambda_i*h_i) + constant_slack`` exactly."""

    condition_id: str
    multipliers: Sequence[Any]
    constant_slack: Any = 0


@dataclass(frozen=True)
class RegionLocalFarkasContradiction:
    """Prove infeasibility by ``lambda>=0``, zero normal, negative offset."""

    multipliers: Sequence[Any]


@dataclass(frozen=True)
class RegionLocalSplitNode:
    node_id: str
    split_row: RegionLocalAffineRow
    positive_child_id: str
    negative_child_id: str


@dataclass(frozen=True)
class RegionLocalFeasibleLeaf:
    node_id: str
    strict_seed: Sequence[Any]
    compiled_action_digest: str
    implications: Sequence[RegionLocalImplicationCertificate]


@dataclass(frozen=True)
class RegionLocalInfeasibleLeaf:
    node_id: str
    contradiction: RegionLocalFarkasContradiction


RegionLocalCoverageNode: TypeAlias = (
    RegionLocalSplitNode | RegionLocalFeasibleLeaf | RegionLocalInfeasibleLeaf
)


@dataclass(frozen=True)
class RegionLocalPairedTransitionFacet:
    split_node_id: str
    positive_leaf_id: str
    negative_leaf_id: str
    face_seed: Sequence[Any]
    compiled_transition_digest: str


@dataclass(frozen=True)
class RegionLocalInfeasibleFacet:
    split_node_id: str
    positive_leaf_id: str
    negative_leaf_id: str
    contradiction: RegionLocalFarkasContradiction


RegionLocalFacetCertificate: TypeAlias = (
    RegionLocalPairedTransitionFacet | RegionLocalInfeasibleFacet
)


@dataclass(frozen=True)
class RegionLocalCoverageProof:
    region: RegionLocalCoverageRegion
    root_node_id: str
    nodes: Sequence[RegionLocalCoverageNode]
    facet_certificates: Sequence[RegionLocalFacetCertificate]
    unresolved_candidates: Sequence[Any] = ()
    frontier: Sequence[Any] = ()


@dataclass(frozen=True)
class RegionLocalCoverageValidation:
    status: str
    proof_schema_digest: str
    region_digest: str
    proof_digest: str
    split_nodes: int
    feasible_leaves: int
    infeasible_leaves: int
    implication_certificates: int
    farkas_contradictions: int
    paired_transition_facets: int
    infeasible_facets: int
    compiled_action_owner_id: str
    compiled_transition_owner_id: str | None
    compiled_action_digests: tuple[str, ...]
    compiled_candidate_roster_digests: tuple[str, ...]
    compiled_transition_digests: tuple[str, ...]
    implication_residuals: tuple[Mapping[str, Any], ...]
    contradiction_residuals: tuple[Mapping[str, Any], ...]
    maximum_residual_numerator: int
    unresolved_candidates: tuple[Any, ...] = ()
    frontier: tuple[Any, ...] = ()


CompileActionOwner: TypeAlias = Callable[[ExactRow], RegionLocalCompiledAction]
CompileTransitionOwner: TypeAlias = Callable[
    [
        RegionLocalCompiledAction,
        RegionLocalCompiledAction,
        RegionLocalAffineRow,
        ExactRow,
    ],
    RegionLocalCompiledTransition,
]


def _wire(value: Any) -> Any:
    if isinstance(value, Fraction):
        return str(value)
    if is_dataclass(value):
        return _wire(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _wire(packet) for key, packet in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(packet) for packet in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"unsupported exact proof value {type(value).__name__}")


def _digest(value: Any) -> str:
    packet = json.dumps(
        _wire(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(packet).hexdigest()


def _is_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _fraction(value: Any, *, owner: str) -> Fraction:
    try:
        return Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise RegionLocalCoverageProofRefusal(f"{owner} is not an exact rational") from error


def _row(
    offered: RegionLocalAffineRow,
    *,
    dimension: int,
    owner: str,
    allow_zero_normal: bool = False,
) -> RegionLocalAffineRow:
    try:
        normal = tuple(Fraction(value) for value in offered.normal)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise RegionLocalCoverageProofRefusal(f"{owner} has a non-rational normal") from error
    if len(normal) != dimension:
        raise RegionLocalCoverageProofRefusal(f"{owner} has the wrong dimension")
    if not allow_zero_normal and not any(normal):
        raise RegionLocalCoverageProofRefusal(f"{owner} has a zero normal")
    offset = _fraction(offered.offset, owner=f"{owner} offset")
    return RegionLocalAffineRow(normal=normal, offset=offset)


def _point(values: Sequence[Any], *, dimension: int, owner: str) -> ExactRow:
    try:
        point = tuple(Fraction(value) for value in values)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise RegionLocalCoverageProofRefusal(f"{owner} is not exact rational") from error
    if len(point) != dimension:
        raise RegionLocalCoverageProofRefusal(f"{owner} has the wrong dimension")
    return point


def _evaluate(row: RegionLocalAffineRow, point: ExactRow) -> Fraction:
    return sum(
        (value * coordinate for value, coordinate in zip(row.normal, point, strict=True)),
        Fraction(row.offset),
    )


def _negate(row: RegionLocalAffineRow) -> RegionLocalAffineRow:
    return RegionLocalAffineRow(
        normal=tuple(-Fraction(value) for value in row.normal),
        offset=-Fraction(row.offset),
    )


def _normalized_conditions(
    conditions: Sequence[RegionLocalActionCondition],
    *,
    dimension: int,
) -> tuple[RegionLocalActionCondition, ...]:
    result = []
    seen = set()
    for offered in conditions:
        if not offered.condition_id or offered.condition_id in seen:
            raise RegionLocalCoverageProofRefusal(
                "one compiled action condition has a missing or duplicate identifier"
            )
        seen.add(offered.condition_id)
        result.append(
            RegionLocalActionCondition(
                condition_id=offered.condition_id,
                row=_row(
                    offered.row,
                    dimension=dimension,
                    owner=f"compiled action condition {offered.condition_id}",
                    allow_zero_normal=True,
                ),
            )
        )
    return tuple(result)


def compiled_action_digest(
    *,
    owner_id: str,
    mechanical_state_digest: str,
    target_chain_digest: str,
    candidate_roster_digest: str,
    conditions: Sequence[RegionLocalActionCondition],
) -> str:
    """Canonical digest bound by every compiled-action adapter."""

    offered = tuple(conditions)
    if offered:
        dimension = len(offered[0].row.normal)
        normalized = _normalized_conditions(offered, dimension=dimension)
    else:
        normalized = ()
    return _digest(
        {
            "owner_id": owner_id,
            "mechanical_state_digest": mechanical_state_digest,
            "target_chain_digest": target_chain_digest,
            "candidate_roster_digest": candidate_roster_digest,
            "conditions": normalized,
        }
    )


def make_compiled_action(
    *,
    owner_id: str,
    mechanical_state_digest: str,
    target_chain_digest: str,
    candidate_roster_digest: str,
    conditions: Sequence[RegionLocalActionCondition],
) -> RegionLocalCompiledAction:
    """Construct a digest-bound owner snapshot for a validator adapter."""

    if not owner_id or not all(
        _is_digest(value)
        for value in (
            mechanical_state_digest,
            target_chain_digest,
            candidate_roster_digest,
        )
    ):
        raise RegionLocalCoverageProofRefusal("one compiled action identity is ill-typed")
    offered = tuple(conditions)
    if offered:
        normalized = _normalized_conditions(
            offered,
            dimension=len(offered[0].row.normal),
        )
    else:
        normalized = ()
    action_digest = compiled_action_digest(
        owner_id=owner_id,
        mechanical_state_digest=mechanical_state_digest,
        target_chain_digest=target_chain_digest,
        candidate_roster_digest=candidate_roster_digest,
        conditions=normalized,
    )
    return RegionLocalCompiledAction(
        owner_id=owner_id,
        mechanical_state_digest=mechanical_state_digest,
        target_chain_digest=target_chain_digest,
        candidate_roster_digest=candidate_roster_digest,
        conditions=normalized,
        action_digest=action_digest,
    )


def compiled_transition_digest(
    *,
    owner_id: str,
    support_dag_transition_digest: str,
    positive_action_digest: str,
    negative_action_digest: str,
    split_row_digest: str,
    face_seed_digest: str,
) -> str:
    """Canonical wrapper digest for one public SupportDAG transition."""

    return _digest(
        {
            "owner_id": owner_id,
            "support_dag_transition_digest": support_dag_transition_digest,
            "positive_action_digest": positive_action_digest,
            "negative_action_digest": negative_action_digest,
            "split_row_digest": split_row_digest,
            "face_seed_digest": face_seed_digest,
        }
    )


def make_compiled_transition(
    *,
    owner_id: str,
    support_dag_transition_digest: str,
    positive_action_digest: str,
    negative_action_digest: str,
    split_row: RegionLocalAffineRow,
    face_seed: ExactRow,
) -> RegionLocalCompiledTransition:
    if not owner_id or not all(
        _is_digest(value)
        for value in (
            support_dag_transition_digest,
            positive_action_digest,
            negative_action_digest,
        )
    ):
        raise RegionLocalCoverageProofRefusal("one compiled transition identity is ill-typed")
    dimension = len(split_row.normal)
    normalized_split = _row(
        split_row,
        dimension=dimension,
        owner="compiled transition split row",
    )
    normalized_face = _point(
        face_seed,
        dimension=dimension,
        owner="compiled transition face seed",
    )
    split_row_digest = _digest(normalized_split)
    face_seed_digest = _digest(normalized_face)
    transition_digest = compiled_transition_digest(
        owner_id=owner_id,
        support_dag_transition_digest=support_dag_transition_digest,
        positive_action_digest=positive_action_digest,
        negative_action_digest=negative_action_digest,
        split_row_digest=split_row_digest,
        face_seed_digest=face_seed_digest,
    )
    return RegionLocalCompiledTransition(
        owner_id=owner_id,
        support_dag_transition_digest=support_dag_transition_digest,
        positive_action_digest=positive_action_digest,
        negative_action_digest=negative_action_digest,
        split_row_digest=split_row_digest,
        face_seed_digest=face_seed_digest,
        transition_digest=transition_digest,
    )


def region_local_coverage_proof_schema() -> Mapping[str, Any]:
    """Machine-readable structural and algebraic acceptance contract."""

    return {
        "schema": "ATLAS-REGION-LOCAL-EXACT-COVERAGE-PROOF-v1",
        "halfspace_convention": "normal.x+offset>=0",
        "tree": {
            "root_rows": "declared exact region H-rows",
            "positive_child": "parent rows plus split_row",
            "negative_child": "parent rows plus negative split_row",
            "coverage_identity": "P=(P intersect split>=0) union (P intersect split<=0)",
        },
        "feasible_leaf": {
            "strict_seed": "every derived H-row evaluates >0",
            "action": "recompiled by complete public action owner",
            "implication": "condition=sum(lambda_i*H_i)+constant_slack",
            "multiplier_bar": "lambda_i>=0 and constant_slack>=0",
            "residual_bar": "normal residual=0 and offset residual=0",
        },
        "infeasible_leaf": {
            "certificate": "lambda_i>=0, sum(lambda_i*normal_i)=0, sum(lambda_i*offset_i)<0",
        },
        "internal_facet": {
            "roster": "all positive-feasible x negative-feasible descendant leaf pairs",
            "accepted_pair": "relative-interior face seed plus public SupportDAG transition digest",
            "excluded_pair": "exact Farkas contradiction on the combined derived rows",
        },
        "candidate_completeness": (
            "descends from the complete compiled action at every feasible leaf; "
            "no global target/wrong pair enumeration"
        ),
        "green_bar": "all nodes/facets certified and unresolved/frontier empty",
    }


def _normalize_action(
    offered: RegionLocalCompiledAction,
    *,
    dimension: int,
) -> RegionLocalCompiledAction:
    if not offered.owner_id or not all(
        _is_digest(value)
        for value in (
            offered.mechanical_state_digest,
            offered.target_chain_digest,
            offered.candidate_roster_digest,
            offered.action_digest,
        )
    ):
        raise RegionLocalCoverageProofRefusal("one compiled action identity is ill-typed")
    conditions = _normalized_conditions(offered.conditions, dimension=dimension)
    expected = compiled_action_digest(
        owner_id=offered.owner_id,
        mechanical_state_digest=offered.mechanical_state_digest,
        target_chain_digest=offered.target_chain_digest,
        candidate_roster_digest=offered.candidate_roster_digest,
        conditions=conditions,
    )
    if offered.action_digest != expected:
        raise RegionLocalCoverageProofRefusal("one compiled action digest is not canonical")
    return RegionLocalCompiledAction(
        owner_id=offered.owner_id,
        mechanical_state_digest=offered.mechanical_state_digest,
        target_chain_digest=offered.target_chain_digest,
        candidate_roster_digest=offered.candidate_roster_digest,
        conditions=conditions,
        action_digest=expected,
    )


def _implication_residual(
    certificate: RegionLocalImplicationCertificate,
    *,
    condition: RegionLocalActionCondition,
    rows: Sequence[RegionLocalAffineRow],
) -> Mapping[str, Any]:
    multipliers = tuple(
        _fraction(value, owner=f"condition {condition.condition_id} multiplier")
        for value in certificate.multipliers
    )
    if len(multipliers) != len(rows) or any(value < 0 for value in multipliers):
        raise RegionLocalCoverageProofRefusal(
            f"condition {condition.condition_id} has invalid implication multipliers"
        )
    slack = _fraction(
        certificate.constant_slack,
        owner=f"condition {condition.condition_id} constant slack",
    )
    if slack < 0:
        raise RegionLocalCoverageProofRefusal(
            f"condition {condition.condition_id} has negative constant slack"
        )
    normal_residual = tuple(
        Fraction(target)
        - sum(
            (
                multiplier * Fraction(row.normal[coordinate])
                for multiplier, row in zip(multipliers, rows, strict=True)
            ),
            Fraction(0),
        )
        for coordinate, target in enumerate(condition.row.normal)
    )
    offset_residual = (
        Fraction(condition.row.offset)
        - sum(
            (
                multiplier * Fraction(row.offset)
                for multiplier, row in zip(multipliers, rows, strict=True)
            ),
            Fraction(0),
        )
        - slack
    )
    if any(normal_residual) or offset_residual:
        raise RegionLocalCoverageProofRefusal(
            f"condition {condition.condition_id} implication residual is nonzero"
        )
    return {
        "condition_id": condition.condition_id,
        "multipliers": multipliers,
        "constant_slack": slack,
        "normal_residual": normal_residual,
        "offset_residual": offset_residual,
    }


def _contradiction_residual(
    certificate: RegionLocalFarkasContradiction,
    *,
    rows: Sequence[RegionLocalAffineRow],
    certificate_id: str,
) -> Mapping[str, Any]:
    multipliers = tuple(
        _fraction(value, owner=f"{certificate_id} multiplier")
        for value in certificate.multipliers
    )
    if len(multipliers) != len(rows) or any(value < 0 for value in multipliers):
        raise RegionLocalCoverageProofRefusal(f"{certificate_id} has invalid Farkas multipliers")
    dimension = len(rows[0].normal)
    normal_residual = tuple(
        sum(
            (
                multiplier * Fraction(row.normal[coordinate])
                for multiplier, row in zip(multipliers, rows, strict=True)
            ),
            Fraction(0),
        )
        for coordinate in range(dimension)
    )
    contradiction_constant = sum(
        (
            multiplier * Fraction(row.offset)
            for multiplier, row in zip(multipliers, rows, strict=True)
        ),
        Fraction(0),
    )
    if any(normal_residual) or contradiction_constant >= 0:
        raise RegionLocalCoverageProofRefusal(
            f"{certificate_id} is not an exact Farkas contradiction"
        )
    return {
        "certificate_id": certificate_id,
        "multipliers": multipliers,
        "normal_residual": normal_residual,
        "contradiction_constant": contradiction_constant,
    }


def _normalize_transition(
    offered: RegionLocalCompiledTransition,
    *,
    positive_action: RegionLocalCompiledAction,
    negative_action: RegionLocalCompiledAction,
    split_row: RegionLocalAffineRow,
    face_seed: ExactRow,
) -> RegionLocalCompiledTransition:
    if not offered.owner_id or not all(
        _is_digest(value)
        for value in (
            offered.support_dag_transition_digest,
            offered.positive_action_digest,
            offered.negative_action_digest,
            offered.split_row_digest,
            offered.face_seed_digest,
            offered.transition_digest,
        )
    ):
        raise RegionLocalCoverageProofRefusal("one compiled transition identity is ill-typed")
    expected_split = _digest(split_row)
    expected_face = _digest(face_seed)
    if (
        offered.positive_action_digest != positive_action.action_digest
        or offered.negative_action_digest != negative_action.action_digest
        or offered.split_row_digest != expected_split
        or offered.face_seed_digest != expected_face
    ):
        raise RegionLocalCoverageProofRefusal("one compiled transition lost its facet binding")
    expected = compiled_transition_digest(
        owner_id=offered.owner_id,
        support_dag_transition_digest=offered.support_dag_transition_digest,
        positive_action_digest=offered.positive_action_digest,
        negative_action_digest=offered.negative_action_digest,
        split_row_digest=offered.split_row_digest,
        face_seed_digest=offered.face_seed_digest,
    )
    if offered.transition_digest != expected:
        raise RegionLocalCoverageProofRefusal("one compiled transition digest is not canonical")
    return offered


def validate_region_local_coverage_proof(
    proof: RegionLocalCoverageProof,
    *,
    compile_action: CompileActionOwner,
    compile_transition: CompileTransitionOwner,
) -> RegionLocalCoverageValidation:
    """Validate one exact caller-supplied region coverage proof.

    The caller must pass the actual complete compiled-action and public
    SupportDAG-transition adapters for the object being certified.  The
    validator invokes them at proof seeds; leaf-authored condition lists or
    truth booleans are never accepted.
    """

    dimension = proof.region.dimension
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise RegionLocalCoverageProofRefusal("the root region dimension is invalid")
    root_rows = tuple(
        _row(row, dimension=dimension, owner=f"root H-row {index}")
        for index, row in enumerate(proof.region.h_rows)
    )
    if not root_rows:
        raise RegionLocalCoverageProofRefusal("the root region has no H-rows")
    if proof.unresolved_candidates or proof.frontier:
        raise RegionLocalCoverageProofRefusal(
            "a green coverage proof cannot carry unresolved candidates or frontier"
        )

    offered_nodes = tuple(proof.nodes)
    node_by_id: dict[str, RegionLocalCoverageNode] = {}
    for node in offered_nodes:
        if not isinstance(
            node,
            (RegionLocalSplitNode, RegionLocalFeasibleLeaf, RegionLocalInfeasibleLeaf),
        ):
            raise RegionLocalCoverageProofRefusal("one proof node has an unknown type")
        if not node.node_id or node.node_id in node_by_id:
            raise RegionLocalCoverageProofRefusal("one proof node has a missing or duplicate identifier")
        node_by_id[node.node_id] = node
    if proof.root_node_id not in node_by_id:
        raise RegionLocalCoverageProofRefusal("the proof root node is missing")

    parent_count = {node_id: 0 for node_id in node_by_id}
    for node in offered_nodes:
        if not isinstance(node, RegionLocalSplitNode):
            continue
        if (
            node.positive_child_id == node.negative_child_id
            or node.positive_child_id not in node_by_id
            or node.negative_child_id not in node_by_id
        ):
            raise RegionLocalCoverageProofRefusal("one split has invalid child identifiers")
        parent_count[node.positive_child_id] += 1
        parent_count[node.negative_child_id] += 1
    if parent_count[proof.root_node_id] != 0 or any(
        count != 1 for node_id, count in parent_count.items() if node_id != proof.root_node_id
    ):
        raise RegionLocalCoverageProofRefusal("the proof nodes do not form one rooted binary tree")

    rows_by_id: dict[str, tuple[RegionLocalAffineRow, ...]] = {}
    split_by_id: dict[str, RegionLocalAffineRow] = {}
    reachable: set[str] = set()

    def descend(node_id: str, rows: tuple[RegionLocalAffineRow, ...], stack: set[str]) -> None:
        if node_id in stack:
            raise RegionLocalCoverageProofRefusal("the proof tree contains a cycle")
        if node_id in reachable:
            raise RegionLocalCoverageProofRefusal("one proof node is reached twice")
        reachable.add(node_id)
        rows_by_id[node_id] = rows
        node = node_by_id[node_id]
        if isinstance(node, RegionLocalSplitNode):
            split = _row(
                node.split_row,
                dimension=dimension,
                owner=f"split row {node.node_id}",
            )
            split_by_id[node.node_id] = split
            descend(node.positive_child_id, rows + (split,), stack | {node_id})
            descend(node.negative_child_id, rows + (_negate(split),), stack | {node_id})

    descend(proof.root_node_id, root_rows, set())
    if reachable != set(node_by_id):
        raise RegionLocalCoverageProofRefusal("the proof contains unreachable nodes")

    implication_residuals = []
    contradiction_residuals = []
    actions: dict[str, RegionLocalCompiledAction] = {}
    feasible_ids = []
    infeasible_ids = []
    for node_id in sorted(node_by_id):
        node = node_by_id[node_id]
        rows = rows_by_id[node_id]
        if isinstance(node, RegionLocalFeasibleLeaf):
            seed = _point(node.strict_seed, dimension=dimension, owner=f"leaf {node_id} seed")
            if any(_evaluate(row, seed) <= 0 for row in rows):
                raise RegionLocalCoverageProofRefusal(
                    f"leaf {node_id} seed is not strict in every derived H-row"
                )
            action = _normalize_action(compile_action(seed), dimension=dimension)
            if node.compiled_action_digest != action.action_digest:
                raise RegionLocalCoverageProofRefusal(
                    f"leaf {node_id} does not bind the recompiled action"
                )
            implications = tuple(node.implications)
            by_condition = {}
            for certificate in implications:
                if (
                    not certificate.condition_id
                    or certificate.condition_id in by_condition
                ):
                    raise RegionLocalCoverageProofRefusal(
                        f"leaf {node_id} has a duplicate implication certificate"
                    )
                by_condition[certificate.condition_id] = certificate
            condition_ids = {condition.condition_id for condition in action.conditions}
            if set(by_condition) != condition_ids:
                raise RegionLocalCoverageProofRefusal(
                    f"leaf {node_id} does not imply the complete compiled condition roster"
                )
            for condition in action.conditions:
                residual = _implication_residual(
                    by_condition[condition.condition_id],
                    condition=condition,
                    rows=rows,
                )
                implication_residuals.append({"leaf_id": node_id, **residual})
            actions[node_id] = action
            feasible_ids.append(node_id)
        elif isinstance(node, RegionLocalInfeasibleLeaf):
            residual = _contradiction_residual(
                node.contradiction,
                rows=rows,
                certificate_id=f"leaf:{node_id}",
            )
            contradiction_residuals.append(residual)
            infeasible_ids.append(node_id)
    if not feasible_ids:
        raise RegionLocalCoverageProofRefusal("the covered region has no feasible leaf")
    action_owner_ids = {action.owner_id for action in actions.values()}
    if len(action_owner_ids) != 1:
        raise RegionLocalCoverageProofRefusal(
            "one coverage proof mixed complete compiled-action owners"
        )
    action_owner_id = next(iter(action_owner_ids))

    descendant_feasible: dict[str, tuple[str, ...]] = {}

    def feasible_descendants(node_id: str) -> tuple[str, ...]:
        if node_id in descendant_feasible:
            return descendant_feasible[node_id]
        node = node_by_id[node_id]
        if isinstance(node, RegionLocalFeasibleLeaf):
            result = (node_id,)
        elif isinstance(node, RegionLocalInfeasibleLeaf):
            result = ()
        else:
            result = (
                feasible_descendants(node.positive_child_id)
                + feasible_descendants(node.negative_child_id)
            )
        descendant_feasible[node_id] = result
        return result

    expected_facets = set()
    for node in offered_nodes:
        if not isinstance(node, RegionLocalSplitNode):
            continue
        positive = feasible_descendants(node.positive_child_id)
        negative = feasible_descendants(node.negative_child_id)
        expected_facets.update(
            (node.node_id, positive_leaf, negative_leaf)
            for positive_leaf in positive
            for negative_leaf in negative
        )

    facet_by_key: dict[tuple[str, str, str], RegionLocalFacetCertificate] = {}
    for certificate in proof.facet_certificates:
        if not isinstance(
            certificate,
            (RegionLocalPairedTransitionFacet, RegionLocalInfeasibleFacet),
        ):
            raise RegionLocalCoverageProofRefusal("one internal facet has an unknown certificate type")
        key = (
            certificate.split_node_id,
            certificate.positive_leaf_id,
            certificate.negative_leaf_id,
        )
        if key in facet_by_key:
            raise RegionLocalCoverageProofRefusal("one internal facet is certified twice")
        facet_by_key[key] = certificate
    if set(facet_by_key) != expected_facets:
        raise RegionLocalCoverageProofRefusal(
            "the internal feasible-leaf facet-pair roster is not exact"
        )

    compiled_transitions = []
    transition_owner_ids = set()
    paired_transition_facets = 0
    infeasible_facets = 0
    for key in sorted(expected_facets):
        split_id, positive_id, negative_id = key
        split = split_by_id[split_id]
        positive_rows = rows_by_id[positive_id]
        negative_rows = rows_by_id[negative_id]
        combined_rows = positive_rows + negative_rows
        certificate = facet_by_key[key]
        if isinstance(certificate, RegionLocalInfeasibleFacet):
            residual = _contradiction_residual(
                certificate.contradiction,
                rows=combined_rows,
                certificate_id=f"facet:{split_id}:{positive_id}:{negative_id}",
            )
            contradiction_residuals.append(residual)
            infeasible_facets += 1
            continue
        face_seed = _point(
            certificate.face_seed,
            dimension=dimension,
            owner=f"facet {split_id}/{positive_id}/{negative_id} seed",
        )
        if _evaluate(split, face_seed) != 0:
            raise RegionLocalCoverageProofRefusal("one transition seed is not on its split face")
        for row in combined_rows:
            value = _evaluate(row, face_seed)
            if value < 0:
                raise RegionLocalCoverageProofRefusal("one transition seed leaves its derived facet cell")
            if row != split and row != _negate(split) and value <= 0:
                raise RegionLocalCoverageProofRefusal(
                    "one transition seed is not relative-interior away from its split row"
                )
        offered_transition = compile_transition(
            actions[positive_id],
            actions[negative_id],
            split,
            face_seed,
        )
        transition = _normalize_transition(
            offered_transition,
            positive_action=actions[positive_id],
            negative_action=actions[negative_id],
            split_row=split,
            face_seed=face_seed,
        )
        if certificate.compiled_transition_digest != transition.transition_digest:
            raise RegionLocalCoverageProofRefusal(
                "one facet does not bind the recompiled SupportDAG transition"
            )
        compiled_transitions.append(transition.transition_digest)
        transition_owner_ids.add(transition.owner_id)
        paired_transition_facets += 1
    if len(transition_owner_ids) > 1:
        raise RegionLocalCoverageProofRefusal(
            "one coverage proof mixed SupportDAG transition owners"
        )
    transition_owner_id = (
        next(iter(transition_owner_ids)) if transition_owner_ids else None
    )

    schema_digest = _digest(region_local_coverage_proof_schema())
    normalized_region = RegionLocalCoverageRegion(dimension=dimension, h_rows=root_rows)
    region_digest = _digest(normalized_region)
    normalized_nodes = []
    for node_id in sorted(node_by_id):
        node = node_by_id[node_id]
        if isinstance(node, RegionLocalSplitNode):
            normalized_nodes.append(
                {
                    "kind": "SPLIT",
                    "node_id": node_id,
                    "split_row": split_by_id[node_id],
                    "positive_child_id": node.positive_child_id,
                    "negative_child_id": node.negative_child_id,
                }
            )
        elif isinstance(node, RegionLocalFeasibleLeaf):
            normalized_nodes.append(
                {
                    "kind": "FEASIBLE",
                    "node_id": node_id,
                    "strict_seed": _point(
                        node.strict_seed,
                        dimension=dimension,
                        owner=f"leaf {node_id} digest seed",
                    ),
                    "compiled_action_digest": actions[node_id].action_digest,
                    "implication_residual_digest": _digest(
                        tuple(
                            row
                            for row in implication_residuals
                            if row["leaf_id"] == node_id
                        )
                    ),
                }
            )
        else:
            normalized_nodes.append(
                {
                    "kind": "INFEASIBLE",
                    "node_id": node_id,
                    "contradiction_residual_digest": _digest(
                        next(
                            row
                            for row in contradiction_residuals
                            if row["certificate_id"] == f"leaf:{node_id}"
                        )
                    ),
                }
            )
    normalized_facets = []
    for key in sorted(expected_facets):
        split_id, positive_id, negative_id = key
        certificate = facet_by_key[key]
        if isinstance(certificate, RegionLocalPairedTransitionFacet):
            normalized_facets.append(
                {
                    "kind": "PAIRED_SUPPORT_DAG_TRANSITION",
                    "split_node_id": split_id,
                    "positive_leaf_id": positive_id,
                    "negative_leaf_id": negative_id,
                    "face_seed": _point(
                        certificate.face_seed,
                        dimension=dimension,
                        owner=f"facet {split_id}/{positive_id}/{negative_id} digest seed",
                    ),
                    "compiled_transition_digest": certificate.compiled_transition_digest,
                }
            )
        else:
            certificate_id = f"facet:{split_id}:{positive_id}:{negative_id}"
            normalized_facets.append(
                {
                    "kind": "INFEASIBLE_FACET_PAIR",
                    "split_node_id": split_id,
                    "positive_leaf_id": positive_id,
                    "negative_leaf_id": negative_id,
                    "contradiction_residual_digest": _digest(
                        next(
                            row
                            for row in contradiction_residuals
                            if row["certificate_id"] == certificate_id
                        )
                    ),
                }
            )
    proof_state = {
        "region": normalized_region,
        "root_node_id": proof.root_node_id,
        "nodes": tuple(normalized_nodes),
        "facet_certificates": tuple(normalized_facets),
        "compiled_action_digests": tuple(
            actions[node_id].action_digest for node_id in sorted(actions)
        ),
        "compiled_action_owner_id": action_owner_id,
        "compiled_candidate_roster_digests": tuple(
            actions[node_id].candidate_roster_digest for node_id in sorted(actions)
        ),
        "compiled_transition_owner_id": transition_owner_id,
        "compiled_transition_digests": tuple(sorted(compiled_transitions)),
        "implication_residuals": tuple(implication_residuals),
        "contradiction_residuals": tuple(contradiction_residuals),
    }
    return RegionLocalCoverageValidation(
        status="GREEN_EXACT_REGION_LOCAL_COVERAGE_PROOF_VALID",
        proof_schema_digest=schema_digest,
        region_digest=region_digest,
        proof_digest=_digest(proof_state),
        split_nodes=sum(isinstance(node, RegionLocalSplitNode) for node in offered_nodes),
        feasible_leaves=len(feasible_ids),
        infeasible_leaves=len(infeasible_ids),
        implication_certificates=len(implication_residuals),
        farkas_contradictions=len(contradiction_residuals),
        paired_transition_facets=paired_transition_facets,
        infeasible_facets=infeasible_facets,
        compiled_action_owner_id=action_owner_id,
        compiled_transition_owner_id=transition_owner_id,
        compiled_action_digests=tuple(
            actions[node_id].action_digest for node_id in sorted(actions)
        ),
        compiled_candidate_roster_digests=tuple(
            actions[node_id].candidate_roster_digest for node_id in sorted(actions)
        ),
        compiled_transition_digests=tuple(sorted(compiled_transitions)),
        implication_residuals=tuple(implication_residuals),
        contradiction_residuals=tuple(contradiction_residuals),
        maximum_residual_numerator=0,
    )


__all__ = [
    "RegionLocalActionCondition",
    "RegionLocalAffineRow",
    "RegionLocalCompiledAction",
    "RegionLocalCompiledTransition",
    "RegionLocalCoverageProof",
    "RegionLocalCoverageProofRefusal",
    "RegionLocalCoverageRegion",
    "RegionLocalCoverageValidation",
    "RegionLocalFarkasContradiction",
    "RegionLocalFeasibleLeaf",
    "RegionLocalInfeasibleFacet",
    "RegionLocalInfeasibleLeaf",
    "RegionLocalImplicationCertificate",
    "RegionLocalPairedTransitionFacet",
    "RegionLocalSplitNode",
    "compiled_action_digest",
    "compiled_transition_digest",
    "make_compiled_action",
    "make_compiled_transition",
    "region_local_coverage_proof_schema",
    "validate_region_local_coverage_proof",
]
