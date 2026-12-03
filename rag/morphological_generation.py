"""Semantic-atom graph and deterministic Japanese morphological realization.

This experimental path deliberately separates factual admission from surface
realization. It does not infer relations absent from the validated attribute
ledger and does not claim to be a full Japanese morphological analyzer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence
import re


@dataclass(frozen=True)
class SemanticAtom:
    atom_id: str
    attribute: str
    value: str
    evidence_id: str
    quote: str
    source: str = ""
    status: str = "supported"


@dataclass(frozen=True)
class SemanticGraphNode:
    node_id: str
    kind: str
    text: str
    atom_id: str
    evidence_id: str


@dataclass(frozen=True)
class SemanticEdge:
    source_atom_id: str
    relation: str
    target_atom_id: str
    evidence_id: str


@dataclass(frozen=True)
class Bunsetsu:
    text: str
    role: str
    atom_id: str


@dataclass(frozen=True)
class CaseSlot:
    """A typed slot in a minimal Japanese assertion frame."""
    role: str
    surface: str
    atom_id: str
    evidence_id: str


@dataclass(frozen=True)
class PredicateFrame:
    """Explicit copular assertion; no causal, conditional, or temporal inference."""
    predicate: str
    polarity: str
    case_slots: tuple[CaseSlot, ...]
    evidence_id: str


@dataclass(frozen=True)
class Clause:
    attribute: str
    value: str
    evidence_id: str
    bunsetsu: tuple[Bunsetsu, ...]
    morphemes: tuple[str, ...]


@dataclass(frozen=True)
class RealizedAtom:
    attribute: str
    value: str
    evidence_id: str
    sentence: str
    morphemes: tuple[str, ...] = ()


def _valid_binding(binding: Mapping, value: str, evidence_by_id: Mapping[str, Mapping]) -> bool:
    evidence_id = str(binding.get("evidence_id", ""))
    evidence = evidence_by_id.get(evidence_id)
    if not evidence or evidence.get("source") != binding.get("source"):
        return False
    try:
        start, end = int(binding.get("start", -1)), int(binding.get("end", -1))
    except (TypeError, ValueError):
        return False
    text = str(evidence.get("text", ""))
    quote = str(binding.get("quote", ""))
    return bool(
        value and 0 <= start < end <= len(text)
        and text[start:end] == quote == value
    )


def bind_atoms(attributes: Iterable[dict], evidence: Iterable[dict] = ()) -> list[SemanticAtom]:
    """Admit only unique, supported values with verifiable source offsets."""
    evidence_by_id = {
        str(item.get("evidence_id")): item for item in evidence
        if item.get("evidence_id")
    }
    atoms: list[SemanticAtom] = []
    for item in attributes:
        if item.get("status") != "supported":
            continue
        name = str(item.get("attribute", "")).strip()
        values = list(dict.fromkeys(str(v).strip() for v in item.get("values", []) if str(v).strip()))
        if not name or len(values) != 1:
            continue
        value = values[0]
        valid = []
        for binding in item.get("bindings", []):
            # Ledger must supply offsets and evidence text. No fallback to
            # string-only matching is allowed at this admission boundary.
            if _valid_binding(binding, value, evidence_by_id):
                valid.append(binding)
        if not valid:
            continue
        binding = valid[0]
        atoms.append(SemanticAtom(
            atom_id=f"A{len(atoms) + 1}", attribute=name, value=value,
            evidence_id=str(binding["evidence_id"]), quote=str(binding["quote"]),
            source=str(binding["source"]),
        ))
    return atoms


def build_semantic_graph(
    atoms: Sequence[SemanticAtom],
) -> tuple[list[SemanticGraphNode], list[SemanticEdge]]:
    """Build explicit attribute/value nodes; never infer cross-atom relations."""
    nodes: list[SemanticGraphNode] = []
    edges: list[SemanticEdge] = []
    for atom in atoms:
        attribute_id = f"{atom.atom_id}:attribute"
        value_id = f"{atom.atom_id}:value"
        nodes.extend((
            SemanticGraphNode(attribute_id, "attribute", atom.attribute, atom.atom_id, atom.evidence_id),
            SemanticGraphNode(value_id, "value", atom.value, atom.atom_id, atom.evidence_id),
        ))
        edges.append(SemanticEdge(
            source_atom_id=attribute_id,
            relation="has_value",
            target_atom_id=value_id,
            evidence_id=atom.evidence_id,
        ))
    return nodes, edges


_ATTRIBUTE_LABELS = {
    "owner": "担当者",
    "deadline": "提出期限",
    "method": "方式",
    "device": "端末",
    "memory": "メモリ",
    "target": "対象",
    "period": "期間",
    "cost": "費用",
    "location": "場所",
    "date": "日付",
}


def _display_attribute(attribute: str) -> str:
    # User-facing labels must be Japanese or explicitly localized. An unknown
    # internal key is not safe to expose as a natural-language noun.
    if attribute in _ATTRIBUTE_LABELS:
        return _ATTRIBUTE_LABELS[attribute]
    if re.search(r"[ぁ-んァ-ヶ一-龯]", attribute):
        return attribute
    return ""


def _attribute_particle(attribute: str) -> str:
    """Conservative topic marking; avoid pretending to solve arbitrary case frames."""
    if attribute.endswith(("を", "に", "へ", "で", "から", "まで")):
        return ""
    return "は"


def build_predicate_frame(atom: SemanticAtom) -> PredicateFrame:
    """Build an explicit attribute=value frame with evidence on every slot."""
    label = _display_attribute(atom.attribute)
    if not label:
        raise ValueError("attribute requires a Japanese display label: " + atom.attribute)
    return PredicateFrame(
        predicate="copular_assertion",
        polarity="positive",
        case_slots=(
            CaseSlot("topic", label, atom.atom_id, atom.evidence_id),
            CaseSlot("value", atom.value, atom.atom_id, atom.evidence_id),
        ),
        evidence_id=atom.evidence_id,
    )


def build_clause(atom: SemanticAtom) -> Clause:
    """Realize only a validated, positive attribute-value assertion."""
    frame = build_predicate_frame(atom)
    topic, value = frame.case_slots
    particle = _attribute_particle(topic.surface)
    subject = Bunsetsu(topic.surface + particle, "topic", atom.atom_id)
    predicate = Bunsetsu(value.surface + "です", "predicate", atom.atom_id)
    morphemes = (topic.surface, particle, value.surface, "です", "。")
    return Clause(
        attribute=atom.attribute, value=atom.value, evidence_id=atom.evidence_id,
        bunsetsu=(subject, predicate), morphemes=morphemes,
    )


def realize_clause(clause: Clause) -> RealizedAtom:
    sentence = "".join(clause.morphemes)
    return RealizedAtom(
        attribute=clause.attribute, value=clause.value,
        evidence_id=clause.evidence_id, sentence=sentence,
        morphemes=clause.morphemes,
    )


def lexicalize(atom: SemanticAtom) -> str:
    """Backward-compatible single-atom realization."""
    return realize_clause(build_clause(atom)).sentence


def realize_atoms(atoms: Iterable[SemanticAtom]) -> list[RealizedAtom]:
    result: list[RealizedAtom] = []
    seen = set()
    for atom in atoms:
        key = (atom.attribute, atom.value, atom.evidence_id)
        if key in seen:
            continue
        if not atom.attribute.strip() or not atom.value.strip() or not atom.evidence_id:
            continue
        if not _display_attribute(atom.attribute):
            continue
        seen.add(key)
        result.append(realize_clause(build_clause(atom)))
    return result


def compose_answer(atoms: Iterable[SemanticAtom]) -> str:
    """Compose independent verified clauses; do not invent causal/connective wording."""
    return "".join(item.sentence for item in realize_atoms(atoms))
