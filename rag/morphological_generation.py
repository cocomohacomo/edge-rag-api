"""Experimental semantic-atom-driven Japanese answer realization.

This prototype intentionally does not call an LLM or a morphological analyzer.
It composes only evidence-verified attribute/value atoms with deterministic
Japanese sentence templates. It is an evaluation seam, not a production path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SemanticAtom:
    attribute: str
    value: str
    evidence_id: str
    quote: str
    source: str = ""
    status: str = "supported"


@dataclass(frozen=True)
class RealizedAtom:
    attribute: str
    value: str
    evidence_id: str
    sentence: str


def bind_atoms(attributes: Iterable[dict]) -> list[SemanticAtom]:
    """Convert ledger entries to atoms, retaining only validated exact bindings."""
    atoms: list[SemanticAtom] = []
    for item in attributes:
        if item.get("status") != "supported":
            continue
        name = str(item.get("attribute", "")).strip()
        values = item.get("values", [])
        bindings = item.get("bindings", [])
        if not name or len(values) != 1:
            continue
        value = str(values[0]).strip()
        if not value:
            continue
        valid = []
        for binding in bindings:
            if (binding.get("value") == value and binding.get("quote") == value
                    and binding.get("evidence_id") and binding.get("source")):
                valid.append(binding)
        # No valid evidence binding means the atom cannot be admitted.
        if not valid:
            continue
        # Deterministic binding choice; the ledger's validated order is preserved.
        binding = valid[0]
        atoms.append(SemanticAtom(
            attribute=name, value=value,
            evidence_id=str(binding["evidence_id"]),
            quote=str(binding["quote"]), source=str(binding["source"]),
        ))
    return atoms


def lexicalize(atom: SemanticAtom) -> str:
    """Lexical realization of a verified attribute/value pair."""
    return f"{atom.attribute}は{atom.value}です。"


def realize_atoms(atoms: Iterable[SemanticAtom]) -> list[RealizedAtom]:
    """Realize one sentence per atom without inventing connective semantics."""
    result = []
    seen = set()
    for atom in atoms:
        key = (atom.attribute, atom.value, atom.evidence_id)
        if key in seen:
            continue
        if not atom.attribute.strip() or not atom.value.strip() or not atom.evidence_id:
            continue
        seen.add(key)
        result.append(RealizedAtom(
            attribute=atom.attribute, value=atom.value,
            evidence_id=atom.evidence_id, sentence=lexicalize(atom),
        ))
    return result


def compose_answer(atoms: Iterable[SemanticAtom]) -> str:
    """Compose a stable answer from realized, evidence-bound atoms."""
    realized = realize_atoms(atoms)
    return "".join(item.sentence for item in realized)
