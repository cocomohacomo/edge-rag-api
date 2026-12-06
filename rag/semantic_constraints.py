"""Evidence-grounded preservation checks for polarity, conditions, quantities and deadlines.

This checker is deliberately conservative: it verifies explicit semantic markers and
exact literals against the best-matching evidence sentence. It is not an NLI model.
"""
from __future__ import annotations

import re
from typing import Iterable


_NEGATION_GROUPS = (
    ("ない", "なく", "ません", "ず", "ぬ", "不要", "不可", "禁止", "できない", "しない"),
    ("除く", "除外", "除き", "除外する"),
)
_NEGATION_RE = re.compile(
    r"できません|できない|必要としない|必要ない|不要|不可|禁止|除外|除く|除き|"
    r"ありません|ありませんでした|ません|ない|なく|ず(?=、|。|\s|$)|ぬ(?=、|。|\s|$)|しない"
)
_CONDITION_RE = re.compile(
    r"場合|とき|際|ならば|なら|れば|たら|限り|ただし|但し|条件として|条件で|"
    r"に応じて|に基づき|を前提に"
)
_QUANTITY_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)?\s*(?:億円|万円|千円|円|％|%|GB|MB|GiB|MiB|"
    r"TB|KB|日間|週間|か月|ヶ月|月|年|時間|時|分|秒|件|人|個|回|台|倍|本|枚|"
    r"km|m|cm|kg|g|\u00b0C)?|\d+\s*/\s*\d+",
    re.I,
)
_DEADLINE_RE = re.compile(
    r"\d{1,4}年\s*\d{1,2}月\s*\d{1,2}日|\d{1,2}月\s*\d{1,2}日|"
    r"\d{1,2}月末|\d{1,2}日|年度末|月末|年末|翌月末|当日|翌日|"
    r"期限|締切|期日|までに|まで"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|\n+")


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text or "") if part.strip()]


def _tokens(text: str) -> set[str]:
    result: set[str] = set()
    for item in re.findall(r"[ぁ-んァ-ヶ一-龠ー]+|[a-z0-9_]+", (text or "").casefold()):
        if len(item) == 1:
            result.add(item)
        else:
            result.update(item[index:index + 2] for index in range(len(item) - 1))
    return result


def _negation_signature(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_NEGATION_RE.findall(text or "")))


def _condition_signature(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_CONDITION_RE.findall(text or "")))


def _quantity_signature(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        re.sub(r"\s+", "", value).replace("％", "%")
        for value in _QUANTITY_RE.findall(text or "")
    ))


def _deadline_signature(text: str) -> tuple[str, ...]:
    values = []
    for value in _DEADLINE_RE.findall(text or ""):
        normalized = re.sub(r"\s+", "", value)
        if re.search(r"\d|年度末|月末|年末|翌月末|当日|翌日", normalized):
            values.append(normalized)
    return tuple(dict.fromkeys(values))


def _best_evidence(answer_sentence: str, evidence_sentences: list[str]) -> tuple[str | None, float]:
    answer_tokens = _tokens(answer_sentence)
    if not answer_tokens:
        return None, 0.0
    best, score = None, 0.0
    for sentence in evidence_sentences:
        evidence_tokens = _tokens(sentence)
        overlap = len(answer_tokens & evidence_tokens) / max(1, len(answer_tokens))
        if overlap > score:
            best, score = sentence, overlap
    return best, score


def validate_semantic_constraints(answer: str, evidence: Iterable[dict],
                                  *, min_alignment: float = 0.30) -> dict:
    """Check that aligned claims preserve evidence polarity, conditions, literals and dates."""
    evidence_sentences = [
        sentence
        for item in evidence
        for sentence in _sentences(str(item.get("text", "")))
    ]
    claim_results = []
    failures = []
    for claim in _sentences(answer):
        source, alignment = _best_evidence(claim, evidence_sentences)
        if source is None or alignment < min_alignment:
            claim_results.append({
                "claim": claim, "evidence_alignment": round(alignment, 4),
                "supported": False, "reason": "no_aligned_evidence",
            })
            failures.append("claim_without_aligned_evidence")
            continue

        source_negation = _negation_signature(source)
        claim_negation = _negation_signature(claim)
        source_conditions = _condition_signature(source)
        claim_conditions = _condition_signature(claim)
        source_quantities = _quantity_signature(source)
        claim_quantities = _quantity_signature(claim)
        source_deadlines = _deadline_signature(source)
        claim_deadlines = _deadline_signature(claim)

        missing = []
        extra = []
        # Negation is a semantic switch. A positive/negative mismatch is never
        # repaired by lexical overlap alone.
        if bool(source_negation) != bool(claim_negation):
            (missing if source_negation else extra).append("negation")
        elif source_negation and not any(token in claim for token in source_negation):
            missing.append("negation_marker")
        # Conditions must remain explicit; a statement valid only under a
        # condition must not become unconditional.
        if bool(source_conditions) != bool(claim_conditions):
            (missing if source_conditions else extra).append("condition")
        elif source_conditions and not any(token in claim for token in source_conditions):
            missing.append("condition_marker")
        for value in source_quantities:
            if value not in claim_quantities:
                missing.append("quantity:" + value)
        for value in claim_quantities:
            if value not in source_quantities:
                extra.append("quantity:" + value)
        for value in source_deadlines:
            if value not in claim_deadlines:
                missing.append("deadline:" + value)
        for value in claim_deadlines:
            if value not in source_deadlines:
                extra.append("deadline:" + value)

        supported = not missing and not extra
        claim_results.append({
            "claim": claim, "evidence": source,
            "evidence_alignment": round(alignment, 4),
            "source_semantics": {
                "negation": list(source_negation),
                "conditions": list(source_conditions),
                "quantities": list(source_quantities),
                "deadlines": list(source_deadlines),
            },
            "claim_semantics": {
                "negation": list(claim_negation),
                "conditions": list(claim_conditions),
                "quantities": list(claim_quantities),
                "deadlines": list(claim_deadlines),
            },
            "missing": missing, "extra": extra, "supported": supported,
        })
        failures.extend("missing_" + item for item in missing)
        failures.extend("unsupported_" + item for item in extra)

    return {
        "valid": bool(claim_results) and not failures,
        "claim_count": len(claim_results),
        "checked_claim_count": sum(bool(item.get("evidence")) for item in claim_results),
        "failures": list(dict.fromkeys(failures)),
        "claims": claim_results,
        "limitation": (
            "Deterministic marker and exact-literal preservation check; synonym-level "
            "paraphrase and full semantic entailment require a separately evaluated checker."
        ),
    }
