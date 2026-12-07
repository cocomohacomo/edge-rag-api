"""Evidence-grounded semantic constraint validation.

This is a deterministic guard, not a natural-language inference model. It extracts
predicate polarity, typed condition clauses, exact quantities/units and deadlines.
Ambiguous or unmatched claims fail closed.
"""
from __future__ import annotations

import re
from typing import Iterable


_SENTENCE_RE = re.compile(r"(?<=[。！？!?])\s*|\n+")
_DATE_RE = re.compile(
    r"\d{4}年\s*\d{1,2}月\s*\d{1,2}日|"
    r"\d{1,2}月\s*\d{1,2}日|\d{1,2}月末|年度末|翌月末|月末|年末|当日|翌日"
)
_NUMBER_RE = re.compile(
    r"\d+\s*/\s*\d+|"
    r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)?\s*"
    r"(?:億円|万円|千円|円|％|%|GiB|MiB|GB|MB|TB|KB|日間|週間|か月|ヶ月|月|年|"
    r"時間|時|分|秒|件|人|個|回|台|倍|本|枚|km|cm|mm|m|kg|g|°C)?",
    re.I,
)
_CONDITION_MARKERS = (
    ("only_if", re.compile(r"場合に限り|ときに限り|場合にのみ|ときにのみ")),
    ("exception", re.compile(r"ただし|但し|例外として")),
    ("prerequisite", re.compile(r"を前提に|を前提として|を条件に|を条件として")),
    ("based_on", re.compile(r"に応じて|に基づき|に従い")),
    ("if", re.compile(r"場合|とき|際|ならば|なら|れば|たら")),
)
_NEGATIVE_SUFFIXES = (
    ("necessity", re.compile(r"必要としません|必要としない|必要ありません|必要ない|不要")),
    ("ability", re.compile(r"できません|できない|不可能")),
    ("prohibition_negated", re.compile(r"禁止されていない|禁止しない|禁止しません")),
    ("negative", re.compile(r"ではありません|ではない|でありません|でない|ありません|ありませんでした|しませんでした|しません|しない|なかった|ない|なく|ず|ぬ")),
)
_PROHIBITION_RE = re.compile(r"禁止(?:する|します|される|されています|とする|とします)?")
_POSITIVE_CONTRAST = re.compile(r"必要とする|必要です|必要である|可能です|可能である")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text or "") if s.strip()]


def _bigrams(text: str) -> set[str]:
    out = set()
    for token in re.findall(r"[ぁ-んァ-ヶ一-龠ー]+|[a-z0-9_]+", (text or "").casefold()):
        out.update({token} if len(token) == 1 else
                   {token[i:i + 2] for i in range(len(token) - 1)})
    return out


def _normalize_clause(text: str) -> str:
    value = re.sub(r"[、,，\s]+", "", text)
    value = re.sub(r"(?:は|が|を|に|の|と|も|について|において)+$", "", value)
    return value


def _polarity_signature(text: str) -> tuple[dict, ...]:
    """Return predicate-scoped polarity, not merely a list of negation words."""
    signatures = []
    occupied = []
    for category, pattern in _NEGATIVE_SUFFIXES:
        for match in pattern.finditer(text or ""):
            if any(match.start() < end and match.end() > start for start, end in occupied):
                continue
            occupied.append(match.span())
            prefix = (text or "")[:match.start()]
            # Keep the predicate anchor and its object; discard only sentence lead-in.
            anchor = re.sub(r"^.*?(?:は|について|に関して)", "", prefix)
            anchor = _normalize_clause(anchor[-36:])
            if category == "prohibition_negated":
                polarity = "not_prohibited"
                anchor = re.sub(r"禁止$", "", anchor)
            else:
                polarity = "negative"
                if category == "necessity":
                    anchor = re.sub(r"(?:必要と|必要)$", "", anchor)
            signatures.append({"category": category, "polarity": polarity, "predicate": anchor})
    for match in _PROHIBITION_RE.finditer(text or ""):
        tail = (text or "")[match.end():]
        if re.match(r"(?:しない|しません|されていない)", tail):
            continue
        prefix = (text or "")[:match.start()]
        anchor = _normalize_clause(prefix[-36:])
        signatures.append({"category": "prohibition", "polarity": "prohibited",
                           "predicate": anchor})
    # "必要とする" is a positive assertion and must not be confused with
    # the absence of a negative marker.
    if _POSITIVE_CONTRAST.search(text or "") and not signatures:
        prefix = re.split(r"必要とする|必要です|必要である|可能です|可能である", text)[0]
        signatures.append({"category": "positive_requirement", "polarity": "positive",
                           "predicate": _normalize_clause(prefix[-36:])})
    unique = []
    for item in signatures:
        if item not in unique:
            unique.append(item)
    return tuple(unique)


def _condition_signature(text: str) -> tuple[dict, ...]:
    values = []
    occupied = []
    for kind, pattern in _CONDITION_MARKERS:
        for match in pattern.finditer(text or ""):
            if any(match.start() < end and match.end() > start for start, end in occupied):
                continue
            occupied.append(match.span())
            prefix = (text or "")[:match.start()]
            suffix = (text or "")[match.end():]
            left = re.split(r"[。！？!?;；]", prefix)[-1][-32:]
            right = re.split(r"[。！？!?;；]", suffix)[0][:24]
            values.append({
                "kind": kind,
                "target": _normalize_clause(left),
                "effect": _normalize_clause(right),
            })
    unique = []
    for item in values:
        if item not in unique:
            unique.append(item)
    return tuple(unique)


def _quantity_signature(text: str) -> tuple[dict, ...]:
    values = []
    date_spans = [m.span() for m in _DATE_RE.finditer(text or "")]
    labels = ("補助率", "割合", "率", "上限額", "金額", "予算", "費用", "数量",
              "件数", "人数", "容量", "メモリ", "RAM", "期間", "距離", "重量")
    for match in _NUMBER_RE.finditer(text or ""):
        if any(match.start() < end and match.end() > start for start, end in date_spans):
            continue
        raw = re.sub(r"\s+", "", match.group(0)).replace("％", "%")
        if not raw or not re.search(r"\d", raw):
            continue
        prefix = (text or "")[max(0, match.start() - 18):match.start()]
        label = next((name for name in labels if name in prefix), "")
        values.append({"value": raw, "label": label})
    unique = []
    for item in values:
        if item not in unique:
            unique.append(item)
    return tuple(unique)


def _deadline_signature(text: str) -> tuple[dict, ...]:
    values = []
    for match in _DATE_RE.finditer(text or ""):
        raw = re.sub(r"\s+", "", match.group(0))
        prefix = (text or "")[max(0, match.start() - 18):match.start()]
        suffix = (text or "")[match.end():match.end() + 12]
        marker = "by" if re.search(r"までに|まで", suffix) else (
            "deadline" if re.search(r"期限|締切|期日", prefix) else "date"
        )
        values.append({"date": raw, "role": marker})
    # A deadline word without an explicit date is still a required qualifier.
    if not values and re.search(r"期限|締切|期日", text or ""):
        values.append({"date": "", "role": "deadline_unspecified"})
    unique = []
    for item in values:
        if item not in unique:
            unique.append(item)
    return tuple(unique)


def _best_evidence(claim: str, evidence: list[str]) -> tuple[str | None, float]:
    claim_tokens = _bigrams(claim)
    if not claim_tokens:
        return None, 0.0
    best, score = None, 0.0
    for sentence in evidence:
        tokens = _bigrams(sentence)
        overlap = len(claim_tokens & tokens) / max(1, len(claim_tokens))
        if overlap > score:
            best, score = sentence, overlap
    return best, score


def _condition_matches(source: tuple[dict, ...], claim: tuple[dict, ...]) -> bool:
    if len(source) != len(claim):
        return False
    remaining = list(claim)
    for expected in source:
        found = None
        for candidate in remaining:
            if expected["kind"] != candidate["kind"]:
                continue
            left, right = _bigrams(expected["target"] + expected["effect"]), _bigrams(candidate["target"] + candidate["effect"])
            overlap = len(left & right) / max(1, len(left))
            if overlap >= 0.55:
                found = candidate
                break
        if found is None:
            return False
        remaining.remove(found)
    return not remaining


def validate_semantic_constraints(answer: str, evidence: Iterable[dict],
                                  *, min_alignment: float = 0.30) -> dict:
    """Fail closed when aligned answer claims alter polarity, conditions or literals."""
    evidence_sentences = [
        sentence for item in evidence
        for sentence in _sentences(str(item.get("text", "")))
    ]
    results, failures = [], []
    for claim in _sentences(answer):
        semantic_claim = re.sub(r"[（(]出典.*?[）)]", "", claim).strip()
        source, alignment = _best_evidence(semantic_claim, evidence_sentences)
        if source is None or alignment < min_alignment:
            results.append({"claim": claim, "evidence_alignment": round(alignment, 4),
                            "supported": False, "reason": "no_aligned_evidence"})
            failures.append("claim_without_aligned_evidence")
            continue
        source_polarity = _polarity_signature(source)
        claim_polarity = _polarity_signature(semantic_claim)
        source_conditions = _condition_signature(source)
        claim_conditions = _condition_signature(semantic_claim)
        source_quantities = _quantity_signature(source)
        claim_quantities = _quantity_signature(semantic_claim)
        source_deadlines = _deadline_signature(source)
        claim_deadlines = _deadline_signature(semantic_claim)
        missing, extra = [], []
        if source_polarity != claim_polarity:
            if source_polarity:
                missing.append("polarity")
            if claim_polarity:
                extra.append("polarity")
            if source_polarity and claim_polarity:
                failures.append("polarity_mismatch")
        if not _condition_matches(source_conditions, claim_conditions):
            if source_conditions:
                missing.append("condition")
            if claim_conditions:
                extra.append("condition")
            if source_conditions and claim_conditions:
                failures.append("condition_mismatch")
        for item in source_quantities:
            if item not in claim_quantities:
                missing.append("quantity:" + item["value"])
        for item in claim_quantities:
            if item not in source_quantities:
                extra.append("quantity:" + item["value"])
        for item in source_deadlines:
            if item not in claim_deadlines:
                missing.append("deadline:" + str(item["date"]))
        for item in claim_deadlines:
            if item not in source_deadlines:
                extra.append("deadline:" + str(item["date"]))
        supported = not missing and not extra
        results.append({
            "claim": claim, "evidence": source,
            "evidence_alignment": round(alignment, 4),
            "source_semantics": {"polarity": list(source_polarity),
                "conditions": list(source_conditions), "quantities": list(source_quantities),
                "deadlines": [dict(item) for item in source_deadlines]},
            "claim_semantics": {"polarity": list(claim_polarity),
                "conditions": list(claim_conditions), "quantities": list(claim_quantities),
                "deadlines": [dict(item) for item in claim_deadlines]},
            "missing": missing, "extra": extra, "supported": supported,
        })
        failures.extend("missing_" + item for item in missing)
        failures.extend("unsupported_" + item for item in extra)
    return {
        "valid": bool(results) and not failures,
        "claim_count": len(results),
        "checked_claim_count": sum(bool(item.get("evidence")) for item in results),
        "failures": list(dict.fromkeys(failures)),
        "claims": results,
        "limitation": "Deterministic predicate/condition/literal comparison; not full semantic entailment.",
    }
