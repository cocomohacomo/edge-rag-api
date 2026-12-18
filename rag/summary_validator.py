"""Independent deterministic validation of evidence-bound transcript summaries.

The validator does not repair or rewrite summaries. It reports provenance, polarity,
condition, numeric/date, and cross-view consistency violations.
"""
from __future__ import annotations

from dataclasses import dataclass

import re

from rag.summary_composer import SummaryResult
from rag.transcript_ledger import TranscriptLedger
from rag.transcript_schema import TranscriptInput, validate_evidence_refs


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    code: str
    message: str
    claim_id: str | None = None


@dataclass(frozen=True, slots=True)
class ValidationReport:
    valid: bool
    issues: tuple[ValidationIssue, ...]
    checked_claim_count: int
    checked_evidence_ref_count: int


_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?(?:%|％)?")
_QUANTITY_RE = re.compile(r"\d+(?:/\d+)?(?:\.\d+)?(?:GB|MB|KB|TB|万円|千円|円|％|%|人|件|回|日|か月|ヶ月|月|年|時間|分|秒|km|m|kg|g|台|個)")
_DEADLINE_OPERATOR_RE = re.compile(r"(?:まで|以内|以降|以前|までに)")
_DATE_RE = re.compile(
    r"(?:令和|平成|昭和)?\d{1,4}年(?:\d{1,2}月)?(?:\d{1,2}日)?"
    r"|\d{1,2}月\d{1,2}日"
    r"|(?:来月|再来月|今月|今年|来年|年度末|月末|年末|\d{1,2}月末)"
)
_NEGATION_RE = re.compile(
    r"(?:ない|ません|不要|禁止|できません|しない|なく|ぬ|不可)"
)
_CONDITION_RE = re.compile(
    r"(?:場合|とき|際|ならば|なら|れば|たら|に応じて|を条件に|条件付き)"
)


def _text_tokens(pattern: re.Pattern[str], text: str) -> set[str]:
    return set(pattern.findall(text))


def validate_summary(
    ledger: TranscriptLedger,
    summary: SummaryResult,
    transcript: TranscriptInput,
) -> ValidationReport:
    """Check the composed output against its ledger and original transcript."""
    issues: list[ValidationIssue] = []
    claims = {claim.claim_id: claim for claim in ledger.claims}
    source_segments = {segment.segment_id: segment for segment in transcript.segments}

    if summary.transcript_id != transcript.transcript_id or ledger.transcript_id != transcript.transcript_id:
        issues.append(ValidationIssue("transcript_id_mismatch", "要約・台帳・原文の transcript_id が一致しません。"))

    narrative_by_id = {}
    checked_refs = 0
    represented_ids: set[str] = set()
    for sentence in summary.narrative_summary:
        if not sentence.claim_ids:
            issues.append(ValidationIssue("narrative_without_claim", "根拠主張 ID のないナラティブ文があります。"))
        for claim_id in sentence.claim_ids:
            claim = claims.get(claim_id)
            if claim is None:
                issues.append(ValidationIssue("unknown_claim", "台帳に存在しない claim_id が要約にあります。", claim_id))
                continue
            narrative_by_id.setdefault(claim_id, []).append(sentence.text)
            represented_ids.add(claim_id)
            if claim.status == "superseded":
                issues.append(ValidationIssue("superseded_claim_presented", "訂正済み主張が現行要約に含まれています。", claim_id))
            if not sentence.evidence:
                issues.append(ValidationIssue("missing_evidence", "ナラティブ文に根拠がありません。", claim_id))
            for ref in sentence.evidence:
                checked_refs += 1
                if ref not in claim.evidence:
                    issues.append(ValidationIssue("evidence_claim_mismatch", "根拠参照が対応する主張の根拠と一致しません。", claim_id))
                try:
                    validate_evidence_refs((ref,), transcript)
                except (TypeError, ValueError):
                    issues.append(ValidationIssue("invalid_provenance", "根拠の範囲または引用が原文と一致しません。", claim_id))

            source_text = " ".join(ref.quote for ref in claim.evidence)
            output_text = sentence.text
            source_negations = _text_tokens(_NEGATION_RE, source_text)
            output_negations = _text_tokens(_NEGATION_RE, output_text)
            if source_negations != output_negations:
                issues.append(ValidationIssue("polarity_omission", "原文の否定表現が要約文から失われています。", claim_id))
            source_conditions = _text_tokens(_CONDITION_RE, source_text)
            output_conditions = _text_tokens(_CONDITION_RE, output_text)
            if source_conditions != output_conditions:
                issues.append(ValidationIssue("condition_omission", "原文の条件表現が要約文から失われています。", claim_id))
            required_values = (_text_tokens(_NUMBER_RE, source_text) | _text_tokens(_DATE_RE, source_text) | _text_tokens(_QUANTITY_RE, source_text))
            output_values = (_text_tokens(_NUMBER_RE, output_text) | _text_tokens(_DATE_RE, output_text) | _text_tokens(_QUANTITY_RE, output_text))
            missing_values = required_values - output_values
            if missing_values:
                issues.append(ValidationIssue(
                    "numeric_or_date_omission",
                    "原文の数値・日付・期限が要約文から失われています: " + ", ".join(sorted(missing_values)),
                    claim_id,
                ))

    for claim in ledger.claims:
        if claim.status != "superseded" and claim.kind not in {"correction_marker", "withdrawal_marker"}:
            if claim.claim_id not in represented_ids:
                issues.append(ValidationIssue("claim_omission", "現行の実質主張がナラティブ要約にありません。", claim.claim_id))

    structured = summary.structured_summary
    structured_ids: set[str] = set()
    for topic in structured.topics:
        structured_ids.update(topic.claim_ids)
    if structured_ids != represented_ids:
        issues.append(ValidationIssue("dual_view_claim_mismatch", "ナラティブ要約と構造化要約の主張集合が一致しません。"))

    for item in (*structured.decisions, *structured.action_items,
                 *structured.speaker_positions, *structured.unresolved_items,
                 *structured.risks_and_conditions):
        claim = claims.get(item.claim_id)
        if claim is None:
            issues.append(ValidationIssue("structured_unknown_claim", "構造化項目が未知の claim_id を参照しています。", item.claim_id))
            continue
        if not item.evidence:
            issues.append(ValidationIssue("structured_missing_evidence", "構造化項目に根拠がありません。", item.claim_id))
        for ref in item.evidence:
            checked_refs += 1
            if ref not in claim.evidence:
                issues.append(ValidationIssue("structured_evidence_mismatch", "構造化項目の根拠が主張と一致しません。", item.claim_id))
            try:
                validate_evidence_refs((ref,), transcript)
            except (TypeError, ValueError):
                issues.append(ValidationIssue("invalid_structured_provenance", "構造化項目の根拠が原文と一致しません。", item.claim_id))

    return ValidationReport(
        valid=not issues,
        issues=tuple(issues),
        checked_claim_count=len(represented_ids),
        checked_evidence_ref_count=checked_refs,
    )
            source_deadline_ops = _text_tokens(_DEADLINE_OPERATOR_RE, source_text)
            output_deadline_ops = _text_tokens(_DEADLINE_OPERATOR_RE, output_text)
            if source_deadline_ops != output_deadline_ops:
                issues.append(ValidationIssue(
                    "deadline_operator_mismatch",
                    "期限の境界表現（まで・以内・以降など）が一致しません。",
                    claim_id,
                ))

