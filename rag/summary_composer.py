"""Deterministic dual summary composition from one evidence-bound ledger."""
from __future__ import annotations

from dataclasses import dataclass
import re

from rag.transcript_ledger import TranscriptLedger, LedgerClaim
from rag.transcript_schema import EvidenceRef


@dataclass(frozen=True, slots=True)
class NarrativeSentence:
    text: str
    claim_ids: tuple[str, ...]
    evidence: tuple


@dataclass(frozen=True, slots=True)
class TopicSummary:
    topic_id: str
    label: str
    claim_ids: tuple[str, ...]
    evidence: tuple


@dataclass(frozen=True, slots=True)
class DecisionSummary:
    text: str
    status: str
    claim_id: str
    evidence: tuple


@dataclass(frozen=True, slots=True)
class ActionItemSummary:
    task: str
    owner: str | None
    deadline: str | None
    status: str
    claim_id: str
    evidence: tuple


@dataclass(frozen=True, slots=True)
class SpeakerPositionSummary:
    speaker_id: str
    position: str
    position_type: str
    claim_id: str
    evidence: tuple


@dataclass(frozen=True, slots=True)
class UnresolvedSummary:
    text: str
    reason: str
    claim_id: str
    evidence: tuple


@dataclass(frozen=True, slots=True)
class ConditionSummary:
    condition_parts: tuple[str, ...]
    operator: str
    applies_to: str
    claim_id: str
    evidence: tuple


@dataclass(frozen=True, slots=True)
class StructuredSummary:
    topics: tuple[TopicSummary, ...]
    decisions: tuple[DecisionSummary, ...]
    action_items: tuple[ActionItemSummary, ...]
    speaker_positions: tuple[SpeakerPositionSummary, ...]
    unresolved_items: tuple[UnresolvedSummary, ...]
    risks_and_conditions: tuple[UnresolvedSummary, ...]
    conditions: tuple[ConditionSummary, ...]


@dataclass(frozen=True, slots=True)
class SummaryCoverage:
    ledger_claim_count: int
    represented_claim_count: int
    evidence_ref_count: int
    represented_source_segment_count: int


@dataclass(frozen=True, slots=True)
class SummaryResult:
    schema_version: str
    transcript_id: str
    narrative_summary: tuple[NarrativeSentence, ...]
    structured_summary: StructuredSummary
    coverage: SummaryCoverage
    warnings: tuple[str, ...]


def _substantive(claim: LedgerClaim) -> bool:
    return claim.kind not in {"correction_marker", "withdrawal_marker"}


def _topic_label(claims: tuple[LedgerClaim, ...]) -> str:
    for claim in claims:
        if _substantive(claim):
            text = claim.text.strip().rstrip("。！？!?")
            return text[:24] if text else "話題"
    return "話題"


_CONDITION_SPLIT_RE = re.compile(
    r"^(?P<condition>.+?)(?P<operator>場合に限り|場合は|場合、|ときは|とき、|を条件に|であれば|ならば|れば|たら|なら)(?P<target>.+)$"
)
_CONDITION_PART_RE = re.compile(r"(?:、|かつ|および|または)")


def _condition_attributes(claim: LedgerClaim) -> ConditionSummary | None:
    """Extract explicit antecedent/consequent text without semantic inference."""
    match = _CONDITION_SPLIT_RE.match(claim.text.strip().rstrip("。！？!?"))
    if match is None:
        return None
    condition = match.group("condition").strip()
    target = match.group("target").strip().lstrip("、, ").strip()
    if not condition or not target:
        return None
    parts = tuple(part.strip() for part in _CONDITION_PART_RE.split(condition) if part.strip())
    return ConditionSummary(
        condition_parts=parts or (condition,),
        operator=match.group("operator"),
        applies_to=target,
        claim_id=claim.claim_id,
        evidence=claim.evidence,
    )


def compose_summary(ledger: TranscriptLedger) -> SummaryResult:
    """Compose both views from exactly the same ledger claims.

    This initial composer deliberately quotes source utterances instead of
    paraphrasing them. Unknown owners and deadlines remain null.
    """
    by_topic: dict[str, list[LedgerClaim]] = {}
    for claim in ledger.claims:
        by_topic.setdefault(claim.topic_id, []).append(claim)

    narrative: list[NarrativeSentence] = []
    topics: list[TopicSummary] = []
    decisions: list[DecisionSummary] = []
    actions: list[ActionItemSummary] = []
    positions: list[SpeakerPositionSummary] = []
    unresolved: list[UnresolvedSummary] = []
    conditions: list[UnresolvedSummary] = []
    condition_attributes: list[ConditionSummary] = []
    warnings: list[str] = []
    relation_by_target = {relation.target_claim_id: relation for relation in ledger.relations}

    for topic_id, items in by_topic.items():
        claims = tuple(items)
        visible = tuple(
            claim for claim in claims
            if _substantive(claim) and claim.status != "superseded"
        )
        topics.append(TopicSummary(
            topic_id=topic_id,
            label=_topic_label(claims),
            claim_ids=tuple(claim.claim_id for claim in visible),
            evidence=tuple(ref for claim in visible for ref in claim.evidence),
        ))

        for claim in visible:
            extracted_condition = _condition_attributes(claim)
            if extracted_condition is not None:
                condition_attributes.append(extracted_condition)
            if claim.status == "withdrawn":
                sentence = f"（撤回）{claim.text}"
            elif claim.speaker_id:
                sentence = f"{claim.speaker_id}：{claim.text}"
            else:
                sentence = claim.text
            narrative.append(NarrativeSentence(
                text=sentence,
                claim_ids=(claim.claim_id,),
                evidence=claim.evidence,
            ))

            if claim.kind == "decision":
                decisions.append(DecisionSummary(
                    text=claim.text, status=claim.status,
                    claim_id=claim.claim_id, evidence=claim.evidence,
                ))
            elif claim.kind == "action_request":
                actions.append(ActionItemSummary(
                    task=claim.text, owner=None, deadline=None,
                    status=claim.status, claim_id=claim.claim_id,
                    evidence=claim.evidence,
                ))
            elif claim.kind in {"question", "uncertainty"}:
                unresolved.append(UnresolvedSummary(
                    text=claim.text, reason=claim.kind,
                    claim_id=claim.claim_id, evidence=claim.evidence,
                ))
            elif claim.kind == "condition" or "conditional_on" in claim.kind:
                conditions.append(UnresolvedSummary(
                    text=claim.text, reason="condition",
                    claim_id=claim.claim_id, evidence=claim.evidence,
                ))

            if claim.speaker_id and claim.kind == "proposal":
                positions.append(SpeakerPositionSummary(
                    speaker_id=claim.speaker_id, position=claim.text,
                    position_type="proposal", claim_id=claim.claim_id,
                    evidence=claim.evidence,
                ))
            elif claim.speaker_id and claim.claim_id in relation_by_target:
                relation = relation_by_target[claim.claim_id].relation
                if relation in {"supports", "opposes"}:
                    positions.append(SpeakerPositionSummary(
                        speaker_id=claim.speaker_id,
                        position=claim.text,
                        position_type=("agreement" if relation == "supports" else "disagreement"),
                        claim_id=claim.claim_id,
                        evidence=claim.evidence,
                    ))

    if any(claim.status == "superseded" for claim in ledger.claims):
        warnings.append("訂正により旧主張が superseded として履歴に保持されています。")
    if any(claim.status == "withdrawn" for claim in ledger.claims):
        warnings.append("撤回された主張があります。")
    if any(claim.speaker_id is None for claim in ledger.claims if _substantive(claim)):
        warnings.append("話者が不明な発言があります。")
    if actions:
        warnings.append("担当者・期限は明示抽出をまだ実装していないため未設定です。")

    represented_ids = {claim_id for sentence in narrative for claim_id in sentence.claim_ids}
    evidence_refs = tuple(ref for claim in ledger.claims for ref in claim.evidence)
    return SummaryResult(
        schema_version="1.0",
        transcript_id=ledger.transcript_id,
        narrative_summary=tuple(narrative),
        structured_summary=StructuredSummary(
            topics=tuple(topics),
            decisions=tuple(decisions),
            action_items=tuple(actions),
            speaker_positions=tuple(positions),
            unresolved_items=tuple(unresolved),
            risks_and_conditions=tuple(conditions),
            conditions=tuple(condition_attributes),
        ),
        coverage=SummaryCoverage(
            ledger_claim_count=len(ledger.claims),
            represented_claim_count=len(represented_ids),
            evidence_ref_count=len(evidence_refs),
            represented_source_segment_count=len({ref.segment_id for ref in evidence_refs}),
        ),
        warnings=tuple(warnings),
    )
