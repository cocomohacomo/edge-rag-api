"""Evidence-bound transcript claim ledger and explicit discourse relations."""
from __future__ import annotations

from dataclasses import dataclass
import re

from rag.transcript_schema import EvidenceRef, TranscriptInput, validate_evidence_refs
from rag.topic_segmenter import TopicSegmentation, Topic, TopicUtterance


@dataclass(frozen=True, slots=True)
class LedgerClaim:
    claim_id: str
    topic_id: str
    kind: str
    text: str
    speaker_id: str | None
    start_ms: int | None
    end_ms: int | None
    evidence: tuple[EvidenceRef, ...]
    status: str = "supported"


@dataclass(frozen=True, slots=True)
class ClaimRelation:
    source_claim_id: str
    target_claim_id: str
    relation: str
    evidence: tuple[EvidenceRef, ...]


@dataclass(frozen=True, slots=True)
class TranscriptLedger:
    transcript_id: str
    claims: tuple[LedgerClaim, ...]
    relations: tuple[ClaimRelation, ...]


_RELATION_RULES = (
    ("corrects", re.compile(r"(?:訂正します|正しくは|言い直します|ではなく|じゃなくて|というより)")),
    ("opposes", re.compile(r"(?:反対です|賛成できません|異議があります|しかし|それは違います|ではありません)")),
    ("supports", re.compile(r"(?:その通り|賛成です|同意します|おっしゃる通り|支持します)")),
    ("refines", re.compile(r"(?:補足します|具体的には|詳細には|正確には|加えて)")),
    ("decides", re.compile(r"(?:決定します|決定しました|ことにします|ことになりました|採用します)")),
    ("conditional_on", re.compile(r"(?:場合に限り|を条件に|であれば|ならば|場合は)")),
    ("responds_to", re.compile(r"(?:ご質問|質問について|回答します|お答えします|についてですが)")),
)
_CORRECTION_RE = re.compile(r"(?:訂正します|正しくは|言い直します|ではなく|じゃなくて|というより)")
_WITHDRAW_RE = re.compile(r"(?:撤回します|取り下げます|取り消します)")
_DECISION_RE = re.compile(r"(?:決定します|決定しました|ことにします|ことになりました|採用します)")


def _evidence(item: TopicUtterance) -> EvidenceRef:
    return EvidenceRef(
        segment_id=item.analysis.segment_id,
        start=item.analysis.start,
        end=item.analysis.end,
        quote=item.analysis.text,
    )


def build_transcript_ledger(
    topics: TopicSegmentation,
    transcript: TranscriptInput,
) -> TranscriptLedger:
    """Create claims from utterances and relations only from explicit surface cues.

    No relation is inferred from adjacency, speaker change, or timestamp order alone.
    A correction/withdrawal can supersede a prior claim only within the same topic;
    the earlier claim remains in the ledger as history.
    """
    claims: list[LedgerClaim] = []
    relations: list[ClaimRelation] = []
    claims_by_topic: dict[str, list[LedgerClaim]] = {}

    for topic in topics.topics:
        topic_claims: list[LedgerClaim] = []
        for item in topic.utterances:
            analysis = item.analysis
            kind = next(
                (label for label in analysis.labels
                 if label in {"decision", "proposal", "action_request", "question", "negation", "condition", "uncertainty"}),
                "statement",
            )
            claim = LedgerClaim(
                claim_id=f"claim-{len(claims) + 1:06d}",
                topic_id=topic.topic_id,
                kind=kind,
                text=analysis.text,
                speaker_id=item.speaker_id,
                start_ms=item.start_ms,
                end_ms=item.end_ms,
                evidence=(_evidence(item),),
            )
            prior = topic_claims[-1] if topic_claims else None
            matched_relation = next(
                ((name, pattern) for name, pattern in _RELATION_RULES if pattern.search(analysis.text)),
                None,
            )
            if prior is not None and matched_relation is not None:
                relation_name, _ = matched_relation
                relations.append(ClaimRelation(
                    source_claim_id=prior.claim_id,
                    target_claim_id=claim.claim_id,
                    relation=relation_name,
                    evidence=claim.evidence,
                ))

            if prior is not None and _CORRECTION_RE.search(analysis.text):
                claims[claims.index(prior)] = LedgerClaim(
                    claim_id=prior.claim_id, topic_id=prior.topic_id, kind=prior.kind,
                    text=prior.text, speaker_id=prior.speaker_id,
                    start_ms=prior.start_ms, end_ms=prior.end_ms,
                    evidence=prior.evidence, status="superseded",
                )
            elif prior is not None and _WITHDRAW_RE.search(analysis.text):
                claims[claims.index(prior)] = LedgerClaim(
                    claim_id=prior.claim_id, topic_id=prior.topic_id, kind=prior.kind,
                    text=prior.text, speaker_id=prior.speaker_id,
                    start_ms=prior.start_ms, end_ms=prior.end_ms,
                    evidence=prior.evidence, status="withdrawn",
                )
            elif prior is not None and _DECISION_RE.search(analysis.text):
                # A decision is recorded as a new claim. It does not automatically
                # erase earlier proposals or dissenting positions.
                pass

            claims.append(claim)
            topic_claims.append(claim)
        claims_by_topic[topic.topic_id] = topic_claims

    all_refs = tuple(ref for claim in claims for ref in claim.evidence)
    validate_evidence_refs(all_refs, transcript)
    return TranscriptLedger(transcript.transcript_id, tuple(claims), tuple(relations))
