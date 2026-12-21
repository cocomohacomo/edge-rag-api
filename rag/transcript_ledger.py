"""Evidence-bound transcript claim ledger and explicit discourse relations."""
from __future__ import annotations

from dataclasses import dataclass
import re

from rag.transcript_schema import EvidenceRef, TranscriptInput, validate_evidence_refs
from rag.topic_segmenter import TopicSegmentation, TopicUtterance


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
    ("refines", re.compile(r"(?:補足します|具体的には|詳細には|正確には|加えて)")),
    ("decides", re.compile(r"(?:決定します|決定しました|ことにします|ことになりました|採用します)")),
    ("conditional_on", re.compile(r"(?:場合に限り|を条件に|であれば|ならば|場合は)")),
    ("responds_to", re.compile(r"(?:ご質問|質問について|回答します|お答えします|についてですが)")),
)
_CORRECTION_RE = re.compile(r"(?:訂正します|正しくは|言い直します|ではなく|じゃなくて|というより)")
_CORRECTION_MARKER_RE = re.compile(r"^(?:訂正します|正しくは|言い直します)[。！!]*$")
_WITHDRAW_RE = re.compile(r"(?:撤回します|取り下げます|取り消します)")
_POSITION_RE = re.compile(r"(?:賛成できません|反対|異議|賛成|同意|支持)")
_EXPLICIT_POSITION_TARGET_RE = re.compile(
    r"(?P<target>[^、。！？!?]{1,32}?)(?:について|に対して|の提案に|に)(?:は)?"
    r"(?:賛成|同意|支持|反対|異議|賛成できません)"
)
_PRONOUN_TARGET_RE = re.compile(r"(?:それ|その提案|その案|先ほどの提案|先ほどの案)")


def _evidence(item: TopicUtterance) -> EvidenceRef:
    return EvidenceRef(
        segment_id=item.analysis.segment_id,
        start=item.analysis.start,
        end=item.analysis.end,
        quote=item.analysis.text,
    )


def _with_status(claim: LedgerClaim, status: str) -> LedgerClaim:
    return LedgerClaim(
        claim_id=claim.claim_id, topic_id=claim.topic_id, kind=claim.kind,
        text=claim.text, speaker_id=claim.speaker_id,
        start_ms=claim.start_ms, end_ms=claim.end_ms,
        evidence=claim.evidence, status=status,
    )


def build_transcript_ledger(
    topics: TopicSegmentation,
    transcript: TranscriptInput,
) -> TranscriptLedger:
    """Create claims from utterances and relations only from explicit surface cues.

    No relation is inferred from adjacency, speaker change, or timestamp order alone.
    Standalone correction markers target the preceding substantive claim and bind to
    the following utterance. The prior claim remains as superseded history.
    """
    claims: list[LedgerClaim] = []
    relations: list[ClaimRelation] = []

    for topic in topics.topics:
        prior_substantive: LedgerClaim | None = None
        pending_correction_target: LedgerClaim | None = None
        for item in topic.utterances:
            analysis = item.analysis
            text = analysis.text.strip()
            correction_marker = bool(_CORRECTION_MARKER_RE.fullmatch(text))
            withdrawal = bool(_WITHDRAW_RE.search(text))
            kind = (
                "correction_marker" if correction_marker else
                "withdrawal_marker" if withdrawal else
                next(
                    (label for label in analysis.labels
                     if label in {"decision", "proposal", "action_request", "question", "negation", "condition", "uncertainty"}),
                    "statement",
                )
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

            if pending_correction_target is not None and pending_correction_target.speaker_id != claim.speaker_id:
                pending_correction_target = None

            if pending_correction_target is not None and pending_correction_target.speaker_id == claim.speaker_id:
                claims[claims.index(pending_correction_target)] = _with_status(
                    pending_correction_target, "superseded"
                )
                relations.append(ClaimRelation(
                    source_claim_id=pending_correction_target.claim_id,
                    target_claim_id=claim.claim_id,
                    relation="corrects",
                    evidence=claim.evidence,
                ))
                pending_correction_target = None
            elif withdrawal and prior_substantive is not None and prior_substantive.speaker_id == claim.speaker_id:
                claims[claims.index(prior_substantive)] = _with_status(
                    prior_substantive, "withdrawn"
                )
                relations.append(ClaimRelation(
                    source_claim_id=prior_substantive.claim_id,
                    target_claim_id=claim.claim_id,
                    relation="withdraws",
                    evidence=claim.evidence,
                ))
            elif prior_substantive is not None and not correction_marker:
                matched = next(
                    ((name, pattern) for name, pattern in _RELATION_RULES
                     if pattern.search(analysis.text)),
                    None,
                )
                if matched is not None:
                    relations.append(ClaimRelation(
                        source_claim_id=prior_substantive.claim_id,
                        target_claim_id=claim.claim_id,
                        relation=matched[0],
                        evidence=claim.evidence,
                    ))
                elif _POSITION_RE.search(analysis.text):
                    explicit = _EXPLICIT_POSITION_TARGET_RE.search(analysis.text)
                    pronoun = _PRONOUN_TARGET_RE.search(analysis.text)
                    candidates = [
                        candidate for candidate in claims
                        if candidate.status == "supported"
                        and candidate.kind not in {"correction_marker", "withdrawal_marker"}
                    ]
                    target_text = explicit.group("target").strip() if explicit else None
                    if target_text and target_text not in {"それ", "その提案", "その案"}:
                        candidates = [candidate for candidate in candidates if target_text in candidate.text]
                    elif pronoun:
                        candidates = [
                            candidate for candidate in candidates
                            if candidate.topic_id == claim.topic_id and candidate.kind == "proposal"
                        ]
                    else:
                        candidates = []
                    if len(candidates) == 1:
                        cue = _POSITION_RE.search(analysis.text).group(0)
                        relation_name = "opposes" if cue in {"反対", "異議", "賛成できません"} else "supports"
                        relations.append(ClaimRelation(
                            source_claim_id=candidates[0].claim_id,
                            target_claim_id=claim.claim_id,
                            relation=relation_name,
                            evidence=claim.evidence,
                        ))

            claims.append(claim)
            if correction_marker and prior_substantive is not None and prior_substantive.speaker_id == claim.speaker_id:
                pending_correction_target = prior_substantive
            elif not correction_marker and not withdrawal:
                prior_substantive = claim

    all_refs = tuple(ref for claim in claims for ref in claim.evidence)
    validate_evidence_refs(all_refs, transcript)
    return TranscriptLedger(transcript.transcript_id, tuple(claims), tuple(relations))
