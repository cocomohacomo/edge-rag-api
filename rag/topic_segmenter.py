"""Deterministic topic grouping with conservative lexical continuity."""
from __future__ import annotations

from dataclasses import dataclass
import re

from rag.transcript_normalizer import NormalizedTranscript
from rag.utterance_analyzer import UtteranceAnalysis, analyze_utterances


@dataclass(frozen=True, slots=True)
class TopicUtterance:
    analysis: UtteranceAnalysis
    speaker_id: str | None
    start_ms: int | None
    end_ms: int | None


@dataclass(frozen=True, slots=True)
class Topic:
    topic_id: str
    utterances: tuple[TopicUtterance, ...]
    anchor_terms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TopicSegmentation:
    transcript_id: str
    topics: tuple[Topic, ...]


_TERM_RE = re.compile(r"[一-龠々〆ヵヶ]{2,}|[ァ-ヶー]{3,}|[A-Za-z][A-Za-z0-9_-]{2,}")
_STOP_TERMS = frozenset({
    "これ", "それ", "ため", "こと", "もの", "ところ", "今回", "前回",
    "確認", "対応", "必要", "予定", "場合", "資料", "以上", "以下",
    "自分", "皆さん", "こちら", "それぞれ",
})
_TOPIC_SHIFT_RE = re.compile(r"(?:話題を変え|次の議題|別件ですが|さて次に|続いて)")
_CORRECTION_MARKER_RE = re.compile(r"^(?:訂正します|正しくは|言い直します)[。！!]*$")
_WITHDRAWAL_MARKER_RE = re.compile(r"^(?:撤回します|取り下げます|取り消します)[。！!]*$")
_DEFAULT_GAP_MS = 180_000


def _terms(text: str) -> frozenset[str]:
    return frozenset(
        term for term in _TERM_RE.findall(text)
        if term not in _STOP_TERMS and len(term) >= 2
    )


def _overlap(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def segment_topics(
    transcript: NormalizedTranscript,
    *,
    gap_threshold_ms: int = _DEFAULT_GAP_MS,
    continuity_threshold: float = 0.34,
) -> TopicSegmentation:
    """Group sentences by explicit shifts, gaps, and lexical continuity.

    A standalone correction marker and its immediately following utterance are
    kept with the preceding topic so the ledger can bind the correction safely.
    Explicit topic-shift markers still take precedence.
    """
    if gap_threshold_ms < 0:
        raise ValueError("gap_threshold_ms must be non-negative")
    if not 0.0 <= continuity_threshold <= 1.0:
        raise ValueError("continuity_threshold must be between 0 and 1")

    flattened: list[TopicUtterance] = []
    for normalized in transcript.segments:
        for analysis in analyze_utterances(normalized.sentences):
            flattened.append(TopicUtterance(
                analysis=analysis,
                speaker_id=normalized.segment.speaker_id,
                start_ms=normalized.segment.start_ms,
                end_ms=normalized.segment.end_ms,
            ))

    grouped: list[list[TopicUtterance]] = []
    group_terms: list[set[str]] = []
    previous_end: int | None = None
    previous_was_correction_marker = False
    for item in flattened:
        text = item.analysis.text.strip()
        current_terms = _terms(text)
        explicit_shift = bool(_TOPIC_SHIFT_RE.search(text))
        correction_marker = bool(_CORRECTION_MARKER_RE.fullmatch(text))
        withdrawal_marker = bool(_WITHDRAWAL_MARKER_RE.fullmatch(text))
        correction_bridge = (
            correction_marker or withdrawal_marker or previous_was_correction_marker
        )
        timed_gap = (
            previous_end is not None
            and item.start_ms is not None
            and item.start_ms - previous_end > gap_threshold_ms
        )
        continuity = _overlap(frozenset(group_terms[-1]), current_terms) if grouped else 0.0
        should_start = (
            not grouped
            or explicit_shift
            or (
                not correction_bridge
                and (
                    timed_gap
                    or (bool(current_terms) and continuity < continuity_threshold)
                )
            )
        )
        if should_start:
            grouped.append([])
            group_terms.append(set())
        grouped[-1].append(item)
        group_terms[-1].update(current_terms)
        if item.end_ms is not None:
            previous_end = item.end_ms
        previous_was_correction_marker = correction_marker

    topics = tuple(
        Topic(
            topic_id=f"topic-{index + 1:04d}",
            utterances=tuple(items),
            anchor_terms=tuple(sorted(group_terms[index])),
        )
        for index, items in enumerate(grouped)
    )
    return TopicSegmentation(transcript.transcript_id, topics)
