"""Non-destructive transcript annotations with offsets into original text."""
from __future__ import annotations

from dataclasses import dataclass
import re

from rag.transcript_schema import TranscriptInput, TranscriptSegment


@dataclass(frozen=True, slots=True)
class TextAnnotation:
    segment_id: str
    start: int
    end: int
    text: str
    kind: str


@dataclass(frozen=True, slots=True)
class SentenceSpan:
    segment_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class NormalizedSegment:
    segment: TranscriptSegment
    annotations: tuple[TextAnnotation, ...]
    sentences: tuple[SentenceSpan, ...]


@dataclass(frozen=True, slots=True)
class NormalizedTranscript:
    transcript_id: str
    segments: tuple[NormalizedSegment, ...]


_FILLER_RE = re.compile(r"(?<![ぁ-んァ-ヶ一-龠])(?:えーと|ええと|あのー|あの|そのー|その|まあ|なんか|えー|うーん)(?![ぁ-んァ-ヶ一-龠])")
_REPEAT_RE = re.compile(r"(?P<unit>[ぁ-んァ-ヶ一-龠A-Za-z0-9]{2,12})(?:[、,]?\\s*)\\1")
_SENTENCE_END_RE = re.compile(r"[。！？!?]+|\\n+")


def _annotations(segment: TranscriptSegment) -> tuple[TextAnnotation, ...]:
    found: list[TextAnnotation] = []
    for kind, pattern in (("filler", _FILLER_RE), ("repetition", _REPEAT_RE)):
        for match in pattern.finditer(segment.text):
            found.append(TextAnnotation(
                segment_id=segment.segment_id,
                start=match.start(), end=match.end(),
                text=match.group(0), kind=kind,
            ))
    found.sort(key=lambda item: (item.start, item.end, item.kind))
    # Overlapping heuristic matches are ambiguous; retain the narrower single annotation.
    accepted: list[TextAnnotation] = []
    for item in found:
        if accepted and item.start < accepted[-1].end:
            previous = accepted[-1]
            if item.end - item.start < previous.end - previous.start:
                accepted[-1] = item
            continue
        accepted.append(item)
    return tuple(accepted)


def _sentences(segment: TranscriptSegment) -> tuple[SentenceSpan, ...]:
    text = segment.text
    spans: list[SentenceSpan] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end()
        left, right = start, end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            spans.append(SentenceSpan(segment.segment_id, left, right, text[left:right]))
        start = end
    left, right = start, len(text)
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    if left < right:
        spans.append(SentenceSpan(segment.segment_id, left, right, text[left:right]))
    return tuple(spans)


def normalize_transcript(transcript: TranscriptInput) -> NormalizedTranscript:
    """Annotate likely fillers/repetitions and sentence spans; never rewrite source text."""
    return NormalizedTranscript(
        transcript_id=transcript.transcript_id,
        segments=tuple(
            NormalizedSegment(segment, _annotations(segment), _sentences(segment))
            for segment in transcript.segments
        ),
    )
