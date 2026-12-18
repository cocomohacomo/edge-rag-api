"""Canonical, low-overhead input and provenance types for transcript summarization.

This module is deliberately independent of the legacy RAG/LLM pipeline. It validates
metadata without rewriting source text and uses only the Python standard library.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "1.0"
UNKNOWN_SPEAKER_ID = None


class TranscriptValidationError(ValueError):
    """Raised when transcript input violates the canonical schema."""


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    segment_id: str
    text: str
    speaker_id: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id.strip():
            raise TranscriptValidationError("segment_id must be a non-empty string")
        if not isinstance(self.text, str):
            raise TranscriptValidationError("segment text must be a string")
        if self.speaker_id is not None and (
            not isinstance(self.speaker_id, str) or not self.speaker_id.strip()
        ):
            raise TranscriptValidationError("speaker_id must be a non-empty string or null")
        if (self.start_ms is None) != (self.end_ms is None):
            raise TranscriptValidationError("start_ms and end_ms must be supplied together")
        if self.start_ms is not None:
            if type(self.start_ms) is not int or type(self.end_ms) is not int:
                raise TranscriptValidationError("timestamps must be integers")
            if self.start_ms < 0 or self.end_ms < self.start_ms:
                raise TranscriptValidationError("timestamps must be non-negative and end_ms >= start_ms")
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
                raise TranscriptValidationError("confidence must be a number or null")
            if not math.isfinite(float(self.confidence)) or not 0.0 <= self.confidence <= 1.0:
                raise TranscriptValidationError("confidence must be between 0.0 and 1.0")


@dataclass(frozen=True, slots=True)
class TranscriptInput:
    transcript_id: str
    segments: tuple[TranscriptSegment, ...]
    language: str = "ja"
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.transcript_id, str) or not self.transcript_id.strip():
            raise TranscriptValidationError("transcript_id must be a non-empty string")
        if not isinstance(self.language, str) or not self.language.strip():
            raise TranscriptValidationError("language must be a non-empty string")
        if self.schema_version != SCHEMA_VERSION:
            raise TranscriptValidationError(f"unsupported schema_version: {self.schema_version}")
        if not isinstance(self.segments, tuple):
            raise TranscriptValidationError("segments must be an immutable tuple")
        seen: set[str] = set()
        for segment in self.segments:
            if not isinstance(segment, TranscriptSegment):
                raise TranscriptValidationError("segments must contain TranscriptSegment values")
            if segment.segment_id in seen:
                raise TranscriptValidationError(f"duplicate segment_id: {segment.segment_id}")
            seen.add(segment.segment_id)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TranscriptInput":
        if not isinstance(value, Mapping):
            raise TranscriptValidationError("transcript input must be an object")
        raw_segments = value.get("segments")
        if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes)):
            raise TranscriptValidationError("segments must be an array")
        segments = []
        for index, raw in enumerate(raw_segments):
            if not isinstance(raw, Mapping):
                raise TranscriptValidationError(f"segments[{index}] must be an object")
            try:
                segments.append(TranscriptSegment(
                    segment_id=raw.get("segment_id"),
                    speaker_id=raw.get("speaker_id"),
                    start_ms=raw.get("start_ms"),
                    end_ms=raw.get("end_ms"),
                    text=raw.get("text"),
                    confidence=raw.get("confidence"),
                ))
            except TranscriptValidationError as exc:
                raise TranscriptValidationError(f"segments[{index}]: {exc}") from exc
        return cls(
            transcript_id=value.get("transcript_id"),
            language=value.get("language", "ja"),
            schema_version=value.get("schema_version", SCHEMA_VERSION),
            segments=tuple(segments),
        )

    @classmethod
    def from_plain_text(
        cls, text: str, transcript_id: str = "plain-text", language: str = "ja"
    ) -> "TranscriptInput":
        """Wrap raw text as one source segment without inventing speaker or timing."""
        if not isinstance(text, str):
            raise TranscriptValidationError("plain text input must be a string")
        return cls(
            transcript_id=transcript_id,
            language=language,
            segments=(TranscriptSegment(segment_id="text-0001", text=text),),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "transcript_id": self.transcript_id,
            "language": self.language,
            "segments": [
                {
                    "segment_id": item.segment_id,
                    "speaker_id": item.speaker_id,
                    "start_ms": item.start_ms,
                    "end_ms": item.end_ms,
                    "text": item.text,
                    "confidence": item.confidence,
                }
                for item in self.segments
            ],
        }


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """Exact source span; offsets are Python string indices into original segment text."""

    segment_id: str
    start: int
    end: int
    quote: str

    def validate_against(self, segment: TranscriptSegment) -> bool:
        return (
            self.segment_id == segment.segment_id
            and type(self.start) is int
            and type(self.end) is int
            and 0 <= self.start < self.end <= len(segment.text)
            and segment.text[self.start:self.end] == self.quote
            and bool(self.quote)
        )


def validate_evidence_refs(
    refs: Sequence[EvidenceRef], transcript: TranscriptInput
) -> tuple[EvidenceRef, ...]:
    """Return valid refs; raise rather than silently accepting broken provenance."""
    by_id = {segment.segment_id: segment for segment in transcript.segments}
    validated = []
    for index, ref in enumerate(refs):
        if not isinstance(ref, EvidenceRef):
            raise TranscriptValidationError(f"evidence_refs[{index}] must be EvidenceRef")
        segment = by_id.get(ref.segment_id)
        if segment is None or not ref.validate_against(segment):
            raise TranscriptValidationError(f"evidence_refs[{index}] does not match source text")
        validated.append(ref)
    return tuple(validated)
