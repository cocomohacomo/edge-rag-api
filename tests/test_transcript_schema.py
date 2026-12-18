import unittest

from rag.transcript_schema import (
    EvidenceRef,
    TranscriptInput,
    TranscriptSegment,
    TranscriptValidationError,
    validate_evidence_refs,
)


class TranscriptSchemaTests(unittest.TestCase):
    def test_parses_asr_segments_and_round_trips(self):
        raw = {
            "transcript_id": "meeting-001",
            "language": "ja",
            "segments": [{
                "segment_id": "s001", "speaker_id": "speaker-1",
                "start_ms": 1200, "end_ms": 4300,
                "text": "来月から新しいシステムを使いたい。",
                "confidence": 0.94,
            }],
        }
        transcript = TranscriptInput.from_dict(raw)
        self.assertEqual(transcript.segments[0].speaker_id, "speaker-1")
        self.assertEqual(transcript.segments[0].start_ms, 1200)
        self.assertEqual(TranscriptInput.from_dict(transcript.to_dict()), transcript)

    def test_plain_text_does_not_invent_speaker_or_time(self):
        transcript = TranscriptInput.from_plain_text("議題は予算です。")
        segment = transcript.segments[0]
        self.assertIsNone(segment.speaker_id)
        self.assertIsNone(segment.start_ms)
        self.assertIsNone(segment.end_ms)
        self.assertEqual(segment.text, "議題は予算です。")

    def test_rejects_mutable_segment_collection(self):
        with self.assertRaises(TranscriptValidationError):
            TranscriptInput("t", [TranscriptSegment("s1", "本文")])

    def test_rejects_duplicate_segment_ids(self):
        with self.assertRaises(TranscriptValidationError):
            TranscriptInput("t", (
                TranscriptSegment("s1", "A"),
                TranscriptSegment("s1", "B"),
            ))

    def test_rejects_incomplete_or_invalid_timestamps(self):
        for values in (
            {"start_ms": 10}, {"start_ms": -1, "end_ms": 2},
            {"start_ms": 3, "end_ms": 2}, {"start_ms": True, "end_ms": 2},
        ):
            with self.subTest(values=values), self.assertRaises(TranscriptValidationError):
                TranscriptSegment("s1", "本文", **values)

    def test_rejects_invalid_confidence(self):
        for confidence in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(confidence=confidence), self.assertRaises(TranscriptValidationError):
                TranscriptSegment("s1", "本文", confidence=confidence)

    def test_rejects_missing_segment_text_and_unknown_schema(self):
        with self.assertRaises(TranscriptValidationError):
            TranscriptInput.from_dict({"transcript_id": "t", "segments": [{"segment_id": "s"}]})
        with self.assertRaises(TranscriptValidationError):
            TranscriptInput("t", (), schema_version="2.0")

    def test_evidence_ref_must_match_exact_original_span(self):
        transcript = TranscriptInput.from_plain_text("担当者は佐藤です。")
        valid = EvidenceRef("text-0001", 4, 6, "佐藤")
        self.assertEqual(validate_evidence_refs([valid], transcript), (valid,))
        for invalid in (
            EvidenceRef("missing", 4, 6, "佐藤"),
            EvidenceRef("text-0001", 4, 6, "鈴木"),
            EvidenceRef("text-0001", -1, 2, "担"),
            EvidenceRef("text-0001", 4, 99, "佐藤"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(TranscriptValidationError):
                validate_evidence_refs([invalid], transcript)


if __name__ == "__main__":
    unittest.main()
