import unittest
from dataclasses import replace

from rag.transcript_schema import TranscriptInput
from rag.transcript_normalizer import normalize_transcript
from rag.topic_segmenter import segment_topics
from rag.transcript_ledger import build_transcript_ledger
from rag.summary_composer import compose_summary
from rag.summary_validator import validate_summary, compose_validated_summary


class SummaryValidatorTests(unittest.TestCase):
    def _build(self, text):
        transcript = TranscriptInput.from_plain_text(text, transcript_id="validator-test")
        ledger = build_transcript_ledger(segment_topics(normalize_transcript(transcript)), transcript)
        return transcript, ledger, compose_summary(ledger)

    def test_valid_dual_summary_passes(self):
        transcript, ledger, summary = self._build("来月から試験運用を開始します。")
        report = validate_summary(ledger, summary, transcript)
        self.assertTrue(report.valid, report.issues)

    def test_detects_missing_negative_polarity(self):
        transcript, ledger, summary = self._build("予算は増額しません。")
        sentence = summary.narrative_summary[0]
        summary = replace(summary, narrative_summary=(
            replace(sentence, text="予算は増額します。"),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("polarity_omission", {issue.code for issue in report.issues})

    def test_detects_missing_condition(self):
        transcript, ledger, summary = self._build("予算が確保できれば実施します。")
        sentence = summary.narrative_summary[0]
        summary = replace(summary, narrative_summary=(
            replace(sentence, text="実施します。"),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("condition_omission", {issue.code for issue in report.issues})

    def test_detects_missing_number_and_deadline(self):
        transcript, ledger, summary = self._build("5月末までに予算を10%削減します。")
        sentence = summary.narrative_summary[0]
        summary = replace(summary, narrative_summary=(
            replace(sentence, text="予算を削減します。"),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("numeric_or_date_omission", {issue.code for issue in report.issues})

    def test_detects_broken_evidence_quote(self):
        transcript, ledger, summary = self._build("計画を見直します。")
        sentence = summary.narrative_summary[0]
        broken_ref = replace(sentence.evidence[0], quote="別の文章")
        summary = replace(summary, narrative_summary=(
            replace(sentence, evidence=(broken_ref,)),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("invalid_provenance", {issue.code for issue in report.issues})

    def test_detects_dual_view_claim_mismatch(self):
        transcript, ledger, summary = self._build("計画を見直します。")
        topic = summary.structured_summary.topics[0]
        structured = replace(summary.structured_summary, topics=(
            replace(topic, claim_ids=()),
        ))
        report = validate_summary(ledger, replace(summary, structured_summary=structured), transcript)
        self.assertIn("dual_view_claim_mismatch", {issue.code for issue in report.issues})

    def test_detects_added_negative_polarity(self):
        transcript, ledger, summary = self._build("ネットワーク接続を必要とします。")
        sentence = summary.narrative_summary[0]
        summary = replace(summary, narrative_summary=(
            replace(sentence, text="ネットワーク接続を必要としません。"),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("polarity_added", {issue.code for issue in report.issues})

    def test_distinguishes_changed_negative_polarity(self):
        transcript, ledger, summary = self._build("予算は増額しません。")
        sentence = summary.narrative_summary[0]
        summary = replace(summary, narrative_summary=(
            replace(sentence, text="予算は増額できません。"),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("polarity_changed", {issue.code for issue in report.issues})

    def test_distinguishes_added_condition(self):
        transcript, ledger, summary = self._build("予算を確保します。")
        sentence = summary.narrative_summary[0]
        summary = replace(summary, narrative_summary=(
            replace(sentence, text="予算を確保できれば実施します。"),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("condition_added", {issue.code for issue in report.issues})

    def test_detects_unit_change(self):
        transcript, ledger, summary = self._build("メモリ容量は8GBとします。")
        sentence = summary.narrative_summary[0]
        summary = replace(summary, narrative_summary=(
            replace(sentence, text="メモリ容量は8MBとします。"),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("numeric_or_date_omission", {issue.code for issue in report.issues})

    def test_detects_deadline_boundary_drop(self):
        transcript, ledger, summary = self._build("提出期限は12月20日までとします。")
        sentence = summary.narrative_summary[0]
        summary = replace(summary, narrative_summary=(
            replace(sentence, text="提出期限は12月20日とします。"),
        ))
        report = validate_summary(ledger, summary, transcript)
        self.assertIn("deadline_operator_mismatch", {issue.code for issue in report.issues})

    def test_composition_entrypoint_always_returns_validation_report(self):
        transcript = TranscriptInput.from_plain_text("計画を見直します。", transcript_id="entrypoint")
        ledger = build_transcript_ledger(segment_topics(normalize_transcript(transcript)), transcript)
        result = compose_validated_summary(ledger, transcript)
        self.assertTrue(result.validation.valid, result.validation.issues)
        self.assertEqual(result.summary.transcript_id, transcript.transcript_id)


if __name__ == "__main__":
    unittest.main()
