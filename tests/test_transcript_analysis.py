import unittest

from rag.transcript_schema import TranscriptInput
from rag.transcript_normalizer import normalize_transcript
from rag.utterance_analyzer import analyze_utterances


class TranscriptAnalysisTests(unittest.TestCase):
    def test_normalization_preserves_original_text_and_offsets(self):
        source = "えーと、予算を予算を確認します。"
        transcript = TranscriptInput.from_plain_text(source)
        normalized = normalize_transcript(transcript)
        item = normalized.segments[0]
        self.assertEqual(item.segment.text, source)
        self.assertEqual(item.annotations[0].kind, "filler")
        for annotation in item.annotations:
            self.assertEqual(source[annotation.start:annotation.end], annotation.text)
        self.assertEqual(item.sentences[0].text, source)

    def test_sentence_spans_are_exact_and_unicode_safe(self):
        source = "佐藤さん、確認します。\n鈴木さんは未定です！"
        item = normalize_transcript(TranscriptInput.from_plain_text(source)).segments[0]
        self.assertEqual([span.text for span in item.sentences],
                         ["佐藤さん、確認します。", "鈴木さんは未定です！"])
        for span in item.sentences:
            self.assertEqual(source[span.start:span.end], span.text)

    def test_labels_question_proposal_decision_and_request(self):
        source = "この案で進めますか？この方法を提案します。来月実施することにします。資料を提出してください。"
        sentences = normalize_transcript(TranscriptInput.from_plain_text(source)).segments[0].sentences
        labels = [set(item.labels) for item in analyze_utterances(sentences)]
        self.assertIn("question", labels[0])
        self.assertIn("proposal", labels[1])
        self.assertIn("decision", labels[2])
        self.assertIn("action_request", labels[3])

    def test_negation_condition_correction_and_uncertainty_are_distinct(self):
        source = "外部接続は必要ありません。申請した場合に限ります。AではなくBです。実施は未定です。"
        sentences = normalize_transcript(TranscriptInput.from_plain_text(source)).segments[0].sentences
        labels = [set(item.labels) for item in analyze_utterances(sentences)]
        self.assertIn("negation", labels[0])
        self.assertIn("condition", labels[1])
        self.assertIn("correction", labels[2])
        self.assertIn("uncertainty", labels[3])

    def test_no_owner_or_decision_is_invented(self):
        source = "来月までに対応する必要があるかもしれません。"
        sentence = normalize_transcript(TranscriptInput.from_plain_text(source)).segments[0].sentences
        result = analyze_utterances(sentence)[0]
        self.assertIn("uncertainty", result.labels)
        self.assertNotIn("decision", result.labels)
        self.assertNotIn("action_request", result.labels)


if __name__ == "__main__":
    unittest.main()
