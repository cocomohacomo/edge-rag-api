import unittest

from rag.transcript_schema import TranscriptInput
from rag.transcript_normalizer import normalize_transcript
from rag.topic_segmenter import segment_topics
from rag.transcript_ledger import build_transcript_ledger


class TopicLedgerTests(unittest.TestCase):
    def _build(self, text):
        transcript = TranscriptInput.from_plain_text(text)
        normalized = normalize_transcript(transcript)
        topics = segment_topics(normalized)
        return transcript, topics, build_transcript_ledger(topics, transcript)

    def test_repeated_terms_keep_utterances_in_same_topic(self):
        _, topics, _ = self._build("予算案を確認します。予算案の金額を検討します。")
        self.assertEqual(len(topics.topics), 1)

    def test_explicit_topic_shift_splits_topic(self):
        _, topics, _ = self._build("予算案を確認します。次の議題に移ります。人員配置を検討します。")
        self.assertGreaterEqual(len(topics.topics), 2)

    def test_claims_have_exact_source_provenance(self):
        transcript, _, ledger = self._build("来月から試験運用を開始します。")
        claim = ledger.claims[0]
        ref = claim.evidence[0]
        source = transcript.segments[0].text
        self.assertEqual(source[ref.start:ref.end], ref.quote)
        self.assertEqual(claim.text, ref.quote)

    def test_correction_supersedes_prior_claim_but_retains_history(self):
        _, _, ledger = self._build("開始日は4月です。訂正します。開始日は5月です。")
        self.assertEqual(len(ledger.claims), 3)
        self.assertEqual(ledger.claims[0].status, "superseded")
        self.assertEqual(ledger.claims[1].status, "supported")

    def test_disagreement_is_not_erased(self):
        _, _, ledger = self._build("計画に賛成です。計画には反対です。")
        self.assertEqual(len(ledger.claims), 2)
        self.assertTrue(all(claim.status == "supported" for claim in ledger.claims))
        self.assertIn("opposes", {relation.relation for relation in ledger.relations})

    def test_proposal_is_not_promoted_to_decision(self):
        _, _, ledger = self._build("新方式を提案します。")
        self.assertEqual(ledger.claims[0].kind, "proposal")
        self.assertEqual(ledger.claims[0].status, "supported")


if __name__ == "__main__":
    unittest.main()
