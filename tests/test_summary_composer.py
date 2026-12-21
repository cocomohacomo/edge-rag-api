import unittest

from rag.transcript_schema import TranscriptInput
from rag.transcript_normalizer import normalize_transcript
from rag.topic_segmenter import segment_topics
from rag.transcript_ledger import build_transcript_ledger
from rag.summary_composer import compose_summary


class SummaryComposerTests(unittest.TestCase):
    def _compose(self, raw):
        transcript = TranscriptInput.from_dict(raw)
        topics = segment_topics(normalize_transcript(transcript))
        ledger = build_transcript_ledger(topics, transcript)
        return transcript, ledger, compose_summary(ledger)

    def test_both_views_reference_same_source_claims(self):
        transcript, ledger, result = self._compose({
            "transcript_id": "meeting-1",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "新方式を提案します。"},
                {"segment_id": "s2", "speaker_id": "spk2", "text": "来月実施することにします。"},
            ],
        })
        narrative_ids = {claim_id for sentence in result.narrative_summary for claim_id in sentence.claim_ids}
        structured_ids = {
            claim_id
            for group in result.structured_summary.topics
            for claim_id in group.claim_ids
        }
        self.assertEqual(narrative_ids, structured_ids)
        for sentence in result.narrative_summary:
            ref = sentence.evidence[0]
            source = next(item.text for item in transcript.segments if item.segment_id == ref.segment_id)
            self.assertEqual(source[ref.start:ref.end], ref.quote)
        self.assertEqual(result.transcript_id, ledger.transcript_id)

    def test_decisions_and_actions_keep_unknown_owner_and_deadline_null(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-2",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "来月実施することにします。"},
                {"segment_id": "s2", "speaker_id": "spk1", "text": "資料を提出してください。"},
            ],
        })
        structured = result.structured_summary
        self.assertEqual(len(structured.decisions), 1)
        self.assertEqual(len(structured.action_items), 1)
        self.assertIsNone(structured.action_items[0].owner)
        self.assertIsNone(structured.action_items[0].deadline)

    def test_proposal_is_not_promoted_to_decision(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-3",
            "segments": [{"segment_id": "s1", "text": "新方式を提案します。"}],
        })
        self.assertEqual(result.structured_summary.decisions, ())
        self.assertEqual(result.structured_summary.topics[0].claim_ids, ("claim-000001",))

    def test_explicit_agreement_and_disagreement_remain_speaker_positions(self):
        _, ledger, result = self._compose({
            "transcript_id": "meeting-5",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "新方式を提案します。"},
                {"segment_id": "s2", "speaker_id": "spk2", "text": "新方式に賛成です。"},
                {"segment_id": "s3", "speaker_id": "spk3", "text": "新方式には反対です。"},
            ],
        })
        position_types = {item.position_type for item in result.structured_summary.speaker_positions}
        self.assertIn("proposal", position_types)
        self.assertIn("agreement", position_types)
        self.assertIn("disagreement", position_types)
        self.assertEqual(
            {relation.relation for relation in ledger.relations} & {"supports", "opposes"},
            {"supports", "opposes"},
        )

    def test_bare_agreement_is_not_linked_by_adjacency(self):
        _, ledger, result = self._compose({
            "transcript_id": "meeting-bare-agreement",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "新方式を提案します。"},
                {"segment_id": "s2", "speaker_id": "spk2", "text": "賛成です。"},
            ],
        })
        self.assertFalse(any(r.relation == "supports" for r in ledger.relations))
        self.assertTrue(any(item.reason == "agreement_target_unresolved"
                            for item in result.structured_summary.unresolved_items))

    def test_explicit_named_subject_links_to_matching_claim(self):
        _, ledger, result = self._compose({
            "transcript_id": "meeting-explicit-target",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "新方式を提案します。"},
                {"segment_id": "s2", "speaker_id": "spk2", "text": "新方式に賛成です。"},
            ],
        })
        relation = next(r for r in ledger.relations if r.relation == "supports")
        self.assertEqual(relation.source_claim_id, "claim-000001")
        self.assertTrue(any(item.position_type == "agreement"
                            for item in result.structured_summary.speaker_positions))

    def test_ambiguous_pronoun_does_not_choose_between_multiple_proposals(self):
        _, ledger, result = self._compose({
            "transcript_id": "meeting-ambiguous-agreement",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "新方式を提案します。"},
                {"segment_id": "s2", "speaker_id": "spk2", "text": "別案を提案します。"},
                {"segment_id": "s3", "speaker_id": "spk3", "text": "その提案には賛成です。"},
            ],
        })
        self.assertFalse(any(r.relation == "supports" for r in ledger.relations))
        self.assertTrue(any(item.reason == "agreement_target_unresolved"
                            for item in result.structured_summary.unresolved_items))

    def test_explicit_disagreement_uses_named_target(self):
        _, ledger, result = self._compose({
            "transcript_id": "meeting-explicit-disagreement",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "新方式を提案します。"},
                {"segment_id": "s2", "speaker_id": "spk2", "text": "新方式には反対です。"},
            ],
        })
        relation = next(r for r in ledger.relations if r.relation == "opposes")
        self.assertEqual(relation.source_claim_id, "claim-000001")
        self.assertTrue(any(item.position_type == "disagreement"
                            for item in result.structured_summary.speaker_positions))

    def test_superseded_claim_is_not_presented_as_current_summary(self):
        _, ledger, result = self._compose({
            "transcript_id": "meeting-4",
            "segments": [{"segment_id": "s1", "text": "開始日は4月です。訂正します。開始日は5月です。"}],
        })
        narrative_ids = {claim_id for sentence in result.narrative_summary for claim_id in sentence.claim_ids}
        self.assertNotIn(ledger.claims[0].claim_id, narrative_ids)
        self.assertIn(ledger.claims[0].claim_id, {claim.claim_id for claim in ledger.claims if claim.status == "superseded"})
        self.assertTrue(result.warnings)


    def test_explicit_condition_is_split_from_applicability_target(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-condition-1",
            "segments": [{"segment_id": "s1", "text": "申請した場合に限り補助対象です。"}],
        })
        condition = result.structured_summary.conditions[0]
        self.assertEqual(condition.condition_parts, ("申請した",))
        self.assertEqual(condition.operator, "場合に限り")
        self.assertEqual(condition.applies_to, "補助対象です")
        self.assertEqual(condition.claim_id, "claim-000001")

    def test_compound_conditions_keep_each_explicit_part_and_target(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-condition-2",
            "segments": [{"segment_id": "s1", "text": "予算を確保し、議会の承認を得た場合に限り、来年度から実施します。"}],
        })
        condition = result.structured_summary.conditions[0]
        self.assertEqual(condition.condition_parts, ("予算を確保し", "議会の承認を得た"))
        self.assertEqual(condition.applies_to, "来年度から実施します")
        self.assertEqual(condition.operator, "場合に限り")

    def test_condition_without_supported_boundary_is_not_guessed(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-condition-3",
            "segments": [{"segment_id": "s1", "text": "条件については別途検討します。"}],
        })
        self.assertEqual(result.structured_summary.conditions, ())


    def test_explicit_owner_and_deadline_are_extracted_from_action(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-action-explicit",
            "segments": [{"segment_id": "s1", "text": "田中さんが担当しますので、来週金曜日までに資料を提出してください。"}],
        })
        action = result.structured_summary.action_items[0]
        self.assertEqual(action.owner, "田中さん")
        self.assertEqual(action.deadline, "来週金曜日までに")

    def test_owner_and_deadline_are_independently_optional(self):
        _, _, owner_only = self._compose({
            "transcript_id": "meeting-action-owner",
            "segments": [{"segment_id": "s1", "text": "担当は田中さんです。田中さんが資料を提出してください。"}],
        })
        # The assignment and request are separate utterances; no cross-utterance owner inference.
        self.assertIsNone(owner_only.structured_summary.action_items[0].owner)
        self.assertIsNone(owner_only.structured_summary.action_items[0].deadline)

        _, _, deadline_only = self._compose({
            "transcript_id": "meeting-action-deadline",
            "segments": [{"segment_id": "s1", "text": "来週までに資料を提出してください。"}],
        })
        action = deadline_only.structured_summary.action_items[0]
        self.assertIsNone(action.owner)
        self.assertEqual(action.deadline, "来週までに")

    def test_speaker_identity_is_not_used_as_action_owner(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-action-speaker",
            "segments": [{"segment_id": "s1", "speaker_id": "spk2", "text": "来週までに資料を提出してください。"}],
        })
        action = result.structured_summary.action_items[0]
        self.assertIsNone(action.owner)
        self.assertEqual(action.deadline, "来週までに")


    def test_multiple_actions_keep_independent_owners_and_deadlines(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-multiple-actions",
            "segments": [
                {"segment_id": "s1", "text": "田中さんが担当しますので、来週金曜日までに資料を提出してください。"},
                {"segment_id": "s2", "text": "佐藤氏が担当しますので、12月20日までに見積書を作成してください。"},
            ],
        })
        actions = result.structured_summary.action_items
        self.assertEqual(len(actions), 2)
        self.assertEqual(
            [(item.owner, item.deadline) for item in actions],
            [("田中さん", "来週金曜日までに"), ("佐藤氏", "12月20日までに")],
        )
        self.assertEqual(len({item.claim_id for item in actions}), 2)

    def test_correction_replaces_action_without_retaining_old_owner_or_deadline(self):
        _, ledger, result = self._compose({
            "transcript_id": "meeting-action-correction",
            "segments": [
                {"segment_id": "s1", "text": "田中さんが担当しますので、来週までに資料を提出してください。"},
                {"segment_id": "s2", "text": "訂正します。"},
                {"segment_id": "s3", "text": "佐藤さんが担当しますので、12月20日までに資料を提出してください。"},
            ],
        })
        actions = result.structured_summary.action_items
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].owner, "佐藤さん")
        self.assertEqual(actions[0].deadline, "12月20日までに")
        self.assertEqual(actions[0].status, "supported")
        self.assertTrue(any(c.status == "superseded" for c in ledger.claims))
        self.assertTrue(any(r.relation == "corrects" for r in ledger.relations))

    def test_action_owner_and_deadline_do_not_leak_to_adjacent_action(self):
        _, _, result = self._compose({
            "transcript_id": "meeting-action-no-leak",
            "segments": [
                {"segment_id": "s1", "text": "田中さんが担当しますので、来週までに資料を提出してください。"},
                {"segment_id": "s2", "text": "見積書を作成してください。"},
            ],
        })
        actions = result.structured_summary.action_items
        self.assertEqual(len(actions), 2)
        self.assertEqual((actions[0].owner, actions[0].deadline), ("田中さん", "来週までに"))
        self.assertEqual((actions[1].owner, actions[1].deadline), (None, None))


    def test_correction_from_different_speaker_does_not_supersede_prior_claim(self):
        _, ledger, result = self._compose({
            "transcript_id": "meeting-cross-speaker-correction",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "開始日は4月です。"},
                {"segment_id": "s2", "speaker_id": "spk1", "text": "訂正します。"},
                {"segment_id": "s3", "speaker_id": "spk2", "text": "開始日は5月です。"},
            ],
        })
        original = next(claim for claim in ledger.claims if claim.text == "開始日は4月です。")
        self.assertEqual(original.status, "supported")
        self.assertFalse(any(r.relation == "corrects" for r in ledger.relations))
        self.assertEqual(len(result.narrative_summary), 2)

    def test_pending_correction_expires_when_speaker_changes(self):
        _, ledger, _ = self._compose({
            "transcript_id": "meeting-expired-correction",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "開始日は4月です。"},
                {"segment_id": "s2", "speaker_id": "spk1", "text": "訂正します。"},
                {"segment_id": "s3", "speaker_id": "spk2", "text": "別件を確認します。"},
                {"segment_id": "s4", "speaker_id": "spk1", "text": "開始日は5月です。"},
            ],
        })
        original = next(claim for claim in ledger.claims if claim.text == "開始日は4月です。")
        self.assertEqual(original.status, "supported")
        self.assertFalse(any(r.relation == "corrects" for r in ledger.relations))

    def test_withdrawal_from_different_speaker_does_not_withdraw_prior_claim(self):
        _, ledger, _ = self._compose({
            "transcript_id": "meeting-cross-speaker-withdrawal",
            "segments": [
                {"segment_id": "s1", "speaker_id": "spk1", "text": "開始日は4月です。"},
                {"segment_id": "s2", "speaker_id": "spk2", "text": "撤回します。"},
            ],
        })
        original = next(claim for claim in ledger.claims if claim.text == "開始日は4月です。")
        self.assertEqual(original.status, "supported")
        self.assertFalse(any(r.relation == "withdraws" for r in ledger.relations))


if __name__ == "__main__":
    unittest.main()
