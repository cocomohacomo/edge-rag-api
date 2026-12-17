import unittest

from rag.attribute_validation import build_attribute_ledger, validate_attribute_ledger


class AttributeLedgerConflictTests(unittest.TestCase):
    def _ledger(self, values, hits):
        plan = {
            "question": "担当者は誰ですか？",
            "requirements": ["owner"],
            "evidence_mapping": {
                "owner": [{
                    "evidence_id": f"E{index}",
                    "source": hit["source"],
                    "values": values_by_hit,
                } for index, (hit, values_by_hit) in enumerate(zip(hits, values), 1)]
            },
        }
        return build_attribute_ledger(plan, hits)

    def test_distinct_values_in_same_passage_are_conflict(self):
        hits = [{"source": "minutes.md", "text": "担当者は佐藤または鈴木です。"}]
        ledger = self._ledger([["佐藤", "鈴木"]], hits)
        result = validate_attribute_ledger(ledger)

        self.assertEqual(ledger["attributes"][0]["status"], "conflict")
        self.assertTrue(result["has_conflict"])
        self.assertEqual(result["attributes"][0]["status"], "conflict")
        self.assertEqual(result["supported"], [])
        self.assertEqual(result["insufficient"], [])

    def test_distinct_values_across_passages_are_conflict(self):
        hits = [
            {"source": "minutes-a.md", "text": "担当者は佐藤です。"},
            {"source": "minutes-b.md", "text": "担当者は鈴木です。"},
        ]
        ledger = self._ledger([["佐藤"], ["鈴木"]], hits)
        result = validate_attribute_ledger(ledger)

        self.assertEqual(ledger["attributes"][0]["status"], "conflict")
        self.assertTrue(result["has_conflict"])
        self.assertEqual(result["supported"], [])

    def test_multiple_method_facets_are_insufficient_not_conflicting(self):
        hits = [{"source": "spec.md", "text": "CPUのみでローカル実行する方式を採用する。"}]
        ledger = {
            "question": "実行方式は？",
            "requirements": ["method"],
            "evidence_mapping": {
                "method": [{
                    "evidence_id": "E1",
                    "source": "spec.md",
                    "values": ["CPUのみ", "ローカル実行"],
                }]
            },
        }
        built = build_attribute_ledger(ledger, hits)
        result = validate_attribute_ledger(built)

        self.assertEqual(built["attributes"][0]["status"], "insufficient")
        self.assertFalse(result["has_conflict"])
        self.assertEqual(result["supported"], [])
        self.assertEqual(result["insufficient"], ["method"])

    def test_same_value_repeated_across_passages_remains_supported(self):
        hits = [
            {"source": "minutes-a.md", "text": "担当者は佐藤です。"},
            {"source": "minutes-b.md", "text": "担当者は佐藤です。"},
        ]
        ledger = self._ledger([["佐藤"], ["佐藤"]], hits)
        result = validate_attribute_ledger(ledger)

        self.assertEqual(ledger["attributes"][0]["status"], "supported")
        self.assertFalse(result["has_conflict"])
        self.assertEqual(result["supported"], ["owner"])


if __name__ == "__main__":
    unittest.main()
