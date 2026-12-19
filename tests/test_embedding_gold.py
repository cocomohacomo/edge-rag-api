import json
import unittest
from pathlib import Path


class EmbeddingGoldCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "embedding_retrieval_gold.json"
        cls.gold = json.loads(path.read_text(encoding="utf-8"))

    def test_gold_sources_and_query_ids_are_unique(self):
        sources = [row["source"] for row in self.gold["documents"]]
        query_ids = [row["id"] for row in self.gold["queries"]]
        self.assertEqual(len(sources), len(set(sources)))
        self.assertEqual(len(query_ids), len(set(query_ids)))

    def test_every_answerable_query_points_to_known_sources(self):
        sources = {row["source"] for row in self.gold["documents"]}
        for query in self.gold["queries"]:
            if query.get("expected_no_answer", False):
                self.assertEqual(query["relevant_sources"], [], query["id"])
            else:
                self.assertTrue(query["relevant_sources"], query["id"])
                self.assertTrue(set(query["relevant_sources"]).issubset(sources), query["id"])

    def test_challenge_coverage_and_unanswerable_probes(self):
        counts = {}
        for query in self.gold["queries"]:
            challenge = query.get("challenge_type", "unspecified")
            counts[challenge] = counts.get(challenge, 0) + 1
        for challenge in ("paraphrase", "vocabulary_mismatch", "negation",
                          "condition", "quantity", "deadline", "hard_negative"):
            self.assertGreaterEqual(counts.get(challenge, 0), 2, challenge)
        no_answer = [q for q in self.gold["queries"] if q.get("expected_no_answer")]
        self.assertGreaterEqual(len(no_answer), 15)
        self.assertGreaterEqual(len(self.gold["documents"]), 25)
        self.assertGreaterEqual(len(self.gold["queries"]), 70)
        self.assertTrue(all(q.get("challenge_type") for q in self.gold["queries"]))
        self.assertTrue(all(q.get("query", "").strip() for q in self.gold["queries"]))
        self.assertTrue(all(q.get("relevant_sources") is not None for q in self.gold["queries"]))
        self.assertTrue(all(q.get("challenge_type") == "hard_negative" for q in no_answer))
        self.assertGreaterEqual(counts.get("vocabulary_mismatch", 0), 8)
        self.assertGreaterEqual(counts.get("negation", 0), 8)
        self.assertGreaterEqual(counts.get("quantity", 0), 6)
        self.assertGreaterEqual(counts.get("deadline", 0), 6)


if __name__ == "__main__":
    unittest.main()
