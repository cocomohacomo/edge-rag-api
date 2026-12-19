import unittest

from benchmarks.benchmark_embedding_retrieval import run_benchmark


class TinyEncoder:
    def encode(self, texts, *, query=False):
        return [[1.0, 0.0] if ("期限" in text or "締切" in text) else [0.0, 1.0]
                for text in texts]


class EmbeddingBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.gold = {
            "description": "tiny benchmark fixture",
            "documents": [
                {"source": "deadline.md", "text": "申請期限は12月20日です。"},
                {"source": "meeting.md", "text": "会議の担当者は佐藤です。"},
            ],
            "queries": [
                {"id": "q1", "query": "申請の締切はいつですか", "relevant_sources": ["deadline.md"]},
                {"id": "q2", "query": "会議担当者を教えて", "relevant_sources": ["meeting.md"]},
            ],
        }

    def test_report_separates_first_query_warmup_and_steady_state(self):
        result = run_benchmark(
            self.gold, TinyEncoder(), repeats=2, top_k=2, warmup_passes=1
        )
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["warmup_passes"], 1)
        self.assertIn("first_query_after_index_ms", result)
        self.assertEqual(result["steady_state_latency_scope"],
                         "warm-up excluded; query encoding included")
        for mode in ("lexical", "embedding", "hybrid"):
            self.assertGreaterEqual(result["modes"][mode]["latency_p50_ms"], 0)
            self.assertEqual(result["modes"][mode]["query_count"], 4)

    def test_zero_warmup_is_supported(self):
        result = run_benchmark(
            self.gold, TinyEncoder(), repeats=1, top_k=2, warmup_passes=0
        )
        self.assertEqual(result["warmup_passes"], 0)

    def test_negative_warmup_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "warmup_passes"):
            run_benchmark(self.gold, TinyEncoder(), warmup_passes=-1)


if __name__ == "__main__":
    unittest.main()
