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
                {"id": "q1", "query": "申請の締切はいつですか", "relevant_sources": ["deadline.md"], "challenge_type": "deadline"},
                {"id": "q2", "query": "会議担当者を教えて", "relevant_sources": ["meeting.md"], "challenge_type": "hard_negative"},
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

    def test_candidate_diagnostics_report_end_to_end_latency_and_recall(self):
        result = run_benchmark(
            self.gold, TinyEncoder(), repeats=1, top_k=2, warmup_passes=0
        )
        diagnostics = result["candidate_prefilter_diagnostics"]
        self.assertEqual(set(diagnostics), {"1", "2", "5", "10", "25", "50", "100"})
        one = diagnostics["1"]
        self.assertEqual(one["query_count"], 2)
        self.assertIn("end_to_end_latency_p95_ms", one)
        self.assertIn("embedding_latency_p95_ms", one)
        self.assertIn("semantic_gold_recall@5", one)
        self.assertIn("hybrid_gold_mrr", one)
        self.assertLessEqual(one["candidate_count_max"], 1)
        self.assertEqual(one["candidate_filter_effective_query_count"], 2)
        # Candidate counts are determined by lexical matches, not by the cap.
        # Even a cap larger than the corpus may return fewer than all indexed rows.
        self.assertLessEqual(diagnostics["10"]["candidate_count_max"], 2)
        self.assertLessEqual(diagnostics["10"]["candidate_filter_effective_query_count"], 2)
        self.assertEqual(len(one["cases"]), 2)
        self.assertIn("query_id", one["cases"][0])
        self.assertIn("semantic_topk_overlap", one["cases"][0])
        self.assertIn("hybrid_gold", one["cases"][0])
        self.assertIn("challenge_type", one["cases"][0])
        self.assertIn("challenge_breakdown", one)
        self.assertEqual(one["challenge_breakdown"]["deadline"]["query_count"], 1)
        self.assertEqual(one["challenge_breakdown"]["hard_negative"]["query_count"], 1)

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
