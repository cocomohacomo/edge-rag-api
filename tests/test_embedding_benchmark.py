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
                {"id": "q2", "query": "会議担当者を教えて", "relevant_sources": ["meeting.md"], "challenge_type": "entity_lookup"},
                {"id": "q3", "query": "存在しない管理番号の受付窓口はどこですか", "relevant_sources": [], "challenge_type": "hard_negative", "expected_no_answer": True},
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
            self.assertEqual(result["modes"][mode]["query_count"], 6)
            self.assertEqual(result["modes"][mode]["no_answer_query_count"], 2)
            self.assertIn("no_answer_retrieval_false_positive_rate", result["modes"][mode])
            self.assertEqual(result["modes"][mode]["answerable_query_count"], 2)
            self.assertEqual(result["modes"][mode]["answerable_sample_count"], 4)
            self.assertIn("answerable_recall@5", result["modes"][mode])
            self.assertIn("challenge_breakdown", result["modes"][mode])
            self.assertEqual(result["modes"][mode]["challenge_breakdown"]["hard_negative"]["no_answer_query_count"], 2)
            self.assertIsNone(result["modes"][mode]["challenge_breakdown"]["hard_negative"]["answerable_recall@5"])

    def test_candidate_diagnostics_report_end_to_end_latency_and_recall(self):
        result = run_benchmark(
            self.gold, TinyEncoder(), repeats=1, top_k=2, warmup_passes=0
        )
        diagnostics = result["candidate_prefilter_diagnostics"]
        self.assertEqual(set(diagnostics), {"1", "2", "5", "10", "25", "50", "100"})
        one = diagnostics["1"]
        self.assertEqual(one["query_count"], 3)
        self.assertIn("end_to_end_latency_p95_ms", one)
        self.assertIn("embedding_latency_p95_ms", one)
        self.assertIn("semantic_gold_recall@5", one)
        self.assertIn("hybrid_gold_mrr", one)
        self.assertLessEqual(one["candidate_count_max"], 1)
        self.assertEqual(one["candidate_filter_effective_query_count"], 3)
        # Candidate counts are determined by lexical matches, not by the cap.
        # Even a cap larger than the corpus may return fewer than all indexed rows.
        self.assertLessEqual(diagnostics["10"]["candidate_count_max"], 2)
        self.assertLessEqual(diagnostics["10"]["candidate_filter_effective_query_count"], 3)
        self.assertEqual(len(one["cases"]), 3)
        self.assertIn("query_id", one["cases"][0])
        self.assertIn("semantic_topk_overlap", one["cases"][0])
        self.assertIn("hybrid_gold", one["cases"][0])
        self.assertIn("challenge_type", one["cases"][0])
        self.assertIn("challenge_breakdown", one)
        self.assertEqual(one["challenge_breakdown"]["deadline"]["query_count"], 1)
        self.assertEqual(one["challenge_breakdown"]["entity_lookup"]["query_count"], 1)
        self.assertEqual(one["challenge_breakdown"]["hard_negative"]["query_count"], 1)
        self.assertEqual(one["no_answer_query_count"], 1)
        self.assertEqual(one["no_answer_retrieval_false_positive_rate"], 1.0)
        self.assertEqual(one["answerable_query_count"], 2)
        self.assertIn("answerable_semantic_gold_recall@5", one)
        self.assertIn("answerable_hybrid_gold_recall@5", one)
        self.assertEqual(one["challenge_breakdown"]["hard_negative"]["answerable_query_count"], 0)
        self.assertIsNone(one["challenge_breakdown"]["hard_negative"]["semantic_gold_recall@5"])
        threshold_diagnostics = result["similarity_threshold_diagnostics"]
        self.assertEqual(set(threshold_diagnostics), {"0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8"})
        self.assertEqual(threshold_diagnostics["0.2"]["query_count"], 3)
        self.assertEqual(threshold_diagnostics["0.2"]["no_answer_query_count"], 1)
        self.assertEqual(threshold_diagnostics["0.2"]["no_answer_retrieval_false_positive_rate"], 1.0)
        self.assertEqual(threshold_diagnostics["0.2"]["answerable_query_count"], 2)
        self.assertIn("answerable_gold_recall@5", threshold_diagnostics["0.2"])
        self.assertEqual(len(threshold_diagnostics["0.2"]["cases"]), 3)
        self.assertEqual(result["modes"]["embedding"]["challenge_breakdown"]["deadline"]["answerable_query_count"], 1)
        self.assertTrue(one["cases"][2]["expected_no_answer"])
        self.assertTrue(one["cases"][2]["retrieval_false_positive"])


    def test_expanded_gold_emits_answerable_and_challenge_strata(self):
        import json
        from pathlib import Path

        gold_path = Path(__file__).resolve().parents[1] / "benchmarks" / "embedding_retrieval_gold.json"
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        result = run_benchmark(
            gold, TinyEncoder(), repeats=1, top_k=5, warmup_passes=0
        )
        self.assertEqual(result["query_count"], 76)
        for mode in ("lexical", "embedding", "hybrid"):
            metrics = result["modes"][mode]
            self.assertEqual(metrics["answerable_query_count"], 58)
            self.assertEqual(metrics["answerable_sample_count"], 58)
            self.assertEqual(metrics["no_answer_query_count"], 18)
            self.assertEqual(set(metrics["challenge_breakdown"]), {
                "paraphrase", "vocabulary_mismatch", "negation", "condition",
                "quantity", "deadline", "entity_lookup", "hard_negative",
            })
            self.assertEqual(
                metrics["challenge_breakdown"]["hard_negative"]["no_answer_query_count"], 18
            )
            self.assertIsNone(
                metrics["challenge_breakdown"]["hard_negative"]["answerable_recall@5"]
            )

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
