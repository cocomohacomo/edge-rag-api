import unittest

from benchmarks.benchmark_embedding_retrieval import _rank_metrics, run_benchmark


class TinyEncoder:
    def encode(self, texts, *, query=False):
        vectors = []
        for text in texts:
            value = text.lower()
            if any(token in value for token in ("gpu", "cpu", "推論")):
                vectors.append([1.0, 0.0, 0.0])
            elif any(token in value for token in ("期限", "締切", "申請")):
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


class EmbeddingBenchmarkTests(unittest.TestCase):
    def test_rank_metrics(self):
        metrics = _rank_metrics(["a.md", "b.md", "c.md"], {"b.md"})
        self.assertEqual(metrics["recall@1"], 0)
        self.assertEqual(metrics["recall@5"], 1)
        self.assertEqual(metrics["reciprocal_rank"], 0.5)

    def test_three_modes_return_comparable_metrics(self):
        gold = {
            "description": "unit test fixture",
            "documents": [
                {"source": "gpu.md", "text": "GPUを使わずCPUだけで推論する。"},
                {"source": "deadline.md", "text": "申請期限は12月20日まで。"},
                {"source": "other.md", "text": "会議の担当者は佐藤。"},
            ],
            "queries": [
                {"id": "gpu", "query": "GPU不要でCPUのみの推論", "relevant_sources": ["gpu.md"]},
                {"id": "deadline", "query": "申請の締切はいつか", "relevant_sources": ["deadline.md"]},
            ],
        }
        result = run_benchmark(gold, TinyEncoder(), repeats=1, top_k=3)
        self.assertEqual(set(result["modes"]), {"lexical", "embedding", "hybrid"})
        for mode in result["modes"].values():
            self.assertEqual(mode["query_count"], 2)
            self.assertIn("recall@5", mode)
            self.assertIn("latency_p95_ms", mode)
        self.assertEqual(result["indexed_chunks"], 3)


if __name__ == "__main__":
    unittest.main()
