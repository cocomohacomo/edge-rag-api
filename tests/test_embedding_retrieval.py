import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from rag.core import Store
from rag.embedding_retrieval import EmbeddingIndex, fuse_hybrid_results


class FakeEncoder:
    def encode(self, texts, *, query=False):
        vectors = []
        for text in texts:
            value = text.lower()
            if "期限" in value or "deadline" in value:
                vectors.append([1.0, 0.0, 0.0])
            elif "会議" in value:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


class EmbeddingRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "rag.db")
        for name, content in [
            ("deadline.md", "申請期限は12月20日までです。"),
            ("meeting.md", "会議の担当者は佐藤です。"),
        ]:
            self.store.add_document(Path(self.tmp.name) / name, content)
        self.index = EmbeddingIndex(self.store.db, FakeEncoder())

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_sync_and_semantic_search(self):
        self.assertEqual(self.index.sync_missing(), 2)
        hits = self.index.search("申請の締切 deadline", 2)
        self.assertEqual(hits[0]["source"], "deadline.md")
        self.assertGreaterEqual(hits[0]["embedding_score"], 0.99)

    def test_sync_is_idempotent(self):
        self.index.sync_missing()
        self.assertEqual(self.index.sync_missing(), 0)


    def test_sync_reindexes_changed_chunk_content(self):
        self.index.sync_missing()
        chunk_id = self.store.db.execute(
            "SELECT id FROM chunks ORDER BY id LIMIT 1"
        ).fetchone()[0]
        self.store.db.execute(
            "UPDATE chunks SET content=? WHERE id=?",
            ("申請期限は12月31日までです。", chunk_id),
        )
        self.store.db.commit()
        self.assertEqual(self.index.sync_missing(), 1)
        self.assertEqual(self.index.sync_missing(), 0)
        stored_hash = self.store.db.execute(
            "SELECT content_hash FROM chunk_embeddings WHERE chunk_id=?",
            (chunk_id,),
        ).fetchone()[0]
        self.assertEqual(
            stored_hash,
            self.index._content_hash("申請期限は12月31日までです。"),
        )


    def test_sync_prunes_orphaned_vectors(self):
        self.index.sync_missing()
        chunk_id = self.store.db.execute(
            "SELECT id FROM chunks ORDER BY id LIMIT 1"
        ).fetchone()[0]
        self.store.db.execute("DELETE FROM chunks WHERE id=?", (chunk_id,))
        self.store.db.commit()
        self.assertEqual(self.index.sync_missing(), 0)
        remaining = self.store.db.execute(
            "SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_id=?",
            (chunk_id,),
        ).fetchone()[0]
        self.assertEqual(remaining, 0)

    def test_rebuild_replaces_index(self):
        self.index.sync_missing()
        self.assertEqual(self.index.rebuild(), 2)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0], 2)

    def test_search_keeps_only_requested_top_k_and_stable_ties(self):
        for index in range(12):
            name = f"tie-{index:02d}.md"
            self.store.add_document(Path(self.tmp.name) / name, "本文は同じ内容です。")
        self.index.rebuild()
        hits = self.index.search("未知の質問", 5)
        self.assertEqual(len(hits), 5)
        self.assertEqual(
            [row["source"] for row in hits],
            ["tie-00.md", "tie-01.md", "tie-02.md", "tie-03.md", "tie-04.md"],
        )
        self.assertEqual(self.index.search("未知の質問", 0), [])

    def test_min_similarity_filters_low_score_results_and_default_is_unchanged(self):
        self.index.rebuild()
        exhaustive = self.index.search("申請期限", 5)
        self.assertEqual(len(exhaustive), 2)
        filtered = self.index.search("申請期限", 5, min_similarity=0.5)
        self.assertEqual([row["source"] for row in filtered], ["deadline.md"])
        self.assertEqual([row["source"] for row in self.index.search("申請期限", 5, min_similarity=1.0)], ["deadline.md"])
        self.assertEqual(self.index.search("申請期限", 5, min_similarity=-1.0), exhaustive)

    def test_min_similarity_validation_rejects_invalid_values(self):
        self.index.rebuild()
        for value in (float("nan"), float("inf"), -1.01, 1.01):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "min_similarity"):
                    self.index.search("申請期限", 5, min_similarity=value)

    def test_min_similarity_numpy_and_python_paths_match(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is optional")
        self.index.rebuild()
        numpy_hits = EmbeddingIndex(
            self.store.db, FakeEncoder(), use_numpy=True
        ).search("申請期限", 5, min_similarity=0.5)
        python_hits = EmbeddingIndex(
            self.store.db, FakeEncoder(), use_numpy=False
        ).search("申請期限", 5, min_similarity=0.5)
        self.assertEqual(
            [row["id"] for row in numpy_hits],
            [row["id"] for row in python_hits],
        )

    def test_candidate_restricted_search_matches_exhaustive_with_full_candidate_set(self):
        self.index.rebuild()
        exhaustive = self.index.search("申請期限", 5)
        candidate_ids = [row["id"] for row in exhaustive]
        restricted = self.index.search("申請期限", 5, candidate_ids=candidate_ids)
        self.assertEqual(
            [row["id"] for row in exhaustive],
            [row["id"] for row in restricted],
        )

    def test_candidate_restricted_search_is_empty_for_no_candidates(self):
        self.index.rebuild()
        self.assertEqual(self.index.search("申請期限", 5, candidate_ids=[]), [])

    def test_empty_candidate_set_skips_query_encoding(self):
        class CountingEncoder:
            def __init__(self):
                self.query_calls = 0

            def encode(self, texts, *, query=False):
                if query:
                    self.query_calls += 1
                return [[1.0, 0.0] for _ in texts]

        encoder = CountingEncoder()
        index = EmbeddingIndex(self.store.db, encoder)
        self.assertEqual(index.search("申請期限", 5, candidate_ids=[]), [])
        self.assertEqual(encoder.query_calls, 0)

    def test_oversized_candidate_set_rejected_before_query_encoding(self):
        class CountingEncoder:
            def __init__(self):
                self.query_calls = 0

            def encode(self, texts, *, query=False):
                if query:
                    self.query_calls += 1
                return [[1.0, 0.0] for _ in texts]

        encoder = CountingEncoder()
        index = EmbeddingIndex(self.store.db, encoder)
        with self.assertRaisesRegex(ValueError, "limited to 900"):
            index.search("申請期限", 5, candidate_ids=range(901))
        self.assertEqual(encoder.query_calls, 0)

    def test_candidate_restricted_search_rejects_oversized_candidate_set(self):
        self.index.rebuild()
        with self.assertRaisesRegex(ValueError, "limited to 900"):
            self.index.search("申請期限", 5, candidate_ids=range(901))

    def test_search_skips_zero_vector_without_renormalizing(self):
        self.index.rebuild()
        chunk_id = self.store.db.execute(
            "SELECT id FROM chunks WHERE content LIKE '%期限%'"
        ).fetchone()[0]
        self.store.db.execute(
            "UPDATE chunk_embeddings SET vector=? WHERE chunk_id=?",
            (struct.pack("<3f", 0.0, 0.0, 0.0), chunk_id),
        )
        self.store.db.commit()
        hits = self.index.search("申請期限", 5)
        self.assertTrue(all(row["source"] != "deadline.md" for row in hits))

    def test_numpy_and_python_search_paths_agree_when_numpy_available(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is optional")
        self.index.rebuild()
        numpy_hits = EmbeddingIndex(
            self.store.db, FakeEncoder(), use_numpy=True
        ).search("申請期限", 5)
        python_hits = EmbeddingIndex(
            self.store.db, FakeEncoder(), use_numpy=False
        ).search("申請期限", 5)
        self.assertEqual(
            [row["id"] for row in numpy_hits],
            [row["id"] for row in python_hits],
        )
        for numpy_row, python_row in zip(numpy_hits, python_hits):
            self.assertAlmostEqual(
                numpy_row["embedding_score"], python_row["embedding_score"], places=6
            )

    def test_search_rejects_non_finite_stored_vector(self):
        self.index.rebuild()
        chunk_id = self.store.db.execute(
            "SELECT id FROM chunks WHERE content LIKE '%期限%'"
        ).fetchone()[0]
        self.store.db.execute(
            "UPDATE chunk_embeddings SET vector=? WHERE chunk_id=?",
            (struct.pack("<3f", float("nan"), 0.0, 0.0), chunk_id),
        )
        self.store.db.commit()
        with self.assertRaisesRegex(RuntimeError, "Non-finite stored embedding"):
            self.index.search("申請期限", 5)

    def test_encoder_batch_cardinality_mismatch_fails_closed(self):
        class ShortEncoder:
            def encode(self, texts, *, query=False):
                return []

        broken = EmbeddingIndex(self.store.db, ShortEncoder())
        with self.assertRaisesRegex(RuntimeError, "returned 0 vectors"):
            broken.sync_missing()

    def test_rebuild_and_sync_respect_configured_batch_bound(self):
        class TrackingEncoder(FakeEncoder):
            def __init__(self):
                self.max_batch = 0

            def encode(self, texts, *, query=False):
                self.max_batch = max(self.max_batch, len(texts))
                return super().encode(texts, query=query)

        for index in range(10):
            self.store.add_document(
                Path(self.tmp.name) / f"batch-{index:02d}.md",
                f"文書番号{index}の本文です。",
            )
        encoder = TrackingEncoder()
        bounded = EmbeddingIndex(self.store.db, encoder, batch_size=3)
        self.assertEqual(bounded.rebuild(), 12)
        self.assertLessEqual(encoder.max_batch, 3)
        self.assertEqual(bounded.sync_missing(), 0)

    def test_sync_failure_rolls_back_partial_index_changes(self):
        self.index.sync_missing()
        chunk_id = self.store.db.execute(
            "SELECT id FROM chunks ORDER BY id LIMIT 1"
        ).fetchone()[0]
        old_hash = self.store.db.execute(
            "SELECT content_hash FROM chunk_embeddings WHERE chunk_id=?",
            (chunk_id,),
        ).fetchone()[0]
        self.store.db.execute(
            "UPDATE chunks SET content=? WHERE id=?",
            ("変更された申請期限は1月1日です。", chunk_id),
        )
        self.store.db.commit()

        class ShortEncoder:
            def encode(self, texts, *, query=False):
                return []

        broken = EmbeddingIndex(self.store.db, ShortEncoder())
        with self.assertRaisesRegex(RuntimeError, "returned 0 vectors"):
            broken.sync_missing()
        current_hash = self.store.db.execute(
            "SELECT content_hash FROM chunk_embeddings WHERE chunk_id=?",
            (chunk_id,),
        ).fetchone()[0]
        self.assertEqual(current_hash, old_hash)

    def test_hybrid_fusion_keeps_both_channels(self):
        lexical = [{"path": "a.md", "source": "a.md", "text": "same", "score": 0.7}]
        semantic = [{"path": "b.md", "source": "b.md", "text": "meaning", "embedding_score": 0.9}]
        rows = fuse_hybrid_results(lexical, semantic, 5)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["retrieval_channels"], ["lexical"])
        self.assertEqual(rows[1]["retrieval_channels"], ["semantic"])
        self.assertGreater(rows[1]["score"], 0.0)
        self.assertEqual(rows[1]["score_basis"], "embedding_cosine_mapped")


if __name__ == "__main__":
    unittest.main()
