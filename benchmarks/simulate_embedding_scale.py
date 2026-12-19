"""Synthetic scale simulation for the SQLite-backed embedding index.

This deliberately uses a deterministic synthetic encoder, not a trained model.
It validates algorithmic scaling, bounded batching, top-k behavior and retrieval
plumbing on GitHub-hosted runners. Its timings are NOT model or target-PC benchmarks.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import tempfile
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.core import Store, japanese_terms
from rag.embedding_retrieval import EmbeddingIndex, fuse_hybrid_results
from rag.retrieval_v2 import search_with_diagnostics


CATEGORIES = (
    ("gpu", "GPU CPU推論"),
    ("deadline", "申請期限 締切"),
    ("meeting", "会議担当者"),
    ("budget", "予算上限 金額"),
    ("offline", "オフライン ローカル"),
    ("security", "アクセス権限 セキュリティ"),
)
DIMENSIONS = 384


class SyntheticEncoder:
    """Category-coded 384D vectors; useful for plumbing, never semantic quality claims."""

    def __init__(self):
        self.max_batch = 0

    @staticmethod
    def _category(text: str) -> int:
        for index, (_, marker) in enumerate(CATEGORIES):
            if any(token in text for token in marker.split()):
                return index
        return len(CATEGORIES)

    def encode(self, texts, *, query: bool = False):
        self.max_batch = max(self.max_batch, len(texts))
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            vector[self._category(text)] = 1.0
            vectors.append(vector)
        return vectors


def _peak_rss_mb() -> float:
    # Linux GitHub-hosted runners report ru_maxrss in KiB.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)


def _seed_corpus(store: Store, count: int, batch_size: int = 1000) -> None:
    db = store.db
    for start in range(0, count, batch_size):
        documents = []
        chunks = []
        end = min(start + batch_size, count)
        for index in range(start, end):
            category_name, marker = CATEGORIES[index % len(CATEGORIES)]
            title = f"{category_name}-{index:06d}.txt"
            path = str((Path("/synthetic") / title).resolve())
            text = f"{marker}。これは大規模検索シミュレーション用の文書です。管理番号{index:06d}。"
            terms = " ".join(japanese_terms(text))
            documents.append((path, title, f"synthetic-{index:06d}"))
            chunks.append((0, text, terms))
        db.executemany(
            "INSERT INTO documents(path,title,sha256) VALUES(?,?,?)", documents
        )
        first_document_id = start + 1
        db.executemany(
            "INSERT INTO chunks(document_id,ordinal,content,terms) VALUES(?,?,?,?)",
            [
                (first_document_id + offset, ordinal, text, terms)
                for offset, (ordinal, text, terms) in enumerate(chunks)
            ],
        )
        db.commit()


def _run_size(count: int, *, query_count: int, batch_size: int) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"edge-rag-scale-{count}-") as temp:
        store = Store(Path(temp) / "scale.sqlite3")
        try:
            seed_started = time.perf_counter()
            _seed_corpus(store, count)
            seed_ms = round((time.perf_counter() - seed_started) * 1000, 2)

            encoder = SyntheticEncoder()
            index = EmbeddingIndex(store.db, encoder, batch_size=batch_size, use_numpy=True)
            python_index = EmbeddingIndex(store.db, encoder, batch_size=batch_size, use_numpy=False)
            build_started = time.perf_counter()
            indexed = index.rebuild()
            build_ms = round((time.perf_counter() - build_started) * 1000, 2)

            queries = [
                {"query": marker, "expected": name}
                for name, marker in CATEGORIES[:query_count]
            ]
            lexical_ms, semantic_ms, python_semantic_ms, hybrid_ms, hybrid_end_to_end_ms = [], [], [], [], []
            exact_top1 = {"lexical": 0, "embedding": 0, "hybrid": 0}
            topk_checks = 0
            candidate_sizes = (10, 25, 50, 100)
            candidate_trials = {
                size: {"latencies_ms": [], "semantic_top7_overlap": [], "candidate_counts": []}
                for size in candidate_sizes
            }
            for case in queries:
                # This timer measures the actual hybrid request path only:
                # lexical retrieval + NumPy semantic retrieval + RRF.
                hybrid_started = time.perf_counter()
                started = time.perf_counter()
                lexical, _ = search_with_diagnostics(store, case["query"], 10)
                lexical_ms.append((time.perf_counter() - started) * 1000)

                started = time.perf_counter()
                semantic = index.search(case["query"], 7)
                semantic_ms.append((time.perf_counter() - started) * 1000)

                # Compare lexical prefilter sizes against exhaustive semantic top-7.
                # This is intentionally a diagnostic only: synthetic lexical and
                # embedding signals are correlated by construction.
                exhaustive_ids = {row["id"] for row in semantic}
                for candidate_size, trial in candidate_trials.items():
                    candidate_lexical, _ = search_with_diagnostics(
                        store, case["query"], candidate_size, include_ids=True
                    )
                    candidate_ids = [row["id"] for row in candidate_lexical]
                    started = time.perf_counter()
                    candidate_hits = index.search(
                        case["query"], 7, candidate_ids=candidate_ids
                    )
                    trial["latencies_ms"].append((time.perf_counter() - started) * 1000)
                    candidate_hit_ids = {row["id"] for row in candidate_hits}
                    trial["semantic_top7_overlap"].append(
                        len(exhaustive_ids & candidate_hit_ids) / max(len(exhaustive_ids), 1)
                    )
                    trial["candidate_counts"].append(len(candidate_ids))

                started = time.perf_counter()
                hybrid = fuse_hybrid_results(lexical, semantic, 10)
                hybrid_ms.append((time.perf_counter() - started) * 1000)
                hybrid_end_to_end_ms.append((time.perf_counter() - hybrid_started) * 1000)

                # The fallback parity scan is deliberately outside the hybrid
                # timer so comparison overhead cannot inflate end-to-end latency.
                started = time.perf_counter()
                python_semantic = python_index.search(case["query"], 7)
                python_semantic_ms.append((time.perf_counter() - started) * 1000)
                if [row["id"] for row in semantic] != [row["id"] for row in python_semantic]:
                    raise AssertionError("NumPy and Python search paths returned different rankings")

                for mode, rows in (("lexical", lexical), ("embedding", semantic), ("hybrid", hybrid)):
                    if rows and rows[0]["source"].startswith(case["expected"] + "-"):
                        exact_top1[mode] += 1
                topk_checks += int(len(semantic) <= 7)

            def stats(values):
                ordered = sorted(values)
                p95_index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * 0.95 + 0.999)))
                return {
                    "p50_ms": round(statistics.median(ordered), 3),
                    "p95_ms": round(ordered[p95_index], 3),
                }

            return {
                "document_count": count,
                "chunk_count": indexed,
                "seed_sqlite_ms": seed_ms,
                "embedding_index_build_ms": build_ms,
                "index_build_chunks_per_second": round(indexed / max(build_ms / 1000, 1e-9), 1),
                "encoder_max_batch_observed": encoder.max_batch,
                "configured_batch_size": batch_size,
                "peak_process_rss_mb": _peak_rss_mb(),
                "queries": len(queries),
                "top1_correct": exact_top1,
                "top1_accuracy": {
                    key: round(value / len(queries), 4) for key, value in exact_top1.items()
                },
                "topk_limit_checks_passed": topk_checks == len(queries),
                "candidate_prefilter_diagnostics": {
                    str(size): {
                        "semantic_top7_overlap_mean": round(
                            statistics.mean(trial["semantic_top7_overlap"]), 4
                        ),
                        "semantic_top7_overlap_min": round(
                            min(trial["semantic_top7_overlap"]), 4
                        ),
                        "candidate_count_mean": round(
                            statistics.mean(trial["candidate_counts"]), 1
                        ),
                        "embedding_search_latency": stats(trial["latencies_ms"]),
                    }
                    for size, trial in candidate_trials.items()
                },
                "latency": {
                    "lexical": stats(lexical_ms),
                    "embedding_numpy": stats(semantic_ms),
                    "embedding_python": stats(python_semantic_ms),
                    "numpy_speedup_vs_python": round(
                        statistics.median(python_semantic_ms) /
                        max(statistics.median(semantic_ms), 1e-9), 3
                    ),
                    "hybrid_end_to_end_numpy": stats(hybrid_end_to_end_ms),
                    "rrf_fusion_only": stats(hybrid_ms),
                },
                "limitations": [
                    "Synthetic category encoder is not a trained embedding model.",
                    "Each query performs one full-index scan per implementation (NumPy and Python) for direct comparison; only the NumPy scan is included in hybrid end-to-end latency.",
                    "Category-coded vectors do not measure Japanese semantic retrieval quality.",
                    "GitHub-hosted runner timings are not representative of the target i5 laptop.",
                    "Peak RSS is process high-water mark and can include earlier test phases.",
                ],
            }
        finally:
            store.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[10000, 100000])
    parser.add_argument("--queries", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="embedding-scale-simulation.json")
    args = parser.parse_args()
    if any(size <= 0 for size in args.sizes):
        parser.error("all sizes must be positive")
    if not 1 <= args.queries <= len(CATEGORIES):
        parser.error(f"--queries must be between 1 and {len(CATEGORIES)}")

    result = {
        "schema_version": 1,
        "simulation": "synthetic_sqlite_embedding_scale",
        "runner": "GitHub-hosted Ubuntu",
        "vector_dimensions": DIMENSIONS,
        "sizes": [
            _run_size(size, query_count=args.queries, batch_size=args.batch_size)
            for size in args.sizes
        ],
        "overall_limitations": [
            "This is an algorithmic/load simulation, not a real ONNX model benchmark.",
            "Do not compare its latency directly with the target Windows/i5 device.",
            "Real-model quality, pooling compatibility, and CPU thread scaling remain unverified.",
        ],
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
