"""Compare lexical, embedding-only and hybrid retrieval on a fixed Japanese Gold set.

The harness measures retrieval ranking only. It does not claim semantic answer correctness;
negation, conditions, quantities and deadlines remain covered by the separate semantic Gold
validator. Real-model runs require locally supplied ONNX/tokenizer files.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.core import Store
from rag.retrieval_v2 import search_with_diagnostics
from rag.embedding_retrieval import EmbeddingIndex, E5SmallOnnxEncoder, fuse_hybrid_results


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * max(0.0, min(1.0, percentile))
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    value = ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
    return round(value, 3)


def _rank_metrics(ranked_sources: list[str], relevant: set[str], ks=(1, 5, 10)) -> dict:
    first = next((i for i, source in enumerate(ranked_sources, 1) if source in relevant), None)
    return {
        **{f"recall@{k}": int(any(source in relevant for source in ranked_sources[:k])) for k in ks},
        "reciprocal_rank": 0.0 if first is None else round(1.0 / first, 6),
        "relevant_rank": first,
    }


def _rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except ImportError:
        return None


def run_benchmark(gold: dict, encoder: Any, *, repeats: int = 3, top_k: int = 10) -> dict:
    if not gold.get("documents") or not gold.get("queries"):
        raise ValueError("Gold set must contain non-empty documents and queries")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    with tempfile.TemporaryDirectory(prefix="edge-rag-embedding-bench-") as temp:
        store = Store(Path(temp) / "benchmark.sqlite3")
        try:
            for document in gold["documents"]:
                store.add_document(Path(temp) / document["source"], document["text"])
            index = EmbeddingIndex(store.db, encoder)
            build_started = time.perf_counter()
            indexed_chunks = index.rebuild()
            index_build_ms = round((time.perf_counter() - build_started) * 1000, 3)
            rss_mb_after_index = _rss_mb()

            modes: dict[str, dict] = {
                name: {"latencies_ms": [], "cases": [], "recall": {k: [] for k in (1, 5, 10)},
                       "mrr": []}
                for name in ("lexical", "embedding", "hybrid")
            }
            for query_case in gold["queries"]:
                query = query_case["query"]
                relevant = set(query_case["relevant_sources"])
                for _ in range(repeats):
                    hybrid_started = time.perf_counter()
                    started = time.perf_counter()
                    lexical, _ = search_with_diagnostics(store, query, max(top_k, 10))
                    modes["lexical"]["latencies_ms"].append((time.perf_counter() - started) * 1000)

                    started = time.perf_counter()
                    semantic = index.search(query, max(top_k * 4, 20))
                    modes["embedding"]["latencies_ms"].append((time.perf_counter() - started) * 1000)

                    hybrid = fuse_hybrid_results(lexical, semantic, max(top_k, 10))
                    modes["hybrid"]["latencies_ms"].append((time.perf_counter() - hybrid_started) * 1000)

                    ranked = {
                        "lexical": [row["source"] for row in lexical],
                        "embedding": [row["source"] for row in semantic],
                        "hybrid": [row["source"] for row in hybrid],
                    }
                    for mode, sources in ranked.items():
                        metrics = _rank_metrics(sources, relevant)
                        modes[mode]["cases"].append({
                            "query_id": query_case["id"], "metrics": metrics,
                            "top_sources": sources[:top_k],
                        })
                        for k in (1, 5, 10):
                            modes[mode]["recall"][k].append(metrics[f"recall@{k}"])
                        modes[mode]["mrr"].append(metrics["reciprocal_rank"])

            summary = {}
            for mode, values in modes.items():
                latencies = values["latencies_ms"]
                query_count = len(gold["queries"]) * repeats
                summary[mode] = {
                    "query_count": query_count,
                    "recall@1": round(statistics.mean(values["recall"][1]), 4),
                    "recall@5": round(statistics.mean(values["recall"][5]), 4),
                    "recall@10": round(statistics.mean(values["recall"][10]), 4),
                    "mrr": round(statistics.mean(values["mrr"]), 4),
                    "latency_p50_ms": _percentile(latencies, 0.50),
                    "latency_p95_ms": _percentile(latencies, 0.95),
                    "cases": values["cases"],
                }
            return {
                "schema_version": 1,
                "dataset_description": gold.get("description", ""),
                "document_count": len(gold["documents"]),
                "query_count": len(gold["queries"]),
                "repeats": repeats,
                "indexed_chunks": indexed_chunks,
                "index_build_ms": index_build_ms,
                "rss_mb_after_index": rss_mb_after_index,
                "rss_mb_after_queries": _rss_mb(),
                "modes": summary,
                "limitations": [
                    "Small curated Gold set; not representative of production distribution.",
                    "Embedding-only timing includes query encoding and a bounded-memory SQLite vector scan.",
                    "Hybrid timing includes lexical retrieval, semantic retrieval, and rank fusion; it is not fusion-only.",
                    "Model load time must be measured by the CLI wrapper and is reported separately.",
                    "Recall measures source retrieval, not factual answer correctness.",
                    "Semantic constraint Gold evaluation remains a separate mandatory quality gate."
                ],
            }
        finally:
            store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-way Japanese RAG retrieval benchmark")
    parser.add_argument("--gold", default="benchmarks/embedding_retrieval_gold.json")
    parser.add_argument("--model-dir", default="models/embedding/multilingual-e5-small")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="embedding-retrieval-benchmark.json")
    args = parser.parse_args()

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    load_started = time.perf_counter()
    encoder = E5SmallOnnxEncoder(Path(args.model_dir), threads=args.threads)
    model_load_ms = round((time.perf_counter() - load_started) * 1000, 3)
    result = run_benchmark(gold, encoder, repeats=args.repeats, top_k=args.top_k)
    result["model"] = "multilingual-e5-small"
    result["threads"] = args.threads
    result["model_load_ms"] = model_load_ms
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
