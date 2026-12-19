"""Compare lexical, embedding-only and hybrid retrieval on a fixed Japanese Gold set.

The harness measures retrieval ranking, not semantic answer correctness. It separates
model load, index build, first post-index query, warm-up, and steady-state latency.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import statistics
import sqlite3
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
    return round(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction, 3)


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


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment(encoder: Any) -> dict:
    runtime_info = getattr(encoder, "runtime_info", None)
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "packages": {
            "numpy": _package_version("numpy"),
            "onnxruntime": _package_version("onnxruntime"),
            "tokenizers": _package_version("tokenizers"),
            "psutil": _package_version("psutil"),
        },
        "encoder_class": type(encoder).__name__,
        "encoder_runtime": runtime_info() if callable(runtime_info) else None,
    }


def _retrieve(store: Store, index: EmbeddingIndex, query: str, top_k: int) -> tuple[list, list, list]:
    lexical, _ = search_with_diagnostics(store, query, max(top_k, 10))
    semantic = index.search(query, max(top_k * 4, 20))
    hybrid = fuse_hybrid_results(lexical, semantic, max(top_k, 10))
    return lexical, semantic, hybrid


def run_benchmark(
    gold: dict,
    encoder: Any,
    *,
    repeats: int = 3,
    top_k: int = 10,
    warmup_passes: int = 1,
) -> dict:
    if not gold.get("documents") or not gold.get("queries"):
        raise ValueError("Gold set must contain non-empty documents and queries")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if warmup_passes < 0:
        raise ValueError("warmup_passes must be >= 0")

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

            # Measure one real request before warm-up. Keep it separate from steady-state
            # percentiles so the report exposes first-use cost instead of hiding it.
            first_query = gold["queries"][0]["query"]
            first_hybrid_started = time.perf_counter()
            first_started = time.perf_counter()
            first_lexical, _ = search_with_diagnostics(store, first_query, max(top_k, 10))
            first_lexical_ms = (time.perf_counter() - first_started) * 1000
            first_started = time.perf_counter()
            first_semantic = index.search(first_query, max(top_k * 4, 20))
            first_embedding_ms = (time.perf_counter() - first_started) * 1000
            fuse_hybrid_results(first_lexical, first_semantic, max(top_k, 10))
            first_hybrid_ms = (time.perf_counter() - first_hybrid_started) * 1000

            # Warm every query once (or more) before collecting steady-state samples.
            for _ in range(warmup_passes):
                for query_case in gold["queries"]:
                    _retrieve(store, index, query_case["query"], top_k)

            modes: dict[str, dict] = {
                name: {
                    "latencies_ms": [],
                    "cases": [],
                    "recall": {k: [] for k in (1, 5, 10)},
                    "mrr": [],
                    "no_answer_false_positives": [],
                    "answerable_recall": {k: [] for k in (1, 5, 10)},
                    "answerable_mrr": [],
                    "answerable_query_ids": set(),
                    "challenge_groups": {},
                }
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
                        expected_no_answer = bool(query_case.get("expected_no_answer", False))
                        if expected_no_answer:
                            modes[mode]["no_answer_false_positives"].append(int(bool(sources)))
                        else:
                            modes[mode]["answerable_query_ids"].add(query_case["id"])
                            for k in (1, 5, 10):
                                modes[mode]["answerable_recall"][k].append(metrics[f"recall@{k}"])
                            modes[mode]["answerable_mrr"].append(metrics["reciprocal_rank"])
                        challenge_type = query_case.get("challenge_type", "unspecified")
                        group = modes[mode]["challenge_groups"].setdefault(challenge_type, {
                            "query_ids": set(),
                            "answerable_query_ids": set(),
                            "answerable_recall@5": [],
                            "answerable_recall@10": [],
                            "answerable_mrr": [],
                            "no_answer_false_positives": [],
                        })
                        group["query_ids"].add(query_case["id"])
                        if expected_no_answer:
                            group["no_answer_false_positives"].append(int(bool(sources)))
                        else:
                            group["answerable_query_ids"].add(query_case["id"])
                            group["answerable_recall@5"].append(metrics["recall@5"])
                            group["answerable_recall@10"].append(metrics["recall@10"])
                            group["answerable_mrr"].append(metrics["reciprocal_rank"])
                        modes[mode]["cases"].append({
                            "query_id": query_case["id"],
                            "metrics": metrics,
                            "top_sources": sources[:top_k],
                        })
                        for k in (1, 5, 10):
                            modes[mode]["recall"][k].append(metrics[f"recall@{k}"])
                        modes[mode]["mrr"].append(metrics["reciprocal_rank"])

            # Threshold sweep is evaluated from the exhaustive top-k ranking so
            # each threshold compares the same encoded query and score ordering.
            similarity_thresholds = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
            threshold_diagnostics = {
                str(threshold): {
                    "query_count": 0,
                    "result_counts": [],
                    "gold_metrics": [],
                    "answerable_gold_metrics": [],
                    "no_answer_false_positives": [],
                    "cases": [],
                }
                for threshold in similarity_thresholds
            }
            candidate_sizes = (1, 2, 5, 10, 25, 50, 100)
            candidate_diagnostics = {
                str(candidate_size): {
                    "embedding_latencies_ms": [],
                    "end_to_end_latencies_ms": [],
                    "semantic_topk_overlap": [],
                    "semantic_gold_metrics": [],
                    "hybrid_gold_metrics": [],
                    "answerable_semantic_gold_metrics": [],
                    "answerable_hybrid_gold_metrics": [],
                    "answerable_lexical_candidate_gold_coverage": [],
                    "answerable_query_count": 0,
                    "lexical_candidate_gold_coverage": [],
                    "candidate_counts": [],
                    "cases": [],
                    "challenge_groups": {},
                    "no_answer_false_positives": [],
                    "no_answer_query_count": 0,
                }
                for candidate_size in candidate_sizes
            }
            for query_case in gold["queries"]:
                query = query_case["query"]
                relevant = set(query_case["relevant_sources"])
                exhaustive = index.search(query, max(top_k * 4, 20))
                exhaustive_ids = {row["id"] for row in exhaustive}
                for threshold, threshold_metrics in threshold_diagnostics.items():
                    threshold_value = float(threshold)
                    accepted = [
                        row for row in exhaustive
                        if float(row["embedding_score"]) >= threshold_value
                    ]
                    sources = [row["source"] for row in accepted]
                    gold_metrics = _rank_metrics(sources, relevant)
                    threshold_metrics["query_count"] += 1
                    threshold_metrics["result_counts"].append(len(accepted))
                    threshold_metrics["gold_metrics"].append(gold_metrics)
                    expected_no_answer = bool(query_case.get("expected_no_answer", False))
                    if expected_no_answer:
                        threshold_metrics["no_answer_false_positives"].append(int(bool(accepted)))
                    else:
                        threshold_metrics["answerable_gold_metrics"].append(gold_metrics)
                    threshold_metrics["cases"].append({
                        "query_id": query_case.get("id"),
                        "challenge_type": query_case.get("challenge_type", "unspecified"),
                        "expected_no_answer": expected_no_answer,
                        "result_count": len(accepted),
                        "retrieval_false_positive": bool(expected_no_answer and accepted),
                        "gold": gold_metrics,
                    })
                for candidate_size, metrics in candidate_diagnostics.items():
                    # Time the complete candidate path, including lexical candidate
                    # generation, query encoding, restricted vector scan and RRF.
                    end_to_end_started = time.perf_counter()
                    lexical_candidates, _ = search_with_diagnostics(
                        store, query, int(candidate_size), include_ids=True
                    )
                    candidate_ids = [row["id"] for row in lexical_candidates]
                    embedding_started = time.perf_counter()
                    restricted = index.search(
                        query, max(top_k * 4, 20), candidate_ids=candidate_ids
                    )
                    metrics["embedding_latencies_ms"].append(
                        (time.perf_counter() - embedding_started) * 1000
                    )
                    hybrid = fuse_hybrid_results(
                        lexical_candidates, restricted, max(top_k, 10)
                    )
                    metrics["end_to_end_latencies_ms"].append(
                        (time.perf_counter() - end_to_end_started) * 1000
                    )
                    restricted_ids = {row["id"] for row in restricted}
                    metrics["semantic_topk_overlap"].append(
                        len(exhaustive_ids & restricted_ids) / max(len(exhaustive_ids), 1)
                    )
                    metrics["semantic_gold_metrics"].append(
                        _rank_metrics([row["source"] for row in restricted], relevant)
                    )
                    metrics["hybrid_gold_metrics"].append(
                        _rank_metrics([row["source"] for row in hybrid], relevant)
                    )
                    metrics["lexical_candidate_gold_coverage"].append(
                        int(any(row["source"] in relevant for row in lexical_candidates))
                    )
                    metrics["candidate_counts"].append(len(candidate_ids))
                    challenge_type = query_case.get("challenge_type", "unspecified")
                    expected_no_answer = bool(query_case.get("expected_no_answer", False))
                    false_positive = int(expected_no_answer and bool(restricted or hybrid))
                    if expected_no_answer:
                        metrics["no_answer_query_count"] += 1
                        metrics["no_answer_false_positives"].append(false_positive)
                    else:
                        metrics["answerable_query_count"] += 1
                        metrics["answerable_semantic_gold_metrics"].append(
                            _rank_metrics([row["source"] for row in restricted], relevant)
                        )
                        metrics["answerable_hybrid_gold_metrics"].append(
                            _rank_metrics([row["source"] for row in hybrid], relevant)
                        )
                        metrics["answerable_lexical_candidate_gold_coverage"].append(
                            int(any(row["source"] in relevant for row in lexical_candidates))
                        )
                    group = metrics["challenge_groups"].setdefault(challenge_type, {
                        "query_count": 0,
                        "answerable_query_count": 0,
                        "lexical_candidate_gold_coverage": [],
                        "semantic_gold_recall@5": [],
                        "hybrid_gold_recall@5": [],
                        "semantic_topk_overlap": [],
                        "no_answer_false_positives": [],
                        "no_answer_query_count": 0,
                    })
                    group["query_count"] += 1
                    if expected_no_answer:
                        group["no_answer_query_count"] += 1
                        group["no_answer_false_positives"].append(false_positive)
                    else:
                        group["answerable_query_count"] += 1
                        group["lexical_candidate_gold_coverage"].append(
                            int(any(row["source"] in relevant for row in lexical_candidates))
                        )
                        group["semantic_gold_recall@5"].append(
                            _rank_metrics([row["source"] for row in restricted], relevant)["recall@5"]
                        )
                        group["hybrid_gold_recall@5"].append(
                            _rank_metrics([row["source"] for row in hybrid], relevant)["recall@5"]
                        )
                    group["semantic_topk_overlap"].append(
                        len(exhaustive_ids & restricted_ids) / max(len(exhaustive_ids), 1)
                    )
                    metrics["cases"].append({
                        "challenge_type": challenge_type,
                        "expected_no_answer": expected_no_answer,
                        "retrieval_false_positive": bool(false_positive),
                        "query_id": query_case.get("id"),
                        "query": query,
                        "candidate_count": len(candidate_ids),
                        "lexical_candidate_gold_coverage": bool(
                            any(row["source"] in relevant for row in lexical_candidates)
                        ),
                        "semantic_topk_overlap": round(
                            len(exhaustive_ids & restricted_ids) / max(len(exhaustive_ids), 1), 4
                        ),
                        "semantic_gold": _rank_metrics(
                            [row["source"] for row in restricted], relevant
                        ),
                        "hybrid_gold": _rank_metrics(
                            [row["source"] for row in hybrid], relevant
                        ),
                        "embedding_latency_ms": round(
                            metrics["embedding_latencies_ms"][-1], 3
                        ),
                        "end_to_end_latency_ms": round(
                            metrics["end_to_end_latencies_ms"][-1], 3
                        ),
                    })

            threshold_summary = {
                threshold: {
                    "query_count": values["query_count"],
                    "result_count_mean": round(statistics.mean(values["result_counts"]), 2),
                    "gold_recall@5": round(
                        statistics.mean([m["recall@5"] for m in values["gold_metrics"]]), 4
                    ),
                    "answerable_query_count": len(values["answerable_gold_metrics"]),
                    "answerable_gold_recall@5": round(
                        statistics.mean([m["recall@5"] for m in values["answerable_gold_metrics"]]), 4
                    ) if values["answerable_gold_metrics"] else None,
                    "answerable_gold_recall@10": round(
                        statistics.mean([m["recall@10"] for m in values["answerable_gold_metrics"]]), 4
                    ) if values["answerable_gold_metrics"] else None,
                    "answerable_gold_mrr": round(
                        statistics.mean([m["reciprocal_rank"] for m in values["answerable_gold_metrics"]]), 4
                    ) if values["answerable_gold_metrics"] else None,
                    "gold_recall@10": round(
                        statistics.mean([m["recall@10"] for m in values["gold_metrics"]]), 4
                    ),
                    "gold_mrr": round(
                        statistics.mean([m["reciprocal_rank"] for m in values["gold_metrics"]]), 4
                    ),
                    "no_answer_query_count": len(values["no_answer_false_positives"]),
                    "no_answer_retrieval_false_positive_rate": round(
                        statistics.mean(values["no_answer_false_positives"]), 4
                    ) if values["no_answer_false_positives"] else None,
                    "cases": values["cases"],
                }
                for threshold, values in threshold_diagnostics.items()
            }
            candidate_summary = {
                size: {
                    "query_count": len(values["embedding_latencies_ms"]),
                    "candidate_count_mean": round(
                        statistics.mean(values["candidate_counts"]), 2
                    ),
                    "candidate_count_max": max(values["candidate_counts"], default=0),
                    "candidate_filter_effective_query_count": sum(
                        count < indexed_chunks for count in values["candidate_counts"]
                    ),
                    "lexical_candidate_gold_coverage": round(
                        statistics.mean(values["lexical_candidate_gold_coverage"]), 4
                    ),
                    "answerable_query_count": values["answerable_query_count"],
                    "answerable_lexical_candidate_gold_coverage": round(
                        statistics.mean(values["answerable_lexical_candidate_gold_coverage"]), 4
                    ) if values["answerable_lexical_candidate_gold_coverage"] else None,
                    "answerable_semantic_gold_recall@5": round(
                        statistics.mean([m["recall@5"] for m in values["answerable_semantic_gold_metrics"]]), 4
                    ) if values["answerable_semantic_gold_metrics"] else None,
                    "answerable_semantic_gold_recall@10": round(
                        statistics.mean([m["recall@10"] for m in values["answerable_semantic_gold_metrics"]]), 4
                    ) if values["answerable_semantic_gold_metrics"] else None,
                    "answerable_hybrid_gold_recall@5": round(
                        statistics.mean([m["recall@5"] for m in values["answerable_hybrid_gold_metrics"]]), 4
                    ) if values["answerable_hybrid_gold_metrics"] else None,
                    "answerable_hybrid_gold_recall@10": round(
                        statistics.mean([m["recall@10"] for m in values["answerable_hybrid_gold_metrics"]]), 4
                    ) if values["answerable_hybrid_gold_metrics"] else None,
                    "answerable_hybrid_gold_mrr": round(
                        statistics.mean([m["reciprocal_rank"] for m in values["answerable_hybrid_gold_metrics"]]), 4
                    ) if values["answerable_hybrid_gold_metrics"] else None,
                    "semantic_topk_overlap_mean": round(
                        statistics.mean(values["semantic_topk_overlap"]), 4
                    ),
                    "semantic_topk_overlap_min": round(
                        min(values["semantic_topk_overlap"]), 4
                    ),
                    "semantic_gold_recall@1": round(
                        statistics.mean([m["recall@1"] for m in values["semantic_gold_metrics"]]), 4
                    ),
                    "semantic_gold_recall@5": round(
                        statistics.mean([m["recall@5"] for m in values["semantic_gold_metrics"]]), 4
                    ),
                    "semantic_gold_recall@10": round(
                        statistics.mean([m["recall@10"] for m in values["semantic_gold_metrics"]]), 4
                    ),
                    "semantic_gold_mrr": round(
                        statistics.mean([m["reciprocal_rank"] for m in values["semantic_gold_metrics"]]), 4
                    ),
                    "hybrid_gold_recall@5": round(
                        statistics.mean([m["recall@5"] for m in values["hybrid_gold_metrics"]]), 4
                    ),
                    "hybrid_gold_recall@10": round(
                        statistics.mean([m["recall@10"] for m in values["hybrid_gold_metrics"]]), 4
                    ),
                    "hybrid_gold_mrr": round(
                        statistics.mean([m["reciprocal_rank"] for m in values["hybrid_gold_metrics"]]), 4
                    ),
                    "no_answer_query_count": values["no_answer_query_count"],
                    "no_answer_retrieval_false_positive_rate": round(
                        statistics.mean(values["no_answer_false_positives"]), 4
                    ) if values["no_answer_false_positives"] else None,
                    "embedding_latency_p50_ms": _percentile(
                        values["embedding_latencies_ms"], 0.50
                    ),
                    "embedding_latency_p95_ms": _percentile(
                        values["embedding_latencies_ms"], 0.95
                    ),
                    "end_to_end_latency_p50_ms": _percentile(
                        values["end_to_end_latencies_ms"], 0.50
                    ),
                    "end_to_end_latency_p95_ms": _percentile(
                        values["end_to_end_latencies_ms"], 0.95
                    ),
                    "challenge_breakdown": {
                        challenge: {
                            "query_count": group["query_count"],
                            "answerable_query_count": group["answerable_query_count"],
                            "lexical_candidate_gold_coverage": round(
                                statistics.mean(group["lexical_candidate_gold_coverage"]), 4
                            ) if group["lexical_candidate_gold_coverage"] else None,
                            "semantic_gold_recall@5": round(
                                statistics.mean(group["semantic_gold_recall@5"]), 4
                            ) if group["semantic_gold_recall@5"] else None,
                            "hybrid_gold_recall@5": round(
                                statistics.mean(group["hybrid_gold_recall@5"]), 4
                            ) if group["hybrid_gold_recall@5"] else None,
                            "semantic_topk_overlap_mean": round(
                                statistics.mean(group["semantic_topk_overlap"]), 4
                            ),
                            "no_answer_query_count": group["no_answer_query_count"],
                            "no_answer_retrieval_false_positive_rate": round(
                                statistics.mean(group["no_answer_false_positives"]), 4
                            ) if group["no_answer_false_positives"] else None,
                        }
                        for challenge, group in values["challenge_groups"].items()
                    },
                    "cases": values["cases"],
                }
                for size, values in candidate_diagnostics.items()
            }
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
                    "answerable_query_count": len(values["answerable_query_ids"]),
                    "answerable_sample_count": len(values["answerable_mrr"]),
                    "answerable_recall@1": round(statistics.mean(values["answerable_recall"][1]), 4)
                        if values["answerable_recall"][1] else None,
                    "answerable_recall@5": round(statistics.mean(values["answerable_recall"][5]), 4)
                        if values["answerable_recall"][5] else None,
                    "answerable_recall@10": round(statistics.mean(values["answerable_recall"][10]), 4)
                        if values["answerable_recall"][10] else None,
                    "answerable_mrr": round(statistics.mean(values["answerable_mrr"]), 4)
                        if values["answerable_mrr"] else None,
                    "challenge_breakdown": {
                        challenge: {
                            "query_count": len(group["query_ids"]),
                            "answerable_query_count": len(group["answerable_query_ids"]),
                            "answerable_recall@5": round(statistics.mean(group["answerable_recall@5"]), 4)
                                if group["answerable_recall@5"] else None,
                            "answerable_recall@10": round(statistics.mean(group["answerable_recall@10"]), 4)
                                if group["answerable_recall@10"] else None,
                            "answerable_mrr": round(statistics.mean(group["answerable_mrr"]), 4)
                                if group["answerable_mrr"] else None,
                            "no_answer_query_count": len(group["no_answer_false_positives"]),
                            "no_answer_retrieval_false_positive_rate": round(
                                statistics.mean(group["no_answer_false_positives"]), 4
                            ) if group["no_answer_false_positives"] else None,
                        }
                        for challenge, group in values["challenge_groups"].items()
                    },
                    "no_answer_query_count": len(values["no_answer_false_positives"]),
                    "no_answer_retrieval_false_positive_rate": round(
                        statistics.mean(values["no_answer_false_positives"]), 4
                    ) if values["no_answer_false_positives"] else None,
                    "latency_p50_ms": _percentile(latencies, 0.50),
                    "latency_p95_ms": _percentile(latencies, 0.95),
                    "cases": values["cases"],
                }
            return {
                "schema_version": 2,
                "dataset_description": gold.get("description", ""),
                "document_count": len(gold["documents"]),
                "query_count": len(gold["queries"]),
                "repeats": repeats,
                "warmup_passes": warmup_passes,
                "indexed_chunks": indexed_chunks,
                "index_build_ms": index_build_ms,
                "first_query_after_index_ms": {
                    "lexical": round(first_lexical_ms, 3),
                    "embedding": round(first_embedding_ms, 3),
                    "hybrid_end_to_end": round(first_hybrid_ms, 3),
                },
                "steady_state_latency_scope": "warm-up excluded; query encoding included",
                "rss_mb_after_index": rss_mb_after_index,
                "rss_mb_after_queries": _rss_mb(),
                "environment": _environment(encoder),
                "candidate_prefilter_diagnostics": candidate_summary,
                "similarity_threshold_diagnostics": threshold_summary,
                "modes": summary,
                "limitations": [
                    "Small curated Gold set; not representative of production distribution.",
                    "Embedding-only timing includes query encoding and a bounded-memory SQLite vector scan.",
                    "Hybrid timing includes lexical retrieval, semantic retrieval, and rank fusion; it is not fusion-only.",
                    "First-query timings are measured after model load and index build; model load is reported separately by the CLI.",
                    "Recall measures source retrieval, not factual answer correctness.",
                    "No-answer false-positive rate measures whether retrieval exposes any source for explicitly unanswerable probes; it does not prove answer-generation abstention.",
                    "Similarity-threshold diagnostics filter the exhaustive top-20-or-greater ranking; thresholds are calibration probes, not production defaults or complete corpus-wide recall estimates.",
                    "Semantic constraint Gold evaluation remains a separate mandatory quality gate.",
                    "GitHub CI does not download or execute the real model; use locally supplied pinned model files for real-model evaluation.",
                ],
            }
        finally:
            store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-way Japanese RAG retrieval benchmark")
    parser.add_argument("--gold", default="benchmarks/embedding_retrieval_gold.json")
    parser.add_argument("--model-dir", default="models/embedding/multilingual-e5-small")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-passes", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="embedding-retrieval-benchmark.json")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.warmup_passes < 0:
        parser.error("--warmup-passes must be >= 0")

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    load_started = time.perf_counter()
    encoder = E5SmallOnnxEncoder(Path(args.model_dir), threads=args.threads)
    model_load_ms = round((time.perf_counter() - load_started) * 1000, 3)
    result = run_benchmark(
        gold, encoder, repeats=args.repeats, top_k=args.top_k,
        warmup_passes=args.warmup_passes,
    )
    result["model"] = "multilingual-e5-small"
    result["threads"] = args.threads
    result["model_load_ms"] = model_load_ms
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
