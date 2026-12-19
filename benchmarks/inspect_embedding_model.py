"""Inspect and smoke-test a locally installed multilingual-e5-small ONNX model."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.embedding_retrieval import E5SmallOnnxEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="models/embedding/multilingual-e5-small")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--output", default="embedding-model-smoke.json")
    args = parser.parse_args()

    load_started = time.perf_counter()
    encoder = E5SmallOnnxEncoder(
        Path(args.model_dir), max_length=args.max_length, threads=args.threads
    )
    load_ms = (time.perf_counter() - load_started) * 1000

    query = "query: 申請期限と補助金の上限額を教えてください"
    passages = [
        "passage: 補助金の申請期限は12月31日です。上限額は50万円です。",
        "passage: 申請書類は窓口または郵送で提出できます。",
    ]
    first_started = time.perf_counter()
    query_vector = encoder.encode([query.removeprefix("query: ")], query=True)[0]
    first_query_ms = (time.perf_counter() - first_started) * 1000
    passage_started = time.perf_counter()
    passage_vectors = encoder.encode(
        [item.removeprefix("passage: ") for item in passages], query=False
    )
    passage_batch_ms = (time.perf_counter() - passage_started) * 1000

    np = encoder.np
    similarities = [
        float(np.dot(np.asarray(query_vector), np.asarray(vector)))
        for vector in passage_vectors
    ]
    norms = [float(np.linalg.norm(np.asarray(vector))) for vector in [query_vector, *passage_vectors]]
    result = {
        "schema_version": 1,
        "model": "intfloat/multilingual-e5-small",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": args.threads,
        "model_load_ms": round(load_ms, 3),
        "first_query_ms": round(first_query_ms, 3),
        "passage_batch_ms": round(passage_batch_ms, 3),
        "runtime": encoder.runtime_info(),
        "checks": {
            "query_dimensions": len(query_vector),
            "passage_dimensions": [len(vector) for vector in passage_vectors],
            "all_values_finite": all(math.isfinite(value) for vector in [query_vector, *passage_vectors] for value in vector),
            "l2_norms": [round(value, 6) for value in norms],
            "cosine_similarities": [round(value, 6) for value in similarities],
            "expected_top_passage_index": 0,
            "top_passage_index": max(range(len(similarities)), key=similarities.__getitem__),
            "top_passage_matches_smoke_expectation": max(range(len(similarities)), key=similarities.__getitem__) == 0,
        },
        "limitations": [
            "Smoke texts validate runtime operation only, not retrieval quality.",
            "Run the benchmark Gold corpus and semantic quality gates before enabling the feature.",
            "Run on the actual target Windows PC for meaningful latency and RSS measurements.",
        ],
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
