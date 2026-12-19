from __future__ import annotations

"""Optional local ONNX embedding index. Lexical retrieval remains authoritative/fallback."""
import hashlib
import heapq
import math
import sqlite3
import struct
from pathlib import Path
from typing import Protocol, Sequence


class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]: ...


class E5SmallOnnxEncoder:
    """Local-only multilingual-e5-small encoder; expects model.onnx and tokenizer.json."""
    def __init__(self, model_dir: Path, *, max_length: int = 256, threads: int = 2):
        model_dir = Path(model_dir)
        model_path, tokenizer_path = model_dir / "model.onnx", model_dir / "tokenizer.json"
        if not model_path.is_file() or not tokenizer_path.is_file():
            raise FileNotFoundError(
                f"Embedding model files missing under {model_dir}; expected model.onnx and tokenizer.json. "
                "No model download is attempted."
            )
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Embedding retrieval requires local optional packages: numpy, onnxruntime, tokenizers."
            ) from exc
        self.np = np
        if not 2 <= int(max_length) <= 512:
            raise ValueError("max_length must be between 2 and the model limit (512)")
        self.max_length = int(max_length)
        self.threads = max(1, int(threads))
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(length=self.max_length)
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        self.input_metadata = {
            item.name: {"type": item.type, "shape": item.shape} for item in inputs
        }
        self.input_names = set(self.input_metadata)
        required = {"input_ids", "attention_mask"}
        if not required.issubset(self.input_names):
            raise RuntimeError(
                "Unsupported ONNX graph inputs; required input_ids and attention_mask, "
                f"found {sorted(self.input_names)}"
            )
        outputs = self.session.get_outputs()
        if not outputs:
            raise RuntimeError("ONNX graph has no outputs")
        self.output_name = outputs[0].name
        self.output_metadata = {
            "name": outputs[0].name, "type": outputs[0].type, "shape": outputs[0].shape
        }
        self.providers = self.session.get_providers()

    def runtime_info(self) -> dict:
        return {
            "providers": list(self.providers),
            "inputs": self.input_metadata,
            "output": self.output_metadata,
            "max_length": self.max_length,
            "threads": {
                "intra_op": self.threads,
                "inter_op": 1,
                "execution_mode": "sequential",
            },
            "expected_dimensions": 384,
            "pooling": "masked_mean_if_token_embeddings",
            "normalization": "l2",
        }

    def encode(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [("query: " if query else "passage: ") + text for text in texts]
        encodings = [self.tokenizer.encode(text) for text in prefixed]
        ids = self.np.asarray([x.ids for x in encodings], dtype=self.np.int64)
        mask = self.np.asarray([x.attention_mask for x in encodings], dtype=self.np.int64)
        feed = {}
        if "input_ids" in self.input_names:
            feed["input_ids"] = ids
        if "attention_mask" in self.input_names:
            feed["attention_mask"] = mask
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = self.np.zeros_like(ids)
        output = self.session.run([self.output_name], feed)[0]
        if output.ndim == 2:
            vectors = output
        elif output.ndim == 3 and output.shape[:2] == mask.shape:
            weights = mask[:, :, None].astype(self.np.float32)
            vectors = (output * weights).sum(axis=1) / self.np.clip(weights.sum(axis=1), 1e-9, None)
        else:
            raise RuntimeError(
                "Unsupported ONNX output shape; expected [batch,384] or "
                f"[batch,sequence,384], received {tuple(output.shape)}"
            )
        if vectors.shape[0] != len(texts) or vectors.shape[1] != 384:
            raise RuntimeError(
                f"Unexpected embedding shape {tuple(vectors.shape)}; expected ({len(texts)}, 384)"
            )
        if not self.np.isfinite(vectors).all():
            raise RuntimeError("ONNX model produced NaN or infinite embedding values")
        norms = self.np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms <= 1e-12).any():
            raise RuntimeError("ONNX model produced a zero-length embedding")
        vectors = vectors / norms
        return vectors.astype(self.np.float32).tolist()


class EmbeddingIndex:
    """SQLite-backed normalized float32 vectors with bounded top-k scoring."""
    def __init__(self, db: sqlite3.Connection, encoder: TextEncoder, *, batch_size: int = 32,
                 use_numpy: bool = True):
        self.db, self.encoder = db, encoder
        self.batch_size = max(1, int(batch_size))
        self.use_numpy = bool(use_numpy)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS chunk_embeddings(
              chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
              dimensions INTEGER NOT NULL, vector BLOB NOT NULL,
              content_hash TEXT NOT NULL DEFAULT ''
            )
        """)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(chunk_embeddings)")}
        if "content_hash" not in columns:
            self.db.execute("ALTER TABLE chunk_embeddings ADD COLUMN content_hash TEXT NOT NULL DEFAULT ''")
        self.db.commit()

    @staticmethod
    def _content_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _write_embedding_batch(self, batch: list, *, replace: bool = True) -> int:
        if not batch:
            return 0
        vectors = self.encoder.encode([row["content"] for row in batch], query=False)
        if len(vectors) != len(batch):
            raise RuntimeError(f"Encoder returned {len(vectors)} vectors for {len(batch)} texts")
        for row, vector in zip(batch, vectors):
            if not vector or any(not math.isfinite(float(value)) for value in vector):
                raise RuntimeError(f"Encoder returned an empty or non-finite vector for chunk {row['id']}")
            norm = math.sqrt(sum(float(value) * float(value) for value in vector))
            if norm <= 1e-12:
                raise RuntimeError(f"Encoder returned a zero-length vector for chunk {row['id']}")
            normalized = [float(value) / norm for value in vector]
            packed = struct.pack(f"<{len(normalized)}f", *normalized)
            self.db.execute(
                "INSERT OR REPLACE INTO chunk_embeddings(chunk_id, dimensions, vector, content_hash) VALUES(?,?,?,?)",
                (int(row["id"]), len(normalized), packed, self._content_hash(row["content"])),
            )
        return len(batch)

    def rebuild(self) -> int:
        count = 0
        self.db.execute("SAVEPOINT embedding_rebuild")
        try:
            self.db.execute("DELETE FROM chunk_embeddings")
            cursor = self.db.execute("SELECT id, content FROM chunks ORDER BY id")
            while True:
                rows = cursor.fetchmany(self.batch_size)
                if not rows:
                    break
                count += self._write_embedding_batch(rows)
            self.db.execute("RELEASE SAVEPOINT embedding_rebuild")
            self.db.commit()
            return count
        except Exception:
            self.db.execute("ROLLBACK TO SAVEPOINT embedding_rebuild")
            self.db.execute("RELEASE SAVEPOINT embedding_rebuild")
            raise

    def sync_missing(self) -> int:
        # Keyset pages close each read before writes to the joined embedding table.
        # This avoids an active cursor observing rows changed by the same connection.
        count = 0
        last_id = 0
        self.db.execute("SAVEPOINT embedding_sync")
        try:
            self.db.execute("DELETE FROM chunk_embeddings WHERE chunk_id NOT IN (SELECT id FROM chunks)")
            while True:
                rows = self.db.execute("""
                    SELECT c.id, c.content, e.content_hash
                    FROM chunks c
                    LEFT JOIN chunk_embeddings e ON e.chunk_id=c.id
                    WHERE c.id > ?
                    ORDER BY c.id
                    LIMIT ?
                """, (last_id, self.batch_size)).fetchall()
                if not rows:
                    break
                last_id = int(rows[-1]["id"])
                stale = [
                    row for row in rows
                    if row["content_hash"] != self._content_hash(row["content"])
                ]
                count += self._write_embedding_batch(stale)
            self.db.execute("RELEASE SAVEPOINT embedding_sync")
            self.db.commit()
            return count
        except Exception:
            self.db.execute("ROLLBACK TO SAVEPOINT embedding_sync")
            self.db.execute("RELEASE SAVEPOINT embedding_sync")
            raise

    def search(
        self, query: str, limit: int = 20, *,
        candidate_ids: Sequence[int] | None = None,
        min_similarity: float | None = None,
    ) -> list[dict]:
        """Search all vectors or a bounded, explicit candidate set.

        candidate_ids is an opt-in lexical/coarse candidate filter. It is intended
        for recall/latency experiments; callers must measure candidate recall before
        enabling it in a production retrieval path. The default remains exhaustive.

        Stored vectors are L2-normalized by _write_embedding_batch. Search therefore
        validates blob shape and finiteness, but does not recompute every stored norm.
        NumPy is optional: when present, each SQLite page is scored with one matrix
        multiplication; otherwise the bounded pure-Python path is used.
        """
        if limit <= 0:
            return []
        if min_similarity is not None:
            min_similarity = float(min_similarity)
            if not math.isfinite(min_similarity) or not -1.0 <= min_similarity <= 1.0:
                raise ValueError("min_similarity must be finite and between -1.0 and 1.0")
        candidates: tuple[int, ...] | None = None
        if candidate_ids is not None:
            # Validate and normalize before query inference. Empty candidate sets
            # need no model call, and oversized sets fail without wasting inference.
            unique_candidates = list(dict.fromkeys(int(value) for value in candidate_ids))
            if len(unique_candidates) > 900:
                raise ValueError("candidate_ids is limited to 900 entries")
            if not unique_candidates:
                return []
            candidates = tuple(unique_candidates)

        query_vectors = self.encoder.encode([query], query=True)
        if len(query_vectors) != 1:
            raise RuntimeError(f"Encoder returned {len(query_vectors)} query vectors; expected 1")
        q = query_vectors[0]
        if not q or any(not math.isfinite(float(value)) for value in q):
            raise RuntimeError("Encoder returned an empty or non-finite query vector")
        q_norm = math.sqrt(sum(float(value) * float(value) for value in q))
        if q_norm <= 1e-12:
            raise RuntimeError("Encoder returned a zero-length query vector")
        q = [float(value) / q_norm for value in q]

        np = None
        if self.use_numpy:
            try:
                import numpy as np
            except ImportError:
                np = None

        sql = """
            SELECT c.id,c.content,d.title,d.path,e.dimensions,e.vector
            FROM chunk_embeddings e
            JOIN chunks c ON c.id=e.chunk_id
            JOIN documents d ON d.id=c.document_id
        """
        params: tuple[int, ...] = ()
        if candidates is not None:
            sql += " WHERE e.chunk_id IN (" + ",".join("?" for _ in candidates) + ")"
            params = candidates
        cursor = self.db.execute(sql, params)
        best: list[tuple[float, int, dict]] = []
        fetch_size = 256
        while True:
            rows = cursor.fetchmany(fetch_size)
            if not rows:
                break
            valid_rows = []
            for row in rows:
                dimensions = int(row["dimensions"])
                if dimensions != len(q):
                    continue
                expected_bytes = dimensions * 4
                if len(row["vector"]) != expected_bytes:
                    raise RuntimeError(
                        f"Corrupt embedding blob for chunk {row['id']}: "
                        f"expected {expected_bytes} bytes, got {len(row['vector'])}"
                    )
                valid_rows.append(row)
            if not valid_rows:
                continue

            if np is not None:
                matrix = np.frombuffer(
                    b"".join(row["vector"] for row in valid_rows), dtype="<f4"
                ).reshape(len(valid_rows), len(q))
                finite_rows = np.isfinite(matrix).all(axis=1)
                if not finite_rows.all():
                    bad_index = int(np.flatnonzero(~finite_rows)[0])
                    raise RuntimeError(
                        f"Non-finite stored embedding for chunk {valid_rows[bad_index]['id']}"
                    )
                zero_rows = ~np.any(matrix != 0.0, axis=1)
                scores = matrix @ np.asarray(q, dtype=np.float32)
                scored = zip(valid_rows, scores.tolist(), zero_rows.tolist())
                for row, raw_score, is_zero in scored:
                    if is_zero:
                        continue
                    score = float(raw_score)
                    if min_similarity is not None and score < min_similarity:
                        continue
                    chunk_id = int(row["id"])
                    item = {
                        "id": chunk_id, "text": row["content"], "source": row["title"],
                        "path": row["path"], "embedding_score": score
                    }
                    entry = (score, -chunk_id, item)
                    if len(best) < limit:
                        heapq.heappush(best, entry)
                    elif entry[:2] > best[0][:2]:
                        heapq.heapreplace(best, entry)
            else:
                for row in valid_rows:
                    vector = struct.unpack(f"<{len(q)}f", row["vector"])
                    if not all(math.isfinite(value) for value in vector):
                        raise RuntimeError(f"Non-finite stored embedding for chunk {row['id']}")
                    if not any(vector):
                        continue
                    score = sum(a * b for a, b in zip(q, vector))
                    if min_similarity is not None and score < min_similarity:
                        continue
                    chunk_id = int(row["id"])
                    item = {
                        "id": chunk_id, "text": row["content"], "source": row["title"],
                        "path": row["path"], "embedding_score": float(score)
                    }
                    entry = (score, -chunk_id, item)
                    if len(best) < limit:
                        heapq.heappush(best, entry)
                    elif entry[:2] > best[0][:2]:
                        heapq.heapreplace(best, entry)

        ordered = sorted(best, key=lambda entry: (-entry[0], -entry[1]))
        return [entry[2] for entry in ordered]


def fuse_hybrid_results(lexical: list[dict], semantic: list[dict], limit: int = 5,
                        rrf_k: int = 60) -> list[dict]:
    """Fuse rankings by stable chunk identity; semantic similarity never replaces evidence checks."""
    merged: dict[tuple[str, str], dict] = {}
    scores: dict[tuple[str, str], float] = {}
    for channel, rows in (("lexical", lexical), ("semantic", semantic)):
        for rank, row in enumerate(rows, 1):
            key = (str(row.get("path", row.get("source", ""))), str(row.get("text", "")))
            item = merged.setdefault(key, dict(row))
            item["retrieval_channels"] = sorted(set(item.get("retrieval_channels", [])) | {channel})
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            if channel == "semantic":
                item["embedding_score"] = row.get("embedding_score")
                if "score" not in item:
                    cosine = max(-1.0, min(1.0, float(row.get("embedding_score", -1.0))))
                    item["score"] = (cosine + 1.0) / 2.0
                    item["score_basis"] = "embedding_cosine_mapped"
    ordered = sorted(merged.items(), key=lambda pair: scores[pair[0]], reverse=True)
    result = []
    for key, item in ordered[:max(1, int(limit))]:
        item["hybrid_rrf_score"] = round(scores[key], 8)
        result.append(item)
    return result
