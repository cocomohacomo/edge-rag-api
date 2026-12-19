# E5-small ONNX model manifest

## Approved evaluation candidate

- Repository: `intfloat/multilingual-e5-small`
- Hugging Face revision: `614241f622f53c4eeff9890bdc4f31cfecc418b3`
- Model card license declaration: MIT
- Model architecture: BERT, hidden size 384, 12 layers, 12 attention heads
- Maximum model position length: 512; application default remains 256
- Languages include Japanese.
- This is an evaluation candidate, not an adopted production dependency.

Source: https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3

## Exact files for the current loader

The current `E5SmallOnnxEncoder` expects these two files directly under
`models/embedding/multilingual-e5-small/`:

| Source path at pinned revision | Destination filename | Size |
|---|---|---:|
| `onnx/model.onnx` | `model.onnx` | 470,268,510 bytes |
| `onnx/tokenizer.json` | `tokenizer.json` | 17,082,730 bytes |

Copy the files from the pinned revision and flatten the `onnx/` directory level.
Do not download from `main` without updating this manifest and recording the new
revision and file hashes. No model files are bundled in this repository and the
application must never download them during inference.

The pinned ONNX directory also contains:
- `model_O4.onnx`: 235,052,531 bytes, not selected until separately verified.
- `model_qint8_avx512_vnni.onnx`: 118,346,824 bytes, explicitly not selected.

Do not use the AVX512-VNNI quantized file for the i5-10310U target. It is not a
safe CPU compatibility assumption for that machine. Start with the regular
`model.onnx` using ONNX Runtime's `CPUExecutionProvider`. Test optimized or
quantized variants only after checking actual CPU feature support and comparing
embedding output quality against the regular model.

## Runtime contract to verify on the target machine

The ONNX export is under the model's `onnx/` folder. The accompanying
`onnx/config.json` declares a BERT model with 384 hidden dimensions and
`XLMRobertaTokenizer`. The repository tokenizer configuration declares a
512-token maximum. The encoder implementation uses:
- `input_ids` and `attention_mask` as int64 tensors;
- `token_type_ids` only if the graph exposes that input;
- the first graph output, mean pooled with the attention mask when rank 3;
- L2 normalization and 384-dimensional vectors.

The model card specifies the E5 prefixes: `query: ` for queries and
`passage: ` for indexed passages. Keep both prefixes. The mean pooling and
normalization behavior must be checked against the model's official
Sentence-Transformers implementation before production adoption.

## Runtime smoke inspection

After placing the two files locally and installing `requirements-embedding.txt`,
run:

```powershell
python benchmarks/inspect_embedding_model.py --model-dir models/embedding/multilingual-e5-small --threads 2 --output embedding-model-smoke.json
```

The smoke tool reports ONNX graph metadata, active execution providers, load time,
first-query latency, passage batch latency, vector dimensions, finite-value checks,
L2 norms and a tiny Japanese retrieval sanity check. A failed dimension, shape,
non-finite or zero-vector check terminates with an error. The tiny ranking check
is diagnostic only and is not a substitute for the Gold benchmark.

Then run the three-way retrieval benchmark:

```powershell
python benchmarks/benchmark_embedding_retrieval.py --model-dir models/embedding/multilingual-e5-small --threads 2 --repeats 5 --output embedding-retrieval-benchmark.json
```

Before enabling the feature on Windows, record:
1. Python and ONNX Runtime versions, provider list, graph input/output names,
   dtypes and shapes.
2. A smoke inference for Japanese query and passage text, output dimension 384,
   finite values, and vector norm near 1.
3. Model-load time, first-query latency, warm P50/P95, index build time and RSS.
4. Retrieval Recall@5/MRR and all existing evidence/attribute quality gates.

A successful FakeEncoder CI run does not establish any of these real-model
properties. Keep embedding retrieval disabled by default until real target
machine measurements pass.
