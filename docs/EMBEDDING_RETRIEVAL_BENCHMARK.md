# 埋め込み検索ベンチマーク

## 目的

既存の語彙検索を基準として、次の3方式を同じ文書集合・質問集合で比較する。

1. **lexical**: FTS5/BM25・日本語bigram・既存のクエリ拡張
2. **embedding**: ONNX埋め込みのコサイン類似度順位
3. **hybrid**: lexicalとembeddingのReciprocal Rank Fusion

## 実行

モデルファイルと依存パッケージは事前にオフラインで配置する。実行時ダウンロードは行わない。

```powershell
python -m pip install -r requirements-embedding.txt
python benchmarks/benchmark_embedding_retrieval.py --model-dir models/embedding/multilingual-e5-small --threads 2 --repeats 5
```

JSON結果にはRecall@1/5/10、MRR、P50/P95、索引構築時間、索引構築直後と検索終了後のRSSを記録する。HybridのP50/P95は語彙検索・埋め込み検索・RRF統合の全工程を含む。モデルロード時間はインデックス構築時間と分離する。Windowsではpsutilが導入されている場合にRSSを記録する。

索引の再構築・差分同期・検索はSQLiteからバッチ単位で読み込み、検索時は正規化済みベクトルを256件単位で読み込み、top-k件だけをヒープに保持する。NumPyが利用可能な場合はバッチ行列積でスコアを計算し、未導入時は純Pythonのバッチ処理へフォールバックする。保存時にL2正規化を保証するため、検索時に全ベクトルのノルムを再計算しない。全コーパスのベクトルや本文をPythonのリストへ一括展開しない。これはメモリ使用量を抑える設計上の検証であり、実際のピークRSSや処理時間の保証ではない。

## 採用判定

- Recall@5とMRRがlexical基準より改善すること。
- Recall改善が特定の1質問だけに偏らず、複数の言い換えケースで再現すること。
- P95とRSSがi5-10310U / RAM 8GBの実機予算内であること。
- `benchmarks/evaluate_semantic_gold.py` の false_accept / false_reject を増やさないこと。
- 否定、禁止、条件対象、数量・単位、期限の属性検証を検索スコアで代替しないこと。

このGoldセットは初期の回帰用スモークセットであり、実データの分布を代表するものではない。実モデルの導入判断には、利用者文書から匿名化・抽象化した評価質問と正解出典を追加する。

## モデルファイル

評価候補の固定リビジョン、必要ファイル、CPU互換性上の注意は [EMBEDDING_MODEL_MANIFEST.md](EMBEDDING_MODEL_MANIFEST.md) を参照する。モデルは別途配置し、リポジトリには含めない。

## 現段階の制約

CIはFakeEncoderでベンチマーク実行経路と指標計算を検証する。実際のE5 ONNXモデルの精度・速度・メモリは測定しない。モデルファイルの配布元、ライセンス、ONNX入出力仕様、Windows CPU実行互換性を確認した後に実機評価する。

## GitHub Actions synthetic scale simulation

The feature branch workflow runs `benchmarks/simulate_embedding_scale.py` for 10,000 and 100,000 synthetic documents. It records SQLite seed time, embedding-index build time and throughput, encoder batch bound, process peak RSS, lexical/embedding/hybrid query latency, and top-1 plumbing checks. The JSON is uploaded as the `embedding-scale-simulation` artifact.

The simulation measures the actual hybrid request path as lexical retrieval + one NumPy semantic scan + RRF. A separate pure-Python semantic scan is timed outside the hybrid timer for implementation comparison. The two semantic result rankings must match, and top-k is checked on the NumPy result. This separation prevents the slower fallback comparison from contaminating the reported hybrid end-to-end latency.

Search scores normalized vectors in 256-row SQLite batches using NumPy matrix multiplication when available, with a pure-Python fallback.

This simulation uses a deterministic category-coded 384-dimensional encoder. It validates data-path behavior and approximate algorithmic scaling only. It is not a substitute for multilingual-E5 accuracy, ONNX runtime, Windows/i5 latency, or real corpus evaluation. Do not use its synthetic top-1 accuracy as evidence of semantic retrieval quality.

## NumPy acceleration comparison

The scale simulation installs NumPy and measures both search implementations over the same indexed vectors:
- `embedding_numpy`: 256-row matrix multiplication.
- `embedding_python`: bounded pure-Python fallback.
- `numpy_speedup_vs_python`: median Python latency divided by median NumPy latency.

The benchmark asserts identical result ordering for each query. A separate CI job installs NumPy and runs the embedding retrieval tests to exercise both code paths. NumPy remains optional at runtime; missing NumPy selects the pure-Python fallback.
