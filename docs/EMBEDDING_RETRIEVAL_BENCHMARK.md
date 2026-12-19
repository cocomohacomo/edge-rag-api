# 埋め込み検索ベンチマーク

## 目的

既存の語彙検索を基準として、次の3方式を同じ文書集合・質問集合で比較する。

1. **lexical**: FTS5/BM25・日本語bigram・既存のクエリ拡張
2. **embedding**: ONNX埋め込みのコサイン類似度順位
3. **hybrid**: lexicalとembeddingのReciprocal Rank Fusion

## 実行

モデルファイルと依存パッケージは事前にオフラインで配置する。実行時ダウンロードは行わない。

\`\`\`powershell
python -m pip install -r requirements-embedding.txt
python benchmarks/inspect_embedding_model.py --model-dir models/embedding/multilingual-e5-small --threads 2
python benchmarks/benchmark_embedding_retrieval.py --model-dir models/embedding/multilingual-e5-small --threads 2 --repeats 5 --warmup-passes 1
\`\`\`

JSON結果にはRecall@1/5/10、MRR、定常検索P50/P95、初回クエリ時間、索引構築時間、索引構築直後と検索終了後のRSS、Python/SQLite/依存パッケージのバージョン、ONNX入出力メタデータ、Execution Provider、スレッド設定を記録する。モデルロード時間は索引構築・初回検索と分離する。

初回クエリはモデルロードと索引構築の後、ウォームアップ前に1回測定し、定常P50/P95には含めない。ウォームアップは全Gold質問を指定回数実行し、その後の反復だけを定常測定に使用する。Embedding検索時間にはクエリのtokenize/encodeとSQLiteベクトル走査を含める。Hybrid時間は語彙検索・埋め込み検索・RRF統合を含む。

索引の再構築・差分同期・検索はSQLiteからバッチ単位で読み込み、検索時は正規化済みベクトルを256件単位で読み込み、top-k件だけをヒープに保持する。NumPyが利用可能な場合はバッチ行列積でスコアを計算し、未導入時は純Pythonのバッチ処理へフォールバックする。保存時にL2正規化を保証するため、検索時に全ベクトルのノルムを再計算しない。全コーパスのベクトルや本文をPythonのリストへ一括展開しない。

## 採用判定

- Recall@5とMRRがlexical基準より改善すること。
- Recall改善が特定の1質問だけに偏らず、複数の言い換えケースで再現すること。
- P95とRSSがi5-10310U / RAM 8GBの実機予算内であること。
- \`benchmarks/evaluate_semantic_gold.py\` の false_accept / false_reject を増やさないこと。
- 否定、禁止、条件対象、数量・単位、期限の属性検証を検索スコアで代替しないこと。

このGoldセットは初期の回帰用スモークセットであり、実データの分布を代表するものではない。実モデルの導入判断には、利用者文書から匿名化・抽象化した評価質問と正解出典を追加する。

## モデルファイル

評価候補の固定リビジョン、必要ファイル、CPU互換性上の注意は [EMBEDDING_MODEL_MANIFEST.md](EMBEDDING_MODEL_MANIFEST.md) を参照する。モデルは別途配置し、リポジトリには含めない。

## 現段階の制約

CIはFakeEncoderでベンチマーク実行経路と指標計算を検証する。実際のE5 ONNXモデルの精度・速度・メモリは測定しない。モデルファイルの配布元、ライセンス、ONNX入出力仕様、Windows CPU実行互換性を確認した後に実機評価する。

## GitHub Actions synthetic scale simulation

The feature branch workflow runs \`benchmarks/simulate_embedding_scale.py\` for 10,000 and 100,000 synthetic documents. It records SQLite seed time, embedding-index build time and throughput, encoder batch bound, process peak RSS, lexical/embedding/hybrid query latency, and top-1 plumbing checks. The JSON is uploaded as the \`embedding-scale-simulation\` artifact.

The simulation measures the actual hybrid request path as lexical retrieval + one NumPy semantic scan + RRF. A separate pure-Python semantic scan is timed outside the hybrid timer for implementation comparison. The two semantic result rankings must match, and top-k is checked on the NumPy result. This is a data-path and algorithmic scaling test, not semantic-quality evidence.

## NumPy acceleration comparison

The scale simulation installs NumPy and measures both search implementations over the same indexed vectors:
- \`embedding_numpy\`: 256-row matrix multiplication.
- \`embedding_python\`: bounded pure-Python fallback.
- \`numpy_speedup_vs_python\`: median Python latency divided by median NumPy latency.

A separate CI job installs NumPy and runs the embedding retrieval tests to exercise both code paths. NumPy remains optional at runtime; missing NumPy selects the pure-Python fallback.

## Real-model benchmark interpretation

Use the locally supplied pinned multilingual-E5-small model files. The benchmark report separates model load, index build, first query, warm-up, and steady-state timings. Compare only runs with matching model revision, runtime versions, thread settings, and hardware. GitHub-hosted synthetic timings are not substitutes for Windows/i5 measurements. Embedding remains disabled by default until real-model retrieval quality, existing semantic Gold gates, and target-device resource budgets pass.


## Candidate-prefilter investigation

The optional `EmbeddingIndex.search(..., candidate_ids=...)` path restricts the SQLite lookup to an explicit bounded candidate set (maximum 900 IDs). Exhaustive search remains the default. It is not safe to enable lexical-only prefiltering without measuring recall, because vocabulary-mismatch queries can have relevant semantic results outside the lexical candidate set.

Both the scale simulation and real-model Gold benchmark report candidate-set size, latency, overlap with exhaustive semantic top-k, and Gold recall. Synthetic overlap is only a plumbing diagnostic because its lexical and vector categories are deliberately correlated. Adoption requires real E5 Gold results with no unacceptable recall regression, including vocabulary-mismatch and low-lexical-match cases. Candidate generation must eventually combine independent signals or use a semantic coarse index if lexical-only recall is inadequate.


### Candidate-filter metric boundaries

The real-model benchmark tests candidate caps of 1, 2, 5, 10, 25, 50 and 100. For each cap it reports lexical candidate coverage of the Gold source, exhaustive-semantic top-k overlap, semantic and hybrid Gold recall/MRR, candidate count, and both restricted-embedding latency and complete candidate-path latency. Complete latency includes lexical candidate generation, query encoding, restricted SQLite vector scan, and RRF. A cap is marked effective only when it returns fewer candidates than the indexed chunk count; tiny Gold corpora therefore cannot masquerade as a successful pruning benchmark. The current curated corpus is still a smoke set, so meaningful production conclusions require a larger representative corpus and vocabulary-mismatch cases.


Per-query candidate diagnostics are retained in the JSON report (query ID/text, candidate count, lexical Gold coverage, semantic top-k overlap, semantic/hybrid Gold metrics, and embedding/end-to-end latency). Aggregate averages must not hide a vocabulary-mismatch failure on an individual query.


## Challenge-labeled Gold evaluation

The curated Gold set now labels each query as paraphrase, vocabulary mismatch, negation, condition, quantity, deadline, or hard negative. The benchmark reports per-query diagnostics and per-challenge aggregates for lexical candidate coverage, semantic/hybrid Recall@5, and overlap with exhaustive semantic top-k. This makes aggregate recall less likely to hide a failure isolated to a vocabulary-mismatch or constraint-heavy query.

The added cases are still manually authored smoke/regression probes over a tiny document set. They do not establish production recall, and the hard-negative labels identify distractor-oriented probes rather than a statistically calibrated negative set. Candidate prefiltering remains opt-in and exhaustive search remains the default.


## Unanswerable hard-negative probes

The Gold set includes explicit `expected_no_answer` cases with an empty `relevant_sources` list. These probes represent unsupported premises or missing facts, such as a meeting reservation deadline absent from the corpus. Reports expose `no_answer_retrieval_false_positive_rate` for lexical, embedding, hybrid, and candidate-prefilter paths, including challenge-group and per-query results.

This metric is deliberately named as retrieval exposure: it records whether any source was returned for a no-answer probe. It is not an answer-generation abstention metric, and a returned distractor does not by itself prove that the final answerer will hallucinate. The separate answerability/independent-checker gate remains responsible for refusing unsupported claims. Hard-negative probes must not be counted as ordinary relevant-source recall cases.


## Opt-in cosine similarity threshold

`EmbeddingIndex.search(..., min_similarity=x)` supports an explicit cosine threshold in the inclusive range [-1, 1]. The default is `None`, preserving the existing exhaustive top-k behavior. Thresholding is applied identically in NumPy and pure-Python paths and is opt-in only; no universal threshold is selected because cosine-score calibration depends on the actual model, corpus, and query distribution.

Use a real-model threshold sweep to compare answerable-query Recall@k against the unanswerable retrieval exposure rate. Do not enable a threshold globally based on synthetic vectors or the tiny curated Gold set. A score threshold is a retrieval control, not a substitute for answerability validation or evidence checks.


The Gold benchmark now includes a cosine-threshold sweep at 0.2 through 0.8 in 0.1 increments. It reports answerable Gold Recall@5/10 and MRR alongside unanswerable retrieval exposure, result counts, and per-query cases. This sweep filters the exhaustive top-20-or-greater ranking already collected for each query, so it avoids repeated model inference and compares thresholds against identical scores. It is a calibration diagnostic, not a full-corpus thresholded recall measurement; thresholds must be re-evaluated on a larger representative real-model corpus before use.


## Expanded Japanese Gold corpus

The curated regression corpus contains 17 policy/specification documents and 46 Japanese queries. It adds access control, backup/restore, retention, import limits, review workflow, maintenance windows, privacy handling, and export constraints. Challenge labels cover paraphrase, vocabulary mismatch, negation, condition, quantity, deadline, and hard negatives; explicit unanswerable probes are kept separate with `expected_no_answer`. `tests/test_embedding_gold.py` validates source references, unique IDs, challenge coverage, and the minimum corpus size. The corpus is intentionally synthetic and hand-authored: it broadens regression coverage but does not replace an anonymized representative production corpus or a real multilingual-E5 evaluation.


## Answerable-only and challenge-stratified metrics

The lexical, embedding-only, and hybrid mode summaries report both the legacy all-query metrics and answerable-only Recall@1/5/10 and MRR. The answerable query count is the number of unique answerable Gold queries; sample count reflects repeated measurements. Each mode also reports challenge-stratified answerable recall/MRR and a separate no-answer retrieval exposure rate. Challenge groups containing only unanswerable probes report null answerable metrics rather than a misleading zero. Use answerable-only metrics to compare retrieval quality, and inspect no-answer exposure separately; neither is a substitute for end-answer factuality/abstention evaluation.


## Answerable-only candidate and threshold metrics

Candidate-prefilter and cosine-threshold reports now expose answerable-only Gold Recall@5/10 and MRR separately from no-answer retrieval exposure. Candidate reports also include answerable-only lexical candidate coverage and answerable counts at each challenge level. Legacy all-query fields remain for compatibility, but they must not be used as the primary relevance score because explicitly unanswerable probes have no relevant source and would depress recall by construction. Challenge groups containing only no-answer probes report null answerable recall rather than zero.

Use the answerable-only metrics to assess recall preservation, then inspect no-answer retrieval false-positive rate as an independent signal. A low false-positive rate does not establish correct answer abstention. The current 46-query synthetic Gold corpus is still too small and curated to set production acceptance thresholds or choose a candidate cap/score threshold. No prefilter or threshold is promoted to a default by this reporting change.

## Gold corpus expansion (76 queries / 27 documents)

The curated synthetic corpus now contains 27 Japanese operational-policy documents and 76 queries. It includes software/runtime constraints, information security, access lifecycle, procurement, leave, travel expenses, meeting records, data correction, support hours, document numbering and staff training.

The added probes cover:
- paraphrases and vocabulary mismatch across administrative wording;
- deadline, quantity and conditional constraints;
- negated/forbidden operations and near-miss quantities;
- explicitly unanswerable hard negatives that mention related entities but request facts absent from the corpus.

The corpus consistency test enforces unique IDs and sources, valid answerable source references, empty source lists for no-answer probes, populated challenge labels, minimum corpus size, and minimum coverage for key challenge classes. The dataset is still synthetic and curated: it must not be treated as representative of real municipal or enterprise document distributions. It is suitable for regression and pipeline diagnostics, not for selecting a production similarity threshold or proving semantic quality. Real-model evaluation still requires a locally supplied pinned multilingual-e5-small model and, for adoption, a representative anonymized corpus.
