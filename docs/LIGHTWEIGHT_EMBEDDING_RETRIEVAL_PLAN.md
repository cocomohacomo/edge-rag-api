# 軽量埋め込み検索導入計画

## 方針
- SQLite FTS5 / 日本語2-gram / BM25 / 完全一致を維持する。
- multilingual-e5-small のローカルONNX CPU版を任意機能として追加する。
- 埋め込みは検索候補の追加だけに使い、事実判定・属性検証・回答生成の権限を与えない。
- モデル自動ダウンロードは禁止。利用者が事前配置した model.onnx / tokenizer.json のみ読む。
- 未設定時は従来の語彙検索だけで完全に動作する。
- ベクトルはSQLiteに正規化float32として保存する。現段階ではANNライブラリを導入せず、全件スキャンをベースラインとする。

## 実装フェーズ
1. ONNX E5エンコーダ、SQLiteベクトル索引、語彙検索とのRRF統合を追加。
2. CLI/configに明示的な feature flag と再構築コマンドを追加。
3. 実モデルを使うRecall@K、P50/P95、モデルロード時間、インデックス構築時間、RSS測定を追加。
4. 同一Goldセットで lexical-only / embedding-only / hybrid を比較する。
5. Recall向上と8GB環境での負荷を確認してから採用可否を判断する。

## モデル配置
models/embedding/multilingual-e5-small/
- model.onnx
- tokenizer.json
- config.json (任意、モデル配布物の記録用)

ONNXはCPUExecutionProviderで実行する。モデルファイルの取得・ライセンス確認・ハッシュ記録は別工程とし、CIでダウンロードしない。

## 互換性と制約
- E5入力は query: / passage: 接頭辞を付ける。
- トークナイズ長は既定256、スレッド数は既定2。
- 現在のベクトル検索は正確な全件コサイン走査であり、100万件向けの高速ANNではない。
- ベクトル検索結果はEvidence候補にすぎず、否定・条件・数量・期限・属性検証を必ず通す。
- モデル不在・依存不足を隠して語彙検索成功と見せかけない。機能有効時は明示的エラーにする。

## 今回の実装範囲
ONNXエンコーダ、SQLite索引、差分同期、再構築、RRF融合の基盤と依存不要の単体テストを追加。CLIへの配線、実モデル評価は次工程。
