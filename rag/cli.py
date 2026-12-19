from __future__ import annotations
import argparse, sys, json, time
from pathlib import Path
try:
    from .core import Store, extract_file
    from .answering import answer_with_pipeline, local_llama_generator
    from .retrieval_v2 import search_with_diagnostics
    from .embedding_retrieval import E5SmallOnnxEncoder, EmbeddingIndex, fuse_hybrid_results
except ImportError:
    from core import Store, extract_file
    from answering import answer_with_pipeline, local_llama_generator
    from retrieval_v2 import search_with_diagnostics
    from embedding_retrieval import E5SmallOnnxEncoder, EmbeddingIndex, fuse_hybrid_results


def retrieve(store, question: str, limit: int, embedding_index=None):
    hits, diagnostics = search_with_diagnostics(store, question, limit)
    if embedding_index is None:
        return hits, diagnostics
    started = time.perf_counter()
    semantic = embedding_index.search(question, max(limit * 4, 20))
    fused = fuse_hybrid_results(hits, semantic, limit)
    diagnostics["channels"]["embedding"] = {
        "candidate_count": len(semantic),
        "top_sources": [row["source"] for row in semantic[:10]],
    }
    diagnostics["hybrid"] = {
        "fusion": "rrf",
        "lexical_candidates": len(hits),
        "semantic_candidates": len(semantic),
    }
    diagnostics["embedding_latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    diagnostics["result_count"] = len(fused)
    return fused, diagnostics


def ingest(store: Store, paths: list[Path], embedding_index=None) -> int:
    total = 0
    for base in paths:
        if not base.exists():
            print(f'[警告] ファイルがありません: {base}', file=sys.stderr)
            continue
        files = [base] if base.is_file() else sorted(p for p in base.rglob('*') if p.is_file())
        for path in files:
            if path.suffix.lower() not in {'.txt', '.md', '.rst', '.csv', '.log', '.pdf'}:
                continue
            try:
                count = store.add_document(path, extract_file(path))
                total += count
                if embedding_index is not None and count:
                    indexed = embedding_index.sync_missing()
                    print(f'[埋め込み索引] {indexed} チャンク')
                print(f'[登録] {path.name}: {count} チャンク')
            except Exception as e:
                print(f'[警告] {path}: {e}', file=sys.stderr)
    print(f'完了: {total} チャンクを追加')
    return total


def main():
    ap = argparse.ArgumentParser(description='完全オフラインRAGプロトタイプ')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('ingest', help='文書/フォルダを登録')
    p.add_argument('paths', nargs='+')
    p = sub.add_parser('search', help='文書検索')
    p.add_argument('query')
    p.add_argument('-n', '--limit', type=int, default=5)
    sub.add_parser('chat', help='対話モード')
    sub.add_parser('rebuild-embeddings', help='埋め込み索引を全再構築')
    args = ap.parse_args()
    config_path = Path(__file__).resolve().parents[1] / 'config' / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    llm = config.get('llm', {})
    generator = None
    if llm.get('enabled'):
        if llm.get('provider') != 'llama.cpp':
            raise SystemExit('未対応LLM providerです。llama.cppのみ利用できます。')
        generator = local_llama_generator(llm.get('endpoint', 'http://127.0.0.1:8080'),
            int(llm.get('max_tokens', 96)), int(llm.get('timeout_seconds', 300)))

    store = Store()
    try:
        embedding_cfg = config.get('retrieval', {}).get('embedding', {})
        embedding_index = None
        if embedding_cfg.get('enabled', False):
            if embedding_cfg.get('provider') != 'onnxruntime':
                raise SystemExit('未対応Embedding providerです。onnxruntimeのみ利用できます。')
            model_dir = Path(__file__).resolve().parents[1] / embedding_cfg.get(
                'model_dir', 'models/embedding/multilingual-e5-small')
            encoder = E5SmallOnnxEncoder(
                model_dir,
                max_length=int(embedding_cfg.get('max_length', 256)),
                threads=int(embedding_cfg.get('threads', 2)),
            )
            embedding_index = EmbeddingIndex(
                store.db, encoder, batch_size=int(embedding_cfg.get('batch_size', 32)))
            missing = embedding_index.sync_missing()
            if missing:
                print(f'[埋め込み索引] {missing} チャンクを追加')
        if args.cmd == 'ingest':
            ingest(store, [Path(x) for x in args.paths], embedding_index)
        elif args.cmd == 'rebuild-embeddings':
            if embedding_index is None:
                raise SystemExit('config/config.json の retrieval.embedding.enabled を true にしてください。')
            count = embedding_index.rebuild()
            print(f'埋め込み索引を再構築しました: {count} チャンク')
        elif args.cmd == 'search':
            hits, diagnostics = retrieve(store, args.query, max(1, min(args.limit, 20)), embedding_index)
            print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
            for hit in hits:
                print(f'[{hit.get("score", hit.get("embedding_score", 0))}] {hit["source"]}\n{hit["text"]}\n')
        else:
            print('Edge RAG / offline prototype. 終了: /exit')
            while True:
                try:
                    q = input('\n質問> ').strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if q.lower() in {'/exit', '/quit'}:
                    break
                if not q:
                    continue
                hits, retrieval_diagnostics = retrieve(store, q, 12, embedding_index)
                result = answer_with_pipeline(
                    q, hits, generator,
                    force_generation=False,
                    prefer_evidence_assembly=True,
                    continuation=True, max_continuations=2,
                )
                answer = result["answer"]
                store.log('user', q)
                store.log('assistant', answer)
                print(f'\n[{result["status"]}] {answer}')
                rounds = result.get("generation_rounds", [])
                print(f'[generation] calls={len(rounds) if isinstance(rounds, list) else 0} / '
                      f'continuations={max(0, len(rounds)-1) if isinstance(rounds, list) else 0}')
                print(f'[retrieval] {retrieval_diagnostics.get("latency_ms", 0)} ms / '
                      f'{retrieval_diagnostics.get("result_count", 0)} candidates')
    finally:
        store.close()


if __name__ == '__main__':
    main()
