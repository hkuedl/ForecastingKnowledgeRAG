"""Text indexing stage: per-paper checkpoints, then corpus-wide indexes."""
import numpy as np
from ..ingestion.chunking import chunk_document
from ..models import Chunk, EvidenceSpan, stable_id, to_dict
from ..providers.embedding import EmbeddingProvider
from ..runtime.artifacts import read_json, write_json
from ..runtime.cache import ResponseCache
from ..runtime.logging import log_event
from .dense import DenseIndex
from .sparse import BM25Index


def load_chunks(path):
    return [Chunk(**{**row, 'spans': [EvidenceSpan(**span) for span in row['spans']]})
            for row in read_json(path)['chunks']]


def run_index_text(config, rows, progress, args):
    directory = config.path('corpus', 'run_dir')
    settings = config['indexing']
    provider = EmbeddingProvider(config['providers']['embedding'], ResponseCache(directory / 'cache'),
                                 directory / 'calls.jsonl')
    all_chunks, matrices, metadata = [], [], None
    for row in rows:
        paper_id = row['paper_id']
        stem = stable_id('paper', paper_id)
        ingestion = progress.state['items'].get(f'ingest:{paper_id}', {})
        if ingestion.get('status') != 'completed':
            raise ValueError(f'Run ingest first for paper {paper_id}')
        chunk_path = directory / 'chunks' / (stem + '.json')
        vector_path = directory / 'embeddings' / (stem + '.npz')
        if progress.start('index-text', paper_id, args.retry_failed):
            try:
                artifact = read_json(ingestion['artifact'])
                chunks = chunk_document(artifact, settings)
                dense = DenseIndex.build(chunks, provider, settings['embedding_batch_size'],
                                         settings['normalize_embeddings'])
                write_json(chunk_path, {'paper_id': paper_id,
                           'source_sha256': artifact['paper']['source_sha256'],
                           'section_paths': {s['id']: s['path'] for s in artifact['sections']},
                           'chunks': [to_dict(c) for c in chunks]})
                dense.save(vector_path)
                progress.finish('index-text', paper_id, artifact=str(chunk_path))
            except Exception as error:
                progress.finish('index-text', paper_id, error_type=type(error).__name__)
                raise RuntimeError(f'Text indexing failed for paper {paper_id} ({type(error).__name__})') from None
        chunks = load_chunks(chunk_path)
        dense = DenseIndex.load(vector_path)
        if metadata is not None and metadata != dense.metadata:
            raise ValueError('Per-paper embeddings have incompatible model metadata')
        metadata = dense.metadata
        all_chunks.extend(chunks)
        matrices.append(dense.vectors)
    item_id = stable_id('corpus', sorted(row['paper_id'] for row in rows))
    if not progress.start('index-text-build', item_id, args.retry_failed):
        return
    try:
        target = directory / 'indexes' / 'text'
        BM25Index.build(all_chunks, settings['bm25_k1'], settings['bm25_b']).save(target / 'bm25.json')
        DenseIndex([c.id for c in all_chunks], np.concatenate(matrices), metadata).save(target / 'dense.npz')
        manifest = {'paper_ids': [row['paper_id'] for row in rows], 'chunk_count': len(all_chunks),
                    'chunk_files': [str(directory / 'chunks' / (stable_id('paper', row['paper_id']) + '.json')) for row in rows],
                    'config_fingerprint': config.fingerprint, 'embedding': metadata}
        write_json(target / 'manifest.json', manifest)
        progress.finish('index-text-build', item_id, artifact=str(target / 'manifest.json'))
        log_event(directory / 'events.jsonl', 'text_indexed', papers=len(rows), chunks=len(all_chunks))
    except Exception as error:
        progress.finish('index-text-build', item_id, error_type=type(error).__name__)
        raise
