"""Sparse/dense text retrieval and reciprocal rank fusion."""
from dataclasses import dataclass, field
import os
from pathlib import Path
from ..models import Chunk, ScoredItem
from ..indexing import load_chunks
from ..indexing.sparse import BM25Index
from ..indexing.dense import DenseIndex
from ..runtime.artifacts import read_json


@dataclass
class TextRetrievalResult:
    query: str
    sparse: list[ScoredItem] = field(default_factory=list)
    dense: list[ScoredItem] = field(default_factory=list)
    fused: list[ScoredItem] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    query_embedding: dict = field(default_factory=dict)


def reciprocal_rank_fusion(rankings, *, k=60, top_k=20):
    if k < 0:
        raise ValueError('RRF smoothing constant must be nonnegative')
    scores = {}
    for ranking in rankings:
        for item in ranking:
            scores[item.id] = scores.get(item.id, 0.0) + 1 / (k + item.rank)
    ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:top_k]
    return [ScoredItem(chunk_id, scores[chunk_id], rank) for rank, chunk_id in enumerate(ids, 1)]


class TextRetriever:
    def __init__(self, sparse, dense, chunks, provider, settings, section_paths=None):
        self.sparse, self.dense, self.provider, self.settings = sparse, dense, provider, settings
        self.chunks = {c.id: c for c in chunks}
        self.section_paths = section_paths or {}
        if len(self.chunks) != len(chunks) or set(sparse.ids) != set(self.chunks):
            raise ValueError('Sparse index and chunk records disagree')
        if dense is not None and set(dense.ids) != set(self.chunks):
            raise ValueError('Dense index and chunk records disagree')

    @classmethod
    def load(cls, directory, provider, settings):
        directory = Path(directory)
        manifest = read_json(directory / 'manifest.json')
        chunks, section_paths = [], {}
        for path in manifest['chunk_files']:
            path = Path(path)
            if not path.is_absolute():
                path = directory / path
            chunks.extend(load_chunks(path))
            section_paths.update(read_json(path).get('section_paths', {}))
        if len(chunks) != manifest['chunk_count']:
            raise ValueError('Text manifest chunk count does not match its records')
        dense = DenseIndex.load(directory / 'dense.npz') if chunks else None
        return cls(BM25Index.load(directory / 'bm25.json'), dense, chunks, provider, settings, section_paths)

    def retrieve(self, query):
        if not query.strip() or not self.chunks:
            return TextRetrievalResult(query)
        settings = self.settings
        sparse = self.sparse.search(query, settings['sparse_top_k'])
        dense, embedding_metadata = [], {}
        if self.dense is not None:
            metadata = self.dense.metadata
            provider = self.provider.settings
            base_url = os.environ.get(provider['base_url_env'], 'https://api.openai.com/v1').rstrip('/')
            if (metadata['configured_model'] != provider['model'] or metadata['provider'] != provider['provider']
                    or metadata['base_url'] != base_url):
                raise ValueError('Query embedding provider differs from indexed embeddings')
            result = self.provider.embed([query])
            if result.model != metadata['returned_model']:
                raise ValueError('Query embedding returned a different model from the index')
            dense = self.dense.search(result.data[0], settings['dense_top_k'])
            embedding_metadata = {'model': result.model, 'usage': result.usage,
                                  'cached': result.cached, 'request_id': result.request_id}
        fused = reciprocal_rank_fusion([sparse, dense], k=settings['rrf_k'],
                                       top_k=settings['text_initial_top_k'])
        return TextRetrievalResult(query, sparse, dense, fused,
                                   [self.chunks[item.id] for item in fused], embedding_metadata)
