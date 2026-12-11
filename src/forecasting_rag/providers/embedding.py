"""Batch embeddings with ordered, finite vector results."""
import math
from .base import Provider


class EmbeddingProvider(Provider):
    def embed(self, texts, *, dimensions=None):
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('Embedding input must contain nonempty strings')
        payload = {'input': texts, 'encoding_format': 'float'}
        if dimensions is not None:
            payload['dimensions'] = dimensions

        def validate(vectors):
            if len(vectors) != len(texts) or not vectors:
                raise ValueError('Embedding count mismatch')
            width = len(vectors[0])
            if not width or (dimensions is not None and width != dimensions):
                raise ValueError('Embedding dimension mismatch')
            if any(len(v) != width or any(not isinstance(x, (int, float)) or not math.isfinite(x)
                                         for x in v) for v in vectors):
                raise ValueError('Invalid embedding vectors')
            return vectors

        return self.request('embeddings', payload, validator=validate)

    def parse(self, raw):
        rows = sorted(raw['data'], key=lambda row: row['index'])
        if [row['index'] for row in rows] != list(range(len(rows))):
            raise ValueError('Invalid embedding indices')
        return [row['embedding'] for row in rows]
