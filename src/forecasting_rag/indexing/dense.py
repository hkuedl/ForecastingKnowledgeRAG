"""Cosine retrieval over a small persistent NumPy matrix."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from ..models import ScoredItem


class DenseIndex:
    def __init__(self, ids, vectors, metadata=None):
        self.ids = list(ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors.ndim != 2 or len(self.ids) != len(self.vectors):
            raise ValueError('Expected one vector per indexed ID')
        if not np.isfinite(self.vectors).all() or self.vectors.shape[1] == 0:
            raise ValueError('Expected finite nonempty embedding vectors')
        if np.any(np.linalg.norm(self.vectors, axis=1) == 0):
            raise ValueError('Zero embedding vector cannot support cosine retrieval')
        self.metadata = dict(metadata or {})

    @classmethod
    def build(cls, chunks, provider, batch_size=64, normalize=True):
        if not chunks:
            raise ValueError('No chunks to embed')
        vectors, returned_models = [], set()
        for start in range(0, len(chunks), batch_size):
            result = provider.embed([c.text for c in chunks[start:start + batch_size]])
            vectors.extend(result.data)
            returned_models.add(result.model)
        if len(returned_models) != 1:
            raise ValueError('Embedding batches returned different models')
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError('Zero embedding vector cannot support cosine retrieval')
        if normalize:
            matrix = matrix / norms
        settings = provider.settings
        base_url = os.environ.get(settings['base_url_env'], 'https://api.openai.com/v1').rstrip('/')
        metadata = {'provider': settings['provider'], 'base_url': base_url,
                    'configured_model': settings['model'], 'returned_model': next(iter(returned_models)),
                    'dimension': int(matrix.shape[1]), 'normalized': normalize}
        return cls([c.id for c in chunks], matrix, metadata)

    def search(self, query_vector, top_k=30):
        query = np.asarray(query_vector, dtype=np.float32)
        if query.shape != (self.vectors.shape[1],) or not np.isfinite(query).all():
            raise ValueError('Query embedding dimension or values do not match the index')
        norm = np.linalg.norm(query)
        if norm == 0 or top_k <= 0:
            return []
        norms = np.linalg.norm(self.vectors, axis=1)
        scores = (self.vectors @ query) / (norms * norm)
        order = sorted(range(len(self.ids)), key=lambda i: (-float(scores[i]), self.ids[i]))[:top_k]
        return [ScoredItem(self.ids[i], float(scores[i]), rank) for rank, i in enumerate(order, 1)]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, ids=np.asarray(self.ids, dtype=str), vectors=self.vectors,
                                    metadata=np.asarray(json.dumps(self.metadata)))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['ids'].tolist(), data['vectors'], json.loads(str(data['metadata'])))
