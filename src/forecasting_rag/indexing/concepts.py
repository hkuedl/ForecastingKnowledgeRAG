"""Name-description vectors and category-filtered search for concept nodes."""
from dataclasses import dataclass
from pathlib import Path
from ..models import ScoredItem, stable_id
from ..providers.embedding import EmbeddingProvider
from ..runtime.artifacts import read_json, write_json, fingerprint
from ..runtime.cache import ResponseCache
from ..knowledge.storage import GraphStore
from .dense import DenseIndex


@dataclass
class ConceptText:
    id: str
    text: str


def build_concept_index(concepts, provider, settings):
    records = [ConceptText(c['id'], c['name'] + '\n' + c['description']) for c in concepts]
    return DenseIndex.build(records, provider, settings['embedding_batch_size'], settings['normalize_embeddings'])


class ConceptIndex:
    def __init__(self, dense, records):
        self.dense = dense
        self.records = {c['id']: c for c in records}
        if set(dense.ids) != set(self.records):
            raise ValueError('Concept index and category records disagree')

    def search(self, query_vector, category, top_k=5):
        # Filter before returning ranks; raw and shared nodes are both eligible.
        result = [item for item in self.dense.search(query_vector, len(self.dense.ids))
                  if self.records[item.id]['category'] == category][:top_k]
        return [ScoredItem(item.id, item.score, rank) for rank, item in enumerate(result, 1)]

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        manifest = read_json(directory / 'manifest.json')
        if manifest['concept_count'] == 0:
            raise ValueError('Concept index is empty')
        return cls(DenseIndex.load(directory / 'dense.npz'), read_json(directory / 'concepts.json'))


def run_index_concepts(config, rows, progress, args):
    run_dir = config.path('corpus', 'run_dir')
    if not (run_dir / 'knowledge/graph.sqlite').exists():
        raise ValueError('Run assemble and normalize before index-concepts')
    corpus_id = stable_id('corpus', sorted(row['paper_id'] for row in rows))
    if progress.state['items'].get(f'normalize:{corpus_id}', {}).get('status') != 'completed':
        raise ValueError('Run normalize before index-concepts')
    if not progress.start('index-concepts', corpus_id, args.retry_failed):
        return
    target = run_dir / 'indexes/concepts'
    try:
        with GraphStore(run_dir / 'knowledge/graph.sqlite') as graph:
            nodes = graph.nodes('raw') + graph.nodes('normalized')
        records = [{'id': n['id'], 'category': n['category'], 'kind': n['kind'],
                    'name': n['data']['name'], 'description': n['data']['description']} for n in nodes]
        provider = EmbeddingProvider(config['providers']['embedding'], ResponseCache(run_dir / 'cache'),
                                     run_dir / 'calls.jsonl')
        metadata = None
        if records:
            index = build_concept_index(records, provider, config['indexing'])
            index.save(target / 'dense.npz')
            metadata = index.metadata
        write_json(target / 'concepts.json', records)
        write_json(target / 'manifest.json', {'concept_count': len(records),
                   'concept_fingerprint': fingerprint(records), 'embedding': metadata})
        progress.finish('index-concepts', corpus_id, artifact=str(target / 'manifest.json'))
    except Exception as error:
        progress.finish('index-concepts', corpus_id, error_type=type(error).__name__)
        raise RuntimeError(f'Concept indexing failed ({type(error).__name__})') from None
