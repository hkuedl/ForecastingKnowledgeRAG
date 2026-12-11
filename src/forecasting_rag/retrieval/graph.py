"""Concept-only graph retrieval with seed matching and relation-aware PPR."""
from dataclasses import dataclass, field
from pathlib import Path
from ..models import ScoredItem
from ..knowledge.storage import GraphStore
from ..indexing.concepts import ConceptIndex
from ..runtime.artifacts import read_json
from .seeds import SeedResult, generate_seeds
from .ppr import PPRResult, personalized_pagerank


@dataclass
class GraphRetrievalResult:
    seeds: SeedResult
    ppr: PPRResult
    ranked: list[ScoredItem] = field(default_factory=list)
    raw_concepts: list[dict] = field(default_factory=list)
    normalized_concepts: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)
    diagnostics: list[dict] = field(default_factory=list)


class GraphRetriever:
    def __init__(self, nodes, edges, index, provider, settings, embedding_batch_size=64):
        self.nodes = {node['id']: node for node in nodes}
        self.edges, self.index, self.provider, self.settings = edges, index, provider, settings
        self.embedding_batch_size = embedding_batch_size
        if len(self.nodes) != len(nodes):
            raise ValueError('Duplicate concept nodes')
        if index is not None and set(index.records) != set(self.nodes):
            raise ValueError('Graph concepts differ from indexed concepts')
        if index is None and self.nodes:
            raise ValueError('Nonempty graph requires a concept index')
        if index is not None:
            for node in nodes:
                record = index.records[node['id']]
                if any(record[key] != node[key] for key in ('kind', 'category', 'name', 'description')):
                    raise ValueError('Concept index is stale relative to the graph')

    @classmethod
    def load(cls, run_dir, provider, settings, embedding_batch_size=64, include_normalized=True):
        run_dir = Path(run_dir)
        database = run_dir / 'knowledge/graph.sqlite'
        if not database.exists():
            raise ValueError('Knowledge graph database is missing')
        with GraphStore(database) as graph:
            records = graph.nodes('raw') + (graph.nodes('normalized') if include_normalized else [])
            ids = {record['id'] for record in records}
            nodes = [{**record['data'], 'id': record['id'], 'kind': record['kind']} for record in records]
            edges = [record['data'] for record in graph.edges()
                     if record['source_id'] in ids and record['target_id'] in ids
                     and record['kind'] in {'domain', 'normalization'}]
        directory = run_dir / 'indexes/concepts'
        manifest = read_json(directory / 'manifest.json')
        index = ConceptIndex.load(directory) if manifest['concept_count'] else None
        if index is not None and not include_normalized:
            ids = [node['id'] for node in nodes]
            positions = {node_id: i for i, node_id in enumerate(index.dense.ids)}
            from ..indexing.dense import DenseIndex
            index = ConceptIndex(DenseIndex(ids, index.dense.vectors[[positions[i] for i in ids]],
                                             index.dense.metadata), [index.records[i] for i in ids]) if ids else None
        return cls(nodes, edges, index, provider, settings, embedding_batch_size)

    def retrieve(self, analysis):
        settings = self.settings
        seeds = generate_seeds(analysis.concept_queries, self.index, self.provider,
                               top_k=settings['seed_top_k_per_concept'], batch_size=self.embedding_batch_size)
        ppr = personalized_pagerank(self.nodes, self.edges, seeds.personalization, analysis.relation_queries,
                                    alpha=settings['ppr_alpha'], relation_lambda=settings['relation_lambda'],
                                    tolerance=settings['ppr_tolerance'], max_iterations=settings['ppr_max_iterations'])
        ranked_ids = sorted((node_id for node_id, score in ppr.scores.items() if score > 0),
                            key=lambda node_id: (-ppr.scores[node_id], node_id))[:settings['graph_initial_top_k']]
        selected = set(ranked_ids)
        raw = [{key: value for key, value in self.nodes[node_id].items() if key != 'kind'}
               for node_id in ranked_ids if self.nodes[node_id]['kind'] == 'raw']
        normalized = [{key: value for key, value in self.nodes[node_id].items() if key != 'kind'}
                      for node_id in ranked_ids if self.nodes[node_id]['kind'] == 'normalized']
        relations = [edge for edge in self.edges if edge['source_id'] in selected and edge['target_id'] in selected]
        diagnostics = [] if ppr.converged else [{'issue': 'ppr_iteration_limit', 'residual': ppr.residual}]
        return GraphRetrievalResult(seeds, ppr,
                                   [ScoredItem(node_id, ppr.scores[node_id], rank)
                                    for rank, node_id in enumerate(ranked_ids, 1)],
                                   raw, normalized, relations, diagnostics)
