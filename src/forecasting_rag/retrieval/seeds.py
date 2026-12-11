"""Category-constrained semantic seeds for concept-graph personalization."""
from dataclasses import dataclass, field
import os
from ..models import to_dict


@dataclass
class SeedResult:
    personalization: dict[str, float] = field(default_factory=dict)
    raw_scores: dict[str, float] = field(default_factory=dict)
    matches: list[dict] = field(default_factory=list)
    embedding_calls: list[dict] = field(default_factory=list)


def generate_seeds(concept_queries, index, provider, *, top_k=5, batch_size=64):
    result = SeedResult()
    if index is None or not concept_queries:
        return result
    categories = {record['category'] for record in index.records.values()}
    queries = [(i, query) for i, query in enumerate(concept_queries) if query.category in categories]
    if not queries:
        return result
    settings, metadata = provider.settings, index.dense.metadata
    base_url = os.environ.get(settings['base_url_env'], 'https://api.openai.com/v1').rstrip('/')
    if (metadata['configured_model'] != settings['model'] or metadata['provider'] != settings['provider']
            or metadata['base_url'] != base_url):
        raise ValueError('Seed embedding provider differs from indexed concept embeddings')
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        response = provider.embed([query.text for _, query in batch])
        if response.model != metadata['returned_model']:
            raise ValueError('Seed embedding returned a different model from the concept index')
        result.embedding_calls.append({'model': response.model, 'usage': response.usage,
                                       'cached': response.cached, 'request_id': response.request_id})
        for (query_index, query), vector in zip(batch, response.data):
            matches = index.search(vector, query.category, top_k)
            result.matches.append({'query_index': query_index, 'query': to_dict(query),
                                   'matches': [to_dict(item) for item in matches]})
            for match in matches:
                result.raw_scores[match.id] = result.raw_scores.get(match.id, 0.0) + max(0.0, match.score)
    total = sum(result.raw_scores.values())
    if total > 0:
        result.personalization = {node_id: score / total for node_id, score in result.raw_scores.items() if score > 0}
    return result
