"""Relation-weighted directed PPR using sparse edge arrays, never an N x N matrix."""
from dataclasses import dataclass, field
from collections import Counter
import numpy as np


@dataclass
class PPRResult:
    scores: dict[str, float] = field(default_factory=dict)
    iterations: int = 0
    converged: bool = True
    residual: float = 0.0
    probability_mass: float = 0.0
    node_count: int = 0
    edge_count: int = 0
    dangling_count: int = 0
    matched_edge_count: int = 0
    matched_relations: dict[str, int] = field(default_factory=dict)
    skipped_reason: str | None = None


def build_transition(nodes, edges, relation_queries, relation_lambda):
    ids = sorted(nodes)
    positions = {node_id: i for i, node_id in enumerate(ids)}
    intent = {(q.source_category, q.relation, q.target_category) for q in relation_queries}
    sources, targets, weights, matched = [], [], [], Counter()
    for edge in edges:
        source, target = edge['source_id'], edge['target_id']
        if source not in positions or target not in positions:
            raise ValueError('Propagation edges must have concept endpoints')
        triple = (nodes[source]['category'], edge['relation'], nodes[target]['category'])
        relevant = triple in intent
        sources.append(positions[source])
        targets.append(positions[target])
        weights.append(1.0 + relation_lambda if relevant else 1.0)
        if relevant:
            matched['|'.join(triple)] += 1
    sources = np.asarray(sources, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    outgoing = np.bincount(sources, weights=weights, minlength=len(ids))
    probabilities = weights / outgoing[sources] if len(sources) else weights
    # Parallel typed edges remain separate contributions; scatter-add sums W(u,v).
    return ids, sources, targets, probabilities, outgoing == 0, dict(matched)


def personalized_pagerank(nodes, edges, personalization, relation_queries=(), *, alpha=0.85,
                          relation_lambda=1.0, tolerance=1e-8, max_iterations=200):
    if not 0 < alpha < 1 or relation_lambda < 0 or tolerance <= 0 or max_iterations < 1:
        raise ValueError('Invalid PPR parameters')
    if not nodes or not personalization or sum(personalization.values()) <= 0:
        return PPRResult(node_count=len(nodes), edge_count=len(edges), skipped_reason='empty_seed')
    if any(node_id not in nodes or not np.isfinite(score) or score < 0
           for node_id, score in personalization.items()):
        raise ValueError('Seed scores must be finite nonnegative concept weights')
    ids, source, target, probability, dangling, matched = build_transition(
        nodes, edges, relation_queries, relation_lambda)
    seed = np.asarray([personalization.get(node_id, 0.0) for node_id in ids], dtype=np.float64)
    seed /= seed.sum()
    scores = seed.copy()
    converged, residual = False, float('inf')
    for iteration in range(1, max_iterations + 1):
        propagated = np.bincount(target, weights=scores[source] * probability, minlength=len(ids))
        propagated += scores[dangling].sum() * seed
        updated = (1 - alpha) * seed + alpha * propagated
        residual = float(np.abs(updated - scores).sum())
        scores = updated
        if residual <= tolerance:
            converged = True
            break
    return PPRResult(dict(zip(ids, map(float, scores))), iteration, converged, residual,
                     float(scores.sum()), len(ids), len(edges), int(dangling.sum()),
                     sum(matched.values()), matched)
