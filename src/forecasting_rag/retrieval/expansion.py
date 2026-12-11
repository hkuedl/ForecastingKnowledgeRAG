"""Single-hop expansion from the initial C0 and V0 only."""
from dataclasses import dataclass, field
from ..models import ScoredItem


@dataclass
class ExpansionResult:
    concept_ids: list[str] = field(default_factory=list)
    chunks: list[ScoredItem] = field(default_factory=list)
    text_to_graph_links: list[dict] = field(default_factory=list)
    graph_to_text_links: list[dict] = field(default_factory=list)


def expand_evidence(text, graph, store, *, text_to_graph=True, graph_to_text=True, include_normalized=True):
    chunk_ids = [item.id for item in text.fused]
    concept_scores = {item.id: item.score for item in graph.ranked}
    # Two independent lookups; expanded results never become new lookup inputs.
    from_text = store.chunk_to_concepts(chunk_ids) if text_to_graph else []
    from_graph = store.concept_to_chunks(concept_scores) if graph_to_text else []
    if not include_normalized:
        from_text = [link for link in from_text if link["concept_id"] == link["raw_concept_id"]]
        from_graph = [link for link in from_graph if link["concept_id"] == link["raw_concept_id"]]
    scores = {}
    for link in from_graph:
        chunk_id = link['chunk_id']
        score = concept_scores[link['concept_id']]
        scores[chunk_id] = max(scores.get(chunk_id, 0.0), score)
    ranked = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return ExpansionResult(sorted({link['concept_id'] for link in from_text}),
                           [ScoredItem(chunk_id, scores[chunk_id], rank)
                            for rank, chunk_id in enumerate(ranked, 1)], from_text, from_graph)
