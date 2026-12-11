"""Separate branch limits, then ID deduplication and evidence-bundle assembly."""
import json
from ..models import (ATTRIBUTE_TYPES, Chunk, ChunkConceptLink, EvidenceBundle, EvidenceSpan,
                      NormalizedConcept, Paper, RawConcept, Relation)


def integrate_evidence(analysis, text, graph, expansion, store, settings, section_paths=None):
    text_ids = [item.id for item in text.fused[:settings['text_evidence_limit']]]
    graph_ids = [item.id for item in expansion.chunks[:settings['graph_evidence_limit']]]
    chunk_ids = list(dict.fromkeys(text_ids + graph_ids))
    concept_ids = {item.id for item in graph.ranked} | set(expansion.concept_ids)
    chunks = []
    for chunk_id in chunk_ids:
        row = store.connection.execute('SELECT data_json FROM chunks WHERE id=?', (chunk_id,)).fetchone()
        if row is None:
            raise ValueError('Selected text evidence is missing from mapped chunks')
        data = json.loads(row[0])
        chunks.append(Chunk(**{**data, 'spans': [EvidenceSpan(**s) for s in data['spans']]}))
    raw, normalized = [], []
    for node in store.nodes():
        if node['id'] not in concept_ids:
            continue
        data = node['data']
        if node['kind'] == 'raw':
            raw.append(RawConcept(**{**data, 'attributes': ATTRIBUTE_TYPES[data['category']](**data['attributes']),
                                     'evidence': [EvidenceSpan(**s) for s in data['evidence']]}))
        elif node['kind'] == 'normalized':
            normalized.append(NormalizedConcept(**data))
    if {c.id for c in raw + normalized} != concept_ids:
        raise ValueError('Expanded concepts are missing from the graph')
    relations = [Relation(**{**edge['data'], 'evidence': [EvidenceSpan(**s) for s in edge['data']['evidence']]})
                 for edge in store.edges() if edge['source_id'] in concept_ids and edge['target_id'] in concept_ids
                 and edge['kind'] in {'domain', 'normalization'}]
    links = [ChunkConceptLink(**{**link, 'evidence': [EvidenceSpan(**s) for s in link['evidence']]})
             for link in store.links(chunk_ids=chunk_ids) if link['concept_id'] in concept_ids]
    paper_ids = {c.paper_id for c in chunks} | {c.paper_id for c in raw} | {r.paper_id for r in relations if r.paper_id}
    papers = [Paper(**json.loads(row['data_json'])) for row in store.connection.execute('SELECT * FROM papers')
              if row['paper_id'] in paper_ids]
    origins = {chunk_id: [branch for branch, ids in [('text', text_ids), ('graph', graph_ids)] if chunk_id in ids]
               for chunk_id in chunk_ids}
    paths = {c.section_id: (section_paths or {}).get(c.section_id, []) for c in chunks}
    bundle = EvidenceBundle(analysis, chunks, raw, normalized, relations, links, papers, origins, paths)
    selection = {'text_selected_ids': text_ids, 'graph_selected_ids': graph_ids,
                 'final_chunk_ids': chunk_ids, 'final_concept_ids': sorted(concept_ids),
                 'duplicates_removed': len(text_ids) + len(graph_ids) - len(chunk_ids),
                 'overflow_policy': 'error_without_additional_pruning'}
    return bundle, selection
