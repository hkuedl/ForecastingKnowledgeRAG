"""Validate paper-local graph inputs before opening a replacement transaction."""
from ..models import DOMAIN_RELATIONS
from ..extraction.validation import validate_record


def validate_initial_records(ingestion, extraction, concept_schema, relation_schema):
    paper = ingestion['paper']
    paper_id = paper['id']
    if extraction['paper_id'] != paper_id or extraction['source_sha256'] != paper['source_sha256']:
        raise ValueError('Extraction and ingestion refer to different paper sources')
    paragraphs = {p['id']: p for p in ingestion['paragraphs']}
    concepts = extraction['concepts']
    relations = extraction['relations']
    ids = [c['id'] for c in concepts]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate concept IDs within a paper')
    by_id = {c['id']: c for c in concepts}
    relation_ids, triples = set(), set()
    for concept in concepts:
        validate_record(concept, concept_schema)
        if concept['paper_id'] != paper_id:
            raise ValueError('Concept belongs to another paper')
        validate_evidence(concept['evidence'], paragraphs, paper_id)
    for relation in relations:
        validate_record(relation, relation_schema)
        triple = (relation['source_id'], relation['relation'], relation['target_id'])
        if relation['id'] in relation_ids or triple in triples:
            raise ValueError('Duplicate domain relation')
        relation_ids.add(relation['id'])
        triples.add(triple)
        if relation['kind'] != 'domain' or relation['paper_id'] != paper_id:
            raise ValueError('Initial extraction must contain paper-local domain relations only')
        source, _, target = triple
        if source not in by_id or target not in by_id:
            raise ValueError('Domain relation references an unknown concept')
        if (by_id[source]['category'], relation['relation'], by_id[target]['category']) not in DOMAIN_RELATIONS:
            raise ValueError('Domain relation has disallowed endpoint categories')
        validate_evidence(relation['evidence'], paragraphs, paper_id)
    return {'paper_id': paper_id, 'concepts': len(concepts), 'domain_relations': len(relations),
            'provenance_relations': len(concepts), 'evidence_references_valid': True}


def validate_evidence(evidence, paragraphs, paper_id):
    if not evidence:
        raise ValueError('Graph concepts and domain relations require evidence')
    for span in evidence:
        if span['paper_id'] != paper_id or not span['quote'].strip():
            raise ValueError('Invalid evidence paper or quote')
        referenced = [paragraphs[pid] for pid in span.get('paragraph_ids', [])]
        if not referenced:
            raise ValueError('Evidence must reference a source paragraph')
        start, end = span.get('start'), span.get('end')
        if start is None or end is None or end - start != len(span['quote']):
            raise ValueError('Evidence requires located source offsets')
        matching = [p for p in referenced if p['start'] <= start < end <= p['end']
                    and p['text'][start - p['start']:end - p['start']] == span['quote']]
        if not matching or span['pages'] != sorted({page for p in matching for page in p['pages']}):
            raise ValueError('Evidence offsets, quote or pages do not match source paragraphs')


def validate_mapping(chunks, raw_concepts, groups, links):
    import math
    from collections import Counter
    chunk_by_id = {c.id: c for c in chunks}
    raw = {c['id']: c for c in raw_concepts}
    if len(chunk_by_id) != len(chunks):
        raise ValueError('Duplicate chunk IDs')
    membership = {}
    for group in groups:
        for member in group['member_ids']:
            if member not in raw or member in membership or raw[member]['category'] != group['category']:
                raise ValueError('Invalid normalized membership')
            membership[member] = group['id']
    if set(membership) != set(raw):
        raise ValueError('Every raw concept needs a normalized membership')
    seen, direct = set(), {}
    for link in links:
        key = (link['chunk_id'], link['concept_id'], link['raw_concept_id'])
        if key in seen:
            raise ValueError('Duplicate chunk-concept mapping')
        seen.add(key)
        chunk = chunk_by_id[link['chunk_id']]
        concept = raw[link['raw_concept_id']]
        if link['paper_id'] != chunk.paper_id or concept['paper_id'] != chunk.paper_id:
            raise ValueError('Mappings must retain the original source paper')
        inherited = link['concept_id'] != link['raw_concept_id']
        if inherited and (membership[concept['id']] != link['concept_id'] or link['link_method'] != 'inherited'):
            raise ValueError('Invalid inherited mapping')
        if not inherited:
            if link['link_method'] not in {'source_span', 'quote', 'semantic'}:
                raise ValueError('Invalid raw mapping method')
            direct[(chunk.id, concept['id'])] = link
        if link['validation_status'] not in {'located', 'verified', 'candidate'}:
            raise ValueError('Unknown link validation status')
        if link['link_method'] == 'semantic' and link['validation_status'] != 'candidate':
            raise ValueError('Semantic matches must remain candidates')
        if link['validation_status'] == 'candidate':
            similarity = link['similarity']
            if similarity is None or not math.isfinite(similarity):
                raise ValueError('Candidate links require a finite similarity score')
        else:
            if not link['evidence']:
                raise ValueError('Located links require exact chunk support')
            for span in link['evidence']:
                if span['paper_id'] != chunk.paper_id:
                    raise ValueError('Link evidence references another paper')
                if not any(s.start is not None and s.end is not None and
                           span['start'] is not None and span['end'] is not None and
                           s.start <= span['start'] < span['end'] <= s.end and
                           s.quote[span['start'] - s.start:span['end'] - s.start] == span['quote'] and
                           span['pages'] == s.pages and span['paragraph_ids'] == s.paragraph_ids
                           for s in chunk.spans):
                    raise ValueError('Link evidence does not occur in its chunk spans')
    for link in links:
        if link['link_method'] == 'inherited':
            parent = direct[(link['chunk_id'], link['raw_concept_id'])]
            if any(link[key] != parent[key] for key in ('validation_status', 'evidence', 'similarity')):
                raise ValueError('Inherited links must preserve evidence and validation state')
    linked = {link['raw_concept_id'] for link in links}
    located = {link['raw_concept_id'] for link in links if link['validation_status'] in {'located', 'verified'}}
    return {'chunks': len(chunks), 'raw_concepts': len(raw), 'links': len(links),
            'raw_links': len(direct), 'inherited_links': len(links) - len(direct),
            'links_by_status': dict(Counter(link['validation_status'] for link in links)),
            'unlinked_concept_ids': sorted(set(raw) - linked),
            'candidate_only_concept_ids': sorted(linked - located), 'references_valid': True}
