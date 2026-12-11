"""Extract only evidence-supported domain relations between accepted local concepts."""
import json
from ..models import DOMAIN_RELATIONS, Relation, stable_id, to_dict
from .concepts import evidence_schema
from .validation import locate_evidence, validate_record


def relation_response_schema():
    return {'type': 'object', 'additionalProperties': False, 'required': ['relations'],
            'properties': {'relations': {'type': 'array', 'items': {
                'type': 'object', 'additionalProperties': False,
                'required': ['source_id', 'relation', 'target_id', 'evidence'],
                'properties': {'source_id': {'type': 'string'}, 'target_id': {'type': 'string'},
                               'relation': {'type': 'string', 'enum': ['evaluated_in', 'addresses', 'uses']},
                               'evidence': evidence_schema()}}}}}


def request_relations(artifact, concepts, local_to_global, provider, prompt, max_output_tokens):
    global_to_local = {global_id: local for local, global_id in local_to_global.items()}
    payload = {'paper_id': artifact['paper']['id'],
               'concepts': [{**to_dict(c), 'id': global_to_local[c.id]} for c in concepts],
               'allowed_relations': [list(t) for t in sorted(DOMAIN_RELATIONS)],
               'paragraphs': artifact['paragraphs']}
    return provider.generate(prompt, json.dumps(payload, ensure_ascii=False), relation_response_schema(),
                             max_output_tokens=max_output_tokens)


def resolve_relations(response, artifact, concepts, local_to_global, stored_schema):
    paper_id = artifact['paper']['id']
    paragraphs = {p['id']: p for p in artifact['paragraphs']}
    by_id = {c.id: c for c in concepts}
    relations, diagnostics = {}, []
    for index, item in enumerate(response['relations']):
        owner = f'relation:{index + 1}'
        source = local_to_global.get(item['source_id'])
        target = local_to_global.get(item['target_id'])
        if source is None or target is None:
            diagnostics.append({'owner': owner, 'issue': 'unknown_relation_endpoint',
                                'source_id': item['source_id'], 'target_id': item['target_id']})
            continue
        if (by_id[source].category, item['relation'], by_id[target].category) not in DOMAIN_RELATIONS:
            diagnostics.append({'owner': owner, 'issue': 'disallowed_relation_categories'})
            continue
        evidence = locate_evidence(item['evidence'], paragraphs, paper_id, diagnostics, owner)
        if not evidence:
            diagnostics.append({'owner': owner, 'issue': 'relation_omitted_no_located_evidence'})
            continue
        relation_id = stable_id('relation', source, item['relation'], target, paper_id)
        if relation_id in relations:
            existing = relations[relation_id].evidence
            known = {(e.start, e.end) for e in existing}
            existing.extend(e for e in evidence if (e.start, e.end) not in known)
        else:
            relation = Relation(relation_id, source, item['relation'], target, 'domain', paper_id, evidence)
            validate_record(to_dict(relation), stored_schema)
            relations[relation_id] = relation
    return list(relations.values()), diagnostics
