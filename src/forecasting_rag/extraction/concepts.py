"""Extract paper-local concepts, then resolve IDs and exact source support."""
from copy import deepcopy
import json
from ..models import RawConcept, ATTRIBUTE_TYPES, stable_id, to_dict
from .validation import locate_evidence, validate_record


def evidence_schema():
    return {'type': 'array', 'minItems': 1, 'items': {
        'type': 'object', 'additionalProperties': False,
        'required': ['paragraph_id', 'quote'],
        'properties': {'paragraph_id': {'type': 'string'},
                       'quote': {'type': 'string', 'minLength': 1}}}}


def concept_response_schema(stored_schema):
    definitions = deepcopy(stored_schema['definitions'])
    concept = definitions['RawConcept']
    concept['properties'].pop('paper_id')
    concept['required'].remove('paper_id')
    concept['properties']['evidence'] = evidence_schema()
    for name in ATTRIBUTE_TYPES.values():
        attributes = definitions[name.__name__]
        attributes['required'] = list(attributes['properties'])
    for key in ('id', 'name', 'description'):
        concept['properties'][key]['minLength'] = 1
    return {'type': 'object', 'additionalProperties': False, 'required': ['concepts'],
            'properties': {'concepts': {'type': 'array', 'items': {'$ref': '#/definitions/RawConcept'}}},
            'definitions': definitions}


def request_concepts(artifact, provider, prompt, schema, max_output_tokens):
    payload = {'paper': artifact['paper'], 'sections': artifact['sections'],
               'paragraphs': artifact['paragraphs']}
    return provider.generate(prompt, json.dumps(payload, ensure_ascii=False), schema,
                             max_output_tokens=max_output_tokens)


def resolve_concepts(response, artifact, extraction_version, stored_schema):
    paper_id = artifact['paper']['id']
    paragraphs = {p['id']: p for p in artifact['paragraphs']}
    diagnostics, concepts, local_to_global = [], [], {}
    ids = [item['id'] for item in response['concepts']]
    if len(ids) != len(set(ids)):
        raise ValueError('Concept extraction contains duplicate local IDs')
    for item in response['concepts']:
        evidence = locate_evidence(item['evidence'], paragraphs, paper_id, diagnostics, item['id'])
        if not evidence:
            diagnostics.append({'owner': item['id'], 'issue': 'concept_omitted_no_located_evidence'})
            continue
        concept_id = stable_id('raw', paper_id, extraction_version, item['category'], item['id'])
        attributes = ATTRIBUTE_TYPES[item['category']](**item['attributes'])
        concept = RawConcept(concept_id, paper_id, item['category'], item['name'],
                             item['description'], attributes, evidence)
        validate_record(to_dict(concept), stored_schema)
        concepts.append(concept)
        local_to_global[item['id']] = concept_id
    return concepts, local_to_global, diagnostics
