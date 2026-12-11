"""Batched LLM pair decisions with local context and persisted responses."""
from dataclasses import asdict
import json
from ..runtime.artifacts import fingerprint, write_json
from .candidates import pair_id

DECISION_SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['decisions'],
    'properties': {'decisions': {'type': 'array', 'items': {
        'type': 'object', 'additionalProperties': False,
        'required': ['pair_id', 'status', 'canonical_name', 'description', 'reason'],
        'properties': {'pair_id': {'type': 'string'},
                       'status': {'type': 'string', 'enum': ['equivalent', 'distinct', 'uncertain']},
                       'canonical_name': {'type': ['string', 'null']},
                       'description': {'type': ['string', 'null']},
                       'reason': {'type': 'string', 'minLength': 1}}}}}}


class PairAdjudicator:
    def __init__(self, concepts, domain_edges, provider, prompt, directory,
                 batch_size=10, max_output_tokens=16000):
        self.concepts = {c['id']: c for c in concepts}
        self.provider, self.prompt = provider, prompt
        self.directory = directory
        self.batch_size, self.max_output_tokens = batch_size, max_output_tokens
        self.decisions = {}
        self.context = {c['id']: [] for c in concepts}
        for edge in domain_edges:
            for node, neighbor, direction in [(edge['source_id'], edge['target_id'], 'out'),
                                               (edge['target_id'], edge['source_id'], 'in')]:
                if node in self.context and neighbor in self.concepts:
                    other = self.concepts[neighbor]
                    self.context[node].append({'direction': direction, 'relation': edge['relation'],
                                               'category': other['category'], 'name': other['name'],
                                               'description': other['description']})

    def _concept(self, concept_id):
        return {**self.concepts[concept_id], 'local_relations': self.context[concept_id]}

    def judge(self, pairs):
        pending = {}
        for left, right in pairs:
            if left == right or self.concepts[left]['category'] != self.concepts[right]['category']:
                raise ValueError('Only distinct same-category concepts may be adjudicated')
            left, right = sorted((left, right))
            key = pair_id(left, right)
            if key not in self.decisions:
                pending[key] = (left, right)
        items = sorted(pending.items())
        for start in range(0, len(items), self.batch_size):
            batch = items[start:start + self.batch_size]
            payload = {'pairs': [{'pair_id': key, 'left': self._concept(left),
                                  'right': self._concept(right)} for key, (left, right) in batch]}
            batch_key = fingerprint({'prompt': self.prompt, 'schema': DECISION_SCHEMA, 'payload': payload})
            result = self.provider.generate(self.prompt, json.dumps(payload, ensure_ascii=False),
                                            DECISION_SCHEMA, max_output_tokens=self.max_output_tokens)
            write_json(self.directory / 'responses' / f'{batch_key}.json',
                       {'request': payload, 'response': asdict(result)})
            decisions = result.data['decisions']
            expected = {key for key, _ in batch}
            if len(decisions) != len(expected) or {d['pair_id'] for d in decisions} != expected:
                raise ValueError('Normalization must return exactly one decision per requested pair')
            for decision in decisions:
                if decision['status'] == 'equivalent':
                    if not (decision['canonical_name'] or '').strip() or not (decision['description'] or '').strip():
                        raise ValueError('Equivalent concepts require a shared name and description')
                elif decision['canonical_name'] is not None or decision['description'] is not None:
                    raise ValueError('Distinct/uncertain decisions must not introduce shared identities')
            self.decisions.update({d['pair_id']: d for d in decisions})
            write_json(self.directory / 'decisions.json', list(self.decisions.values()))
