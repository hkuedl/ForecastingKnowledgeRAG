"""Rewrite contextual questions and parse retrieval targets without answering them."""
from dataclasses import asdict
import json
from ..models import (ATTRIBUTE_TYPES, DOMAIN_RELATIONS, ConceptQuery, QueryAnalysis,
                      RelationQuery)
from ..runtime.artifacts import write_json

REWRITE_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['rewritten_query', 'task', 'constraints'],
    'properties': {'rewritten_query': {'type': 'string', 'minLength': 1},
                   'task': {'type': 'string', 'enum': ['qa', 'recommendation']},
                   'constraints': {'type': 'object', 'additionalProperties': {'type': 'string'}}}}
PARSE_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['concept_queries', 'relation_queries'],
    'properties': {
        'concept_queries': {'type': 'array', 'items': {
            'type': 'object', 'additionalProperties': False, 'required': ['text', 'category'],
            'properties': {'text': {'type': 'string', 'minLength': 1},
                           'category': {'type': 'string', 'enum': list(ATTRIBUTE_TYPES)}}}},
        'relation_queries': {'type': 'array', 'items': {'oneOf': [
            {'type': 'object', 'additionalProperties': False,
             'required': ['source_category', 'relation', 'target_category'],
             'properties': {'source_category': {'const': source}, 'relation': {'const': relation},
                            'target_category': {'const': target}}}
            for source, relation, target in sorted(DOMAIN_RELATIONS)]}}}}


def validate_history(history):
    if not isinstance(history, list):
        raise ValueError('History must be a JSON array of user/assistant messages')
    for turn in history:
        if (not isinstance(turn, dict) or set(turn) != {'role', 'content'}
                or turn['role'] not in {'user', 'assistant'} or not isinstance(turn['content'], str)):
            raise ValueError('Each history message requires user/assistant role and string content')
    return history


def rewrite_query(question, history, provider, prompt, *, task='auto', max_output_tokens=4000,
                  artifact_dir=None):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Question cannot be empty')
    if task not in {'auto', 'qa', 'recommendation'}:
        raise ValueError('Unknown query task')
    validate_history(history)
    payload = {'question': question, 'history': history, 'requested_task': task}
    result = provider.generate(prompt, json.dumps(payload, ensure_ascii=False), REWRITE_SCHEMA,
                               max_output_tokens=max_output_tokens)
    if artifact_dir is not None:
        write_json(artifact_dir / 'rewrite_response.json', asdict(result))
    data = result.data
    rewritten = data['rewritten_query'].strip()
    if not rewritten:
        raise ValueError('Query rewriting returned empty text')
    return QueryAnalysis(question, rewritten, data['task'] if task == 'auto' else task,
                         constraints=data['constraints'])


def parse_query(analysis, provider, prompt, *, max_output_tokens=4000, artifact_dir=None):
    payload = {'rewritten_query': analysis.rewritten_query, 'constraints': analysis.constraints,
               'task': analysis.task}
    result = provider.generate(prompt, json.dumps(payload, ensure_ascii=False), PARSE_SCHEMA,
                               max_output_tokens=max_output_tokens)
    if artifact_dir is not None:
        write_json(artifact_dir / 'parse_response.json', asdict(result))
    concepts, relations, diagnostics = [], [], []
    seen = set()
    for item in result.data['concept_queries']:
        text = item['text'].strip()
        key = (item['category'], text.casefold())
        if not text:
            diagnostics.append({'issue': 'empty_concept_query_removed'})
        elif key not in seen:
            concepts.append(ConceptQuery(text, item['category']))
            seen.add(key)
    seen = set()
    for item in result.data['relation_queries']:
        relation = RelationQuery(**item)
        key = (relation.source_category, relation.relation, relation.target_category)
        if key not in seen:
            relations.append(relation)
            seen.add(key)
    analysis.concept_queries, analysis.relation_queries = concepts, relations
    return analysis, diagnostics


def analyze_query(question, history, provider, rewrite_prompt, parse_prompt, *, task='auto',
                  max_output_tokens=4000, artifact_dir=None):
    analysis = rewrite_query(question, history, provider, rewrite_prompt, task=task,
                             max_output_tokens=max_output_tokens, artifact_dir=artifact_dir)
    return parse_query(analysis, provider, parse_prompt, max_output_tokens=max_output_tokens,
                       artifact_dir=artifact_dir)
