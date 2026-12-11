"""Evidence-budget checks and shared structured answer generation."""
from dataclasses import asdict
import json
import re
from ..ingestion.chunking import get_tokenizer
from ..models import Answer, to_dict
from ..runtime.artifacts import write_json
from .validation import validate_answer


def generate_answer(bundle, provider, prompt, schema, settings, *, tokenizer='cl100k_base', artifact_dir=None):
    payload = to_dict(bundle)
    serialized = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
    tokens = len(get_tokenizer(tokenizer)(serialized))
    budget = {'evidence_tokens': tokens, 'limit': settings['max_evidence_tokens'],
              'tokenizer': tokenizer, 'overflow_policy': 'error_without_additional_pruning',
              'fits': tokens <= settings['max_evidence_tokens']}
    if artifact_dir is not None:
        write_json(artifact_dir / 'evidence_budget.json', budget)
    if not budget['fits']:
        raise ValueError('Evidence exceeds max_evidence_tokens; reduce branch limits in a new configured run')
    if not bundle.chunks:
        summary = ('检索到的证据不足以支持回答。' if re.search(r'[\u4e00-\u9fff]', bundle.query.original_query)
                   else 'The retrieved evidence is insufficient to support an answer.')
        answer = Answer(bundle.query.task, summary, [], limitations=[summary])
        return answer, {'valid': True, 'generation_skipped': 'no_text_evidence'}, budget
    result = provider.generate(prompt, serialized, schema, max_output_tokens=settings['max_output_tokens'])
    if artifact_dir is not None:
        write_json(artifact_dir / 'answer_response.json', asdict(result))
    answer, validation = validate_answer(result.data, bundle, schema, settings['require_claim_citations'],
                                        settings.get('allow_text_methods', False))
    return answer, validation, budget
