"""Check answer membership and citation paths, without claiming semantic entailment."""
from ..models import Answer, Claim, Recommendation
from ..extraction.validation import validate_record


def validate_answer(data, bundle, schema, require_claim_citations=True, allow_text_methods=False):
    validate_record(data, schema)
    answer = Answer(data['task'], data['summary'], [Claim(**c) for c in data['claims']],
                    [Recommendation(**r) for r in data.get('recommendations', [])], data.get('limitations', []))
    if answer.task != bundle.query.task:
        raise ValueError('Answer task differs from query task')
    chunks = {c.id: c for c in bundle.chunks}
    relations = {r.id: r for r in bundle.relations}
    methods = {c.id: c for c in bundle.raw_concepts + bundle.normalized_concepts if c.category == 'Method'}
    for claim in answer.claims:
        if require_claim_citations and not claim.supporting_chunk_ids:
            raise ValueError('Every claim needs supporting chunks')
        if set(claim.supporting_chunk_ids) - set(chunks) or set(claim.supporting_relation_ids) - set(relations):
            raise ValueError('Claim cites evidence outside this query bundle')
        for relation_id in claim.supporting_relation_ids:
            relation = relations[relation_id]
            if relation.kind == 'domain' and not any(chunks[c].paper_id == relation.paper_id
                                                      for c in claim.supporting_chunk_ids):
                raise ValueError('A cited domain relation needs a passage from its source paper')
    if answer.task == 'qa' and answer.recommendations:
        raise ValueError('QA output cannot contain scenario recommendations')
    for recommendation in answer.recommendations:
        text_method = (allow_text_methods and recommendation.method_id is None
                       and bool((recommendation.method_name or '').strip()))
        if (not text_method and recommendation.method_id not in methods) or not recommendation.supporting_chunk_ids:
            raise ValueError('Recommendation requires a retrieved Method and supporting chunks')
        if set(recommendation.supporting_chunk_ids) - set(chunks):
            raise ValueError('Recommendation cites chunks outside this query bundle')
        supported = {link.chunk_id for link in bundle.links if link.concept_id == recommendation.method_id}
        if not text_method and not supported.intersection(recommendation.supporting_chunk_ids):
            raise ValueError('Recommendation has no mapped support for its selected Method')
    return answer, {'valid': True, 'claims': len(answer.claims), 'recommendations': len(answer.recommendations),
                    'checks': 'schema, task, evidence membership, method-support path',
                    'semantic_entailment_checked': False}
