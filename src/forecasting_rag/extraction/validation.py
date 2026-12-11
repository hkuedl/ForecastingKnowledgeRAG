"""Resolve model evidence against source paragraphs and validate stored records."""
from jsonschema import validators
from ..models import EvidenceSpan


def validate_record(record, schema):
    validators.validator_for(schema)(schema).validate(record)


def locate_evidence(items, paragraphs, paper_id, diagnostics, owner):
    spans = []
    seen = set()
    for item in items:
        paragraph = paragraphs.get(item['paragraph_id'])
        quote = item['quote']
        if paragraph is None or not quote.strip():
            diagnostics.append({'owner': owner, 'issue': 'invalid_evidence_reference',
                                'paragraph_id': item['paragraph_id']})
            continue
        position = paragraph['text'].find(quote)
        if position < 0:
            diagnostics.append({'owner': owner, 'issue': 'quote_not_found',
                                'paragraph_id': paragraph['id'], 'quote': quote})
            continue
        # Preserve each exact occurrence rather than inventing an ambiguous offset.
        while position >= 0:
            start = paragraph['start'] + position
            end = start + len(quote)
            if (start, end) not in seen:
                spans.append(EvidenceSpan(paper_id, paragraph['pages'], quote,
                                          [paragraph['id']], start, end))
                seen.add((start, end))
            position = paragraph['text'].find(quote, position + 1)
    return spans
