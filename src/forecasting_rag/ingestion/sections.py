"""LLM returns ordered section boundaries; text always comes from source blocks."""
import json
from ..models import Section, stable_id
from .paragraphs import HEADING

SECTION_SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['sections'],
    'properties': {'sections': {'type': 'array', 'items': {
        'type': 'object', 'additionalProperties': False,
        'required': ['start_paragraph_id', 'title', 'level'],
        'properties': {'start_paragraph_id': {'type': 'string'},
                       'title': {'type': 'string', 'minLength': 1},
                       'level': {'type': 'integer', 'minimum': 1, 'maximum': 6}}}}}}


def heading_boundaries(paragraphs):
    boundaries = []
    for paragraph in paragraphs:
        match = HEADING.fullmatch(paragraph.text)
        if match:
            boundaries.append({'start_paragraph_id': paragraph.id,
                               'title': match.group(2).strip(), 'level': len(match.group(1))})
    return boundaries


def organize_sections(paper, paragraphs, *, mode='llm', provider=None, prompt='', max_output_tokens=16000):
    candidates = heading_boundaries(paragraphs)
    if mode == 'headings':
        boundaries = candidates
    elif mode == 'llm':
        if provider is None:
            raise ValueError('LLM section grouping requires a chat provider')
        payload = {'paper_id': paper.id, 'heading_candidates': candidates,
                   'paragraphs': [{'id': p.id, 'pages': p.pages, 'text': p.text} for p in paragraphs]}
        result = provider.generate(prompt, json.dumps(payload, ensure_ascii=False),
                                   SECTION_SCHEMA, max_output_tokens=max_output_tokens)
        boundaries = result.data['sections']
    else:
        raise ValueError('section_mode must be llm or headings')
    index = {p.id: i for i, p in enumerate(paragraphs)}
    positions = [index[b['start_paragraph_id']] for b in boundaries]
    if positions != sorted(set(positions)):
        raise ValueError('Section boundaries must be unique and in source order')
    # Keep front matter and documents without recognized sections explicitly.
    if not positions or positions[0] != 0:
        boundaries = [{'start_paragraph_id': paragraphs[0].id,
                       'title': 'Front matter' if positions else 'Unsectioned', 'level': 1}] + boundaries
    sections = []
    stack = []
    for i, boundary in enumerate(boundaries):
        start = index[boundary['start_paragraph_id']]
        end = index[boundaries[i + 1]['start_paragraph_id']] if i + 1 < len(boundaries) else len(paragraphs)
        level = boundary['level']
        if not isinstance(level, int) or not 1 <= level <= 6 or not boundary['title'].strip():
            raise ValueError('Invalid section title or level')
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1] if stack else None
        path = (parent.path if parent else []) + [boundary['title']]
        section_id = stable_id('section', paper.id, paper.source_sha256, path, paragraphs[start].id)
        members = paragraphs[start:end]
        section = Section(section_id, paper.id, boundary['title'], path,
                          [p.id for p in members], parent.id if parent else None)
        for paragraph in members:
            paragraph.section_id = section_id
        sections.append(section)
        stack.append((level, section))
    return sections, {'mode': mode, 'heading_candidates': len(candidates),
                      'section_count': len(sections),
                      'unsectioned': any(s.title == 'Unsectioned' for s in sections)}
