"""Split frozen Markdown into page-local blocks without rewriting text."""
import re
from ..models import Paragraph, stable_id

PAGE_MARKER = re.compile(r'(?m)^<!-- PDF page (\d+) -->[ \t]*\r?$')
HEADING = re.compile(r'^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$')


def split_paragraphs(paper_id, source_sha256, source):
    markers = list(PAGE_MARKER.finditer(source))
    pages = [int(marker.group(1)) for marker in markers]
    if not pages or pages != sorted(set(pages)) or pages[0] < 1:
        raise ValueError('Markdown requires positive, increasing PDF page markers')
    if source[:markers[0].start()].strip():
        raise ValueError('Content before first page marker cannot be assigned a PDF page')
    paragraphs = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(source)
        body_start = marker.end()
        body = source[body_start:end]
        # Blank lines delimit blocks; standalone headings also delimit a block.
        start = None
        offset = body_start
        fenced = False
        math = False
        for line in body.splitlines(keepends=True):
            stripped = line.strip()
            boundary = not stripped and not fenced and not math
            heading = HEADING.fullmatch(stripped) and not fenced and not math
            if (boundary or heading) and start is not None:
                _append(paragraphs, paper_id, source_sha256, source, start, offset, pages[index])
                start = None
            if stripped and start is None:
                start = offset
            if stripped.startswith(('```', '~~~')):
                fenced = not fenced
            if stripped == '$$' and not fenced:
                math = not math
            offset += len(line)
            if heading:
                _append(paragraphs, paper_id, source_sha256, source, start, offset, pages[index])
                start = None
        if start is not None:
            _append(paragraphs, paper_id, source_sha256, source, start, end, pages[index])
    if not paragraphs:
        raise ValueError('No text blocks found in Markdown')
    diagnostics = {'page_count': len(pages), 'paragraph_count': len(paragraphs),
                   'page_number_gaps': [p for a, b in zip(pages, pages[1:]) for p in range(a + 1, b)],
                   'cross_page_policy': 'Keep page-local fragments with exact offsets; section grouping may join their context.',
                   'limitations': ['Table and equation fidelity is not established by text extraction.',
                                   'Blank lines define blocks; PDF paragraphs crossing pages remain separate fragments.']}
    return paragraphs, diagnostics


def _append(result, paper_id, source_hash, source, start, end, page):
    while start < end and source[start].isspace():
        start += 1
    while end > start and source[end - 1].isspace():
        end -= 1
    if end > start:
        result.append(Paragraph(stable_id('paragraph', paper_id, source_hash, start, end),
                                paper_id, source[start:end], [page], start, end))
