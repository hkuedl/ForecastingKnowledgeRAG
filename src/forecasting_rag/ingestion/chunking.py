"""Section-local paragraph packing with exact source spans."""
from ..models import Chunk, EvidenceSpan, stable_id
from ..runtime.artifacts import fingerprint


def get_tokenizer(name):
    import tiktoken
    encoding = tiktoken.get_encoding(name)
    return lambda text: encoding.encode(text, disallowed_special=())


def chunk_document(artifact, settings, encode=None):
    encode = encode or get_tokenizer(settings['tokenizer'])
    limit = settings['chunk_max_tokens']
    paper = artifact['paper']
    paragraphs = {p['id']: p for p in artifact['paragraphs']}
    identity = fingerprint({key: settings[key] for key in
                            ('chunk_max_tokens', 'tokenizer', 'cross_section_chunks', 'chunk_overlap_tokens')})
    chunks = []
    for section in artifact['sections']:
        pending = []

        def emit():
            if not pending:
                return
            text = '\n\n'.join(span.quote for span in pending)
            spans = list(pending)
            chunks.append(Chunk(
                stable_id('chunk', paper['id'], paper['source_sha256'], identity,
                          section['id'], [(s.start, s.end) for s in spans]),
                paper['id'], section['id'], text,
                list(dict.fromkeys(pid for s in spans for pid in s.paragraph_ids)),
                sorted({page for s in spans for page in s.pages}), spans, len(encode(text))))
            pending.clear()

        for paragraph_id in section['paragraph_ids']:
            paragraph = paragraphs[paragraph_id]
            text = paragraph['text']
            if len(encode(text)) > limit:
                emit()
                # Split on character boundaries to avoid corrupting multibyte Unicode.
                # Binary search finds a fitting prefix; maximal packing is unnecessary.
                offset = 0
                while offset < len(text):
                    low, high = 1, len(text) - offset
                    fit = 0
                    while low <= high:
                        mid = (low + high) // 2
                        if len(encode(text[offset:offset + mid])) <= limit:
                            fit = mid
                            low = mid + 1
                        else:
                            high = mid - 1
                    if not fit:
                        raise ValueError('Token limit cannot fit a single source character')
                    pending.append(EvidenceSpan(paper['id'], paragraph['pages'],
                                   text[offset:offset + fit], [paragraph_id],
                                   paragraph['start'] + offset, paragraph['start'] + offset + fit))
                    emit()
                    offset += fit
                continue
            candidate = '\n\n'.join([s.quote for s in pending] + [text])
            if pending and len(encode(candidate)) > limit:
                emit()
            pending.append(EvidenceSpan(paper['id'], paragraph['pages'], text, [paragraph_id],
                                        paragraph['start'], paragraph['end']))
        emit()
    return chunks
