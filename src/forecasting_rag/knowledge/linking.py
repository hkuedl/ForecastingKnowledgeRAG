"""Locate source evidence in chunks and inherit mappings through normalized nodes."""
from pathlib import Path
import json
import os
from ..models import ChunkConceptLink, EvidenceSpan, stable_id, to_dict
from ..indexing import load_chunks
from ..indexing.dense import DenseIndex
from ..providers.embedding import EmbeddingProvider
from ..runtime.artifacts import file_hash, fingerprint, read_json, write_json
from ..runtime.cache import ResponseCache
from ..runtime.logging import log_event
from .storage import GraphStore
from .validation import validate_mapping


def _locations(evidence, source, chunks):
    quote = evidence.get('quote', '')
    start, end = evidence.get('start'), evidence.get('end')
    if (start is not None and end is not None and 0 <= start < end <= len(source)
            and source[start:end] == quote):
        return [(start, end)], 'source_span'
    if not quote.strip():
        return [], 'quote'
    locations = []
    offset = source.find(quote)
    while offset >= 0:
        end = offset + len(quote)
        matching = [s for c in chunks for s in c.spans
                    if s.start is not None and s.end is not None
                    and s.start < end and offset < s.end]
        # Restrict repeated quotes by retained page/paragraph references when present.
        pages = set(evidence.get('pages', []))
        paragraphs = set(evidence.get('paragraph_ids', []))
        if matching and (not pages or pages.intersection(p for s in matching for p in s.pages)) and (
                not paragraphs or paragraphs.intersection(p for s in matching for p in s.paragraph_ids)):
            locations.append((offset, end))
        offset = source.find(quote, offset + 1)
    return locations, 'quote'


def link_raw_concepts(concepts, chunks, source, provider=None, dense=None, *, semantic_top_k=3,
                      semantic_min_similarity=0.5):
    links, diagnostics = [], []
    if concepts and any(c.paper_id != concepts[0]['paper_id'] for c in chunks):
        raise ValueError('Linking must operate within a single source paper')
    for concept in concepts:
        located = {}
        for evidence in concept.get('evidence', []):
            if evidence.get('paper_id') != concept['paper_id']:
                raise ValueError('Concept evidence belongs to another paper')
            locations, method = _locations(evidence, source, chunks)
            found = False
            for start, end in locations:
                for chunk in chunks:
                    support = []
                    for span in chunk.spans:
                        if span.start is None or span.end is None:
                            continue
                        left, right = max(start, span.start), min(end, span.end)
                        if left < right:
                            support.append(EvidenceSpan(concept['paper_id'], span.pages,
                                           source[left:right], span.paragraph_ids, left, right))
                    if not support:
                        continue
                    found = True
                    if chunk.id not in located:
                        located[chunk.id] = ChunkConceptLink(chunk.id, concept['id'], concept['id'],
                                           concept['paper_id'], method, 'located')
                    link = located[chunk.id]
                    if method == 'source_span':
                        link.link_method = 'source_span'
                    known = {(s.start, s.end) for s in link.evidence}
                    link.evidence.extend(s for s in support if (s.start, s.end) not in known)
                    if not any(s.start <= start and end <= s.end for s in support):
                        diagnostics.append({'concept_id': concept['id'], 'chunk_id': chunk.id,
                                            'issue': 'evidence_fragment_across_chunk_spans'})
            if not found:
                diagnostics.append({'concept_id': concept['id'], 'issue': 'evidence_not_aligned',
                                    'quote': evidence.get('quote', '')})
        if located:
            links.extend(located.values())
            continue
        # Semantic similarity nominates candidates; it never certifies evidence.
        if provider is not None and dense is not None and chunks:
            if dense.ids != [c.id for c in chunks]:
                raise ValueError('Paper vectors do not match its chunks')
            metadata = dense.metadata
            settings = provider.settings
            base_url = os.environ.get(settings['base_url_env'], 'https://api.openai.com/v1').rstrip('/')
            if (metadata['configured_model'] != settings['model'] or metadata['provider'] != settings['provider']
                    or metadata['base_url'] != base_url):
                raise ValueError('Semantic linking provider differs from chunk embedding provider')
            result = provider.embed([concept['name'] + '\n' + concept['description']])
            if result.model != metadata['returned_model']:
                raise ValueError('Semantic linking returned a different embedding model')
            for match in dense.search(result.data[0], semantic_top_k):
                if match.score >= semantic_min_similarity:
                    links.append(ChunkConceptLink(match.id, concept['id'], concept['id'],
                                 concept['paper_id'], 'semantic', 'candidate', similarity=match.score))
        if not any(link.raw_concept_id == concept['id'] for link in links):
            diagnostics.append({'concept_id': concept['id'], 'issue': 'unlinked_concept'})
    return links, diagnostics


def inherit_normalized_links(raw_links, groups):
    mapping = {member: group['id'] for group in groups for member in group['member_ids']}
    return [ChunkConceptLink(link.chunk_id, mapping[link.raw_concept_id], link.raw_concept_id,
                            link.paper_id, 'inherited', link.validation_status,
                            list(link.evidence), link.similarity) for link in raw_links]


def run_link(config, rows, progress, args):
    run_dir = config.path('corpus', 'run_dir')
    corpus_id = stable_id('corpus', sorted(row['paper_id'] for row in rows))
    if progress.state['items'].get(f'normalize:{corpus_id}', {}).get('status') != 'completed':
        raise ValueError('Run normalize before link')
    for row in rows:
        if progress.state['items'].get(f'index-text:{row["paper_id"]}', {}).get('status') != 'completed':
            raise ValueError(f'Run index-text first for paper {row["paper_id"]}')
    database = run_dir / 'knowledge/graph.sqlite'
    if not database.exists():
        raise ValueError('Knowledge graph database is missing')
    if not progress.start('link', corpus_id, args.retry_failed):
        return
    directory = run_dir / 'linking'
    try:
        provider = EmbeddingProvider(config['providers']['embedding'], ResponseCache(run_dir / 'cache'),
                                     run_dir / 'calls.jsonl')
        with GraphStore(database) as graph:
            raw = [n['data'] for n in graph.nodes('raw')]
            groups = [n['data'] for n in graph.nodes('normalized')]
            papers = {row['paper_id']: json.loads(row['data_json']) for row in
                      graph.connection.execute('SELECT paper_id,data_json FROM papers')}
            if set(papers) != {row['paper_id'] for row in rows}:
                raise ValueError('Graph paper set differs from selected corpus')
            all_chunks, raw_links, diagnostics, inputs = [], [], [], {}
            for row in rows:
                paper_id = row['paper_id']
                item = progress.state['items'][f'index-text:{paper_id}']
                chunk_file = read_json(item['artifact'])
                if chunk_file['source_sha256'] != papers[paper_id]['source_sha256']:
                    raise ValueError('Chunks and graph refer to different paper sources')
                source_path = papers[paper_id]['markdown_path']
                if file_hash(source_path) != papers[paper_id]['source_sha256']:
                    raise ValueError('Frozen Markdown changed before evidence linking')
                source = Path(source_path).read_bytes().decode('utf-8')
                chunks = load_chunks(item['artifact'])
                for chunk in chunks:
                    for span in chunk.spans:
                        if span.start is None or span.end is None or source[span.start:span.end] != span.quote:
                            raise ValueError('Chunk span does not match source text')
                concepts = [c for c in raw if c['paper_id'] == paper_id]
                vector_path = run_dir / 'embeddings' / (stable_id('paper', paper_id) + '.npz')
                dense = DenseIndex.load(vector_path) if concepts else None
                links, issues = link_raw_concepts(concepts, chunks, source, provider, dense,
                                                  **config['linking'])
                all_chunks.extend(chunks)
                raw_links.extend(links)
                diagnostics.extend(issues)
                inputs[paper_id] = file_hash(item['artifact'])
            links = raw_links + inherit_normalized_links(raw_links, groups)
            records = [to_dict(link) for link in links]
            report = validate_mapping(all_chunks, raw, groups, records)
            report['diagnostics'] = len(diagnostics)
            graph.replace_mapping([to_dict(c) for c in all_chunks], records)
            graph.export(run_dir / 'knowledge')
            write_json(run_dir / 'knowledge/summary.json', graph.summary())
            write_json(directory / 'links.json', records)
            write_json(directory / 'diagnostics.json', diagnostics)
            write_json(directory / 'summary.json', report)
            write_json(run_dir / 'knowledge/manifest.json', {
                'schema_version': 1, 'config_fingerprint': config.fingerprint,
                'chunk_files': inputs, 'concept_fingerprint': fingerprint(raw),
                'normalization_fingerprint': fingerprint(groups), 'mapping_fingerprint': fingerprint(records),
                'papers': sorted(papers), 'database': str(database), 'counts': report})
        progress.finish('link', corpus_id, artifact=str(run_dir / 'knowledge/manifest.json'))
        log_event(run_dir / 'events.jsonl', 'linked', **report)
    except Exception as error:
        write_json(directory / 'failure.json', {'error_type': type(error).__name__})
        progress.finish('link', corpus_id, error_type=type(error).__name__)
        raise RuntimeError(f'Evidence linking failed ({type(error).__name__}); inspect linking artifacts') from None
