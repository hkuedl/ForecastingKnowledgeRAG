"""Read a frozen manifest and persist one evidence-traceable artifact per paper."""
import hashlib
import os
from pathlib import Path
from ..models import Paper, to_dict, stable_id
from ..providers.chat import ChatProvider
from ..runtime.artifacts import file_hash, read_json, write_json
from ..runtime.cache import ResponseCache
from ..runtime.logging import log_event
from .paragraphs import split_paragraphs
from .sections import organize_sections, heading_boundaries
from .pdf import extract_pdf


def prepare_corpus(config, input_dir=None, *, execute=False, overwrite=False):
    """Discover source files and create a hashed manifest without model calls."""
    directory = Path(input_dir).expanduser() if input_dir else Path('data/papers')
    if not directory.is_absolute():
        directory = config.root / directory
    directory = directory.resolve()
    extension = '.pdf' if config['corpus']['input_format'] == 'pdf' else '.md'
    if not directory.is_dir():
        raise ValueError(f'Create {directory} and place your {extension} papers there')
    sources = sorted(path for path in directory.rglob('*') if path.is_file() and path.suffix.lower() == extension)
    if not sources:
        raise ValueError(f'No {extension} papers found in {directory}')
    manifest = config.path('corpus', 'manifest_path')
    plan = {'input_dir': str(directory), 'input_format': config['corpus']['input_format'],
            'papers': len(sources), 'manifest_path': str(manifest), 'execute': execute}
    if not execute:
        return plan
    if manifest.exists() and not overwrite:
        raise ValueError('Manifest already exists; use --overwrite to replace it')
    records, ids = [], set()
    for path in sources:
        paper_id = path.relative_to(directory).with_suffix('').as_posix()
        if paper_id in ids:
            raise ValueError(f'Duplicate paper ID: {paper_id}')
        ids.add(paper_id)
        records.append({'paper_id': paper_id,
                        'path': Path(os.path.relpath(path, manifest.parent)).as_posix(),
                        'sha256': file_hash(path)})
    write_json(manifest, records)
    return plan


def load_manifest(config):
    path = config.path('corpus', 'manifest_path')
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError('Corpus manifest must be a nonempty list')
    seen = set()
    resolved = []
    for row in rows:
        paper_id = str(row['paper_id'])
        if not paper_id or paper_id in seen:
            raise ValueError('Corpus manifest contains empty or duplicate paper IDs')
        seen.add(paper_id)
        source = Path(row['path']).expanduser()
        if not source.is_absolute():
            source = (path.parent / source).resolve()
        item = {**row, 'paper_id': paper_id, 'path': str(source)}
        resolved.append(item)
    return resolved


def ingest_paper(row, config, provider=None):
    source_path = Path(row['path'])
    run_dir = config.path('corpus', 'run_dir')
    file_format = config['corpus']['input_format']
    extraction_diagnostics = None
    if file_format == 'pdf':
        destination = run_dir / 'sources' / (stable_id('paper', row['paper_id']) + '.md')
        source, extraction_diagnostics = extract_pdf(source_path, destination)
        markdown_path = destination
    elif file_format == 'markdown':
        # Decode bytes directly: universal newline conversion would corrupt offsets.
        source = source_path.read_bytes().decode('utf-8')
        markdown_path = source_path
    else:
        raise ValueError('input_format must be markdown or pdf')
    source_hash = hashlib.sha256(source.encode('utf-8')).hexdigest()
    paragraphs, diagnostics = split_paragraphs(row['paper_id'], source_hash, source)
    headings = heading_boundaries(paragraphs)
    paper = Paper(row['paper_id'], row.get('title') or (headings[0]['title'] if headings else source_path.stem),
                  str(markdown_path), source_hash,
                  str(source_path) if file_format == 'pdf' else row.get('pdf_path'),
                  row.get('authors', []), row.get('year'), row.get('doi'))
    settings = config['extraction']
    sections, section_diagnostics = organize_sections(
        paper, paragraphs, mode=settings['section_mode'], provider=provider,
        prompt=config.path('extraction', 'section_prompt').read_text(encoding='utf-8'),
        max_output_tokens=settings['max_output_tokens'])
    return {'schema_version': settings['schema_version'], 'paper': to_dict(paper),
            'paragraphs': [to_dict(p) for p in paragraphs],
            'sections': [to_dict(s) for s in sections],
            'diagnostics': {**diagnostics, 'sections': section_diagnostics,
                            'pdf_extraction': extraction_diagnostics,
                            'input_sha256': row['sha256']}}


def run_ingest(config, rows, progress, args):
    run_dir = config.path('corpus', 'run_dir')
    provider = None
    if config['extraction']['section_mode'] == 'llm':
        provider = ChatProvider(config['providers']['chat'], ResponseCache(run_dir / 'cache'),
                                run_dir / 'calls.jsonl')
    for row in rows:
        paper_id = row['paper_id']
        if not progress.start('ingest', paper_id, args.retry_failed):
            continue
        try:
            artifact = ingest_paper(row, config, provider)
            destination = run_dir / 'ingestion' / (stable_id('paper', paper_id) + '.json')
            write_json(destination, artifact)
            progress.finish('ingest', paper_id, artifact=str(destination))
            log_event(run_dir / 'events.jsonl', 'ingested', paper_id=paper_id,
                      sections=len(artifact['sections']), paragraphs=len(artifact['paragraphs']))
        except Exception as error:
            progress.finish('ingest', paper_id, error_type=type(error).__name__)
            raise RuntimeError(f'Ingestion failed for paper {paper_id} ({type(error).__name__}); inspect progress and retry explicitly') from None
