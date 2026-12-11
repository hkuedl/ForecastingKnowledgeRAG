"""Sequential per-paper concept and relation extraction with saved responses."""
from dataclasses import asdict
from pathlib import Path
from ..models import ATTRIBUTE_TYPES, stable_id, to_dict
from ..providers.chat import ChatProvider
from ..runtime.artifacts import file_hash, fingerprint, read_json, write_json
from ..runtime.cache import ResponseCache
from ..runtime.logging import log_event
from .concepts import concept_response_schema, request_concepts, resolve_concepts
from .relations import request_relations, resolve_relations


def run_extract(config, rows, progress, args):
    directory = config.path('corpus', 'run_dir')
    settings = config['extraction']
    concept_schema = read_json(config.path('extraction', 'concept_schema'))
    relation_schema = read_json(config.path('extraction', 'relation_schema'))
    response_schema = concept_response_schema(concept_schema)
    concept_prompt = config.path('extraction', 'concept_prompt').read_text(encoding='utf-8')
    relation_prompt = config.path('extraction', 'relation_prompt').read_text(encoding='utf-8')
    provider = ChatProvider(config['providers']['chat'], ResponseCache(directory / 'cache'),
                            directory / 'calls.jsonl')
    version = fingerprint({'concept_prompt': concept_prompt, 'relation_prompt': relation_prompt,
                           'concept_schema': concept_schema, 'relation_schema': relation_schema,
                           'response_schema': response_schema, 'provider': config['providers']['chat'],
                           'max_output_tokens': settings['max_output_tokens'], 'resolver_version': 1})
    for row in rows:
        paper_id = row['paper_id']
        ingestion = progress.state['items'].get(f'ingest:{paper_id}', {})
        if ingestion.get('status') != 'completed':
            raise ValueError(f'Run ingest first for paper {paper_id}')
        if not progress.start('extract', paper_id, args.retry_failed):
            continue
        stem = stable_id('paper', paper_id)
        raw_dir = directory / 'extraction' / 'responses' / stem
        stage = 'concepts'
        diagnostics = []
        try:
            artifact = read_json(ingestion['artifact'])
            paper = artifact['paper']
            if file_hash(paper['markdown_path']) != paper['source_sha256']:
                raise ValueError('Ingested Markdown changed since section organization')
            source = Path(paper['markdown_path']).read_bytes().decode('utf-8')
            if any(source[p['start']:p['end']] != p['text'] for p in artifact['paragraphs']):
                raise ValueError('Paragraph offsets no longer match source text')
            paper_version = fingerprint({'version': version, 'source': paper['source_sha256']})
            result = request_concepts(artifact, provider, concept_prompt, response_schema,
                                      settings['max_output_tokens'])
            write_json(raw_dir / 'concepts.json', asdict(result))
            concepts, local_to_global, diagnostics = resolve_concepts(
                result.data, artifact, paper_version, concept_schema)
            write_json(raw_dir / 'diagnostics.json', diagnostics)
            stage = 'relations'
            relations = []
            if concepts:
                result = request_relations(artifact, concepts, local_to_global, provider,
                                           relation_prompt, settings['max_output_tokens'])
                write_json(raw_dir / 'relations.json', asdict(result))
                relations, relation_diagnostics = resolve_relations(
                    result.data, artifact, concepts, local_to_global, relation_schema)
                diagnostics.extend(relation_diagnostics)
            else:
                write_json(raw_dir / 'relations.json', {'status': 'skipped_no_concepts'})
            write_json(raw_dir / 'diagnostics.json', diagnostics)
            destination = directory / 'extraction' / 'records' / (stem + '.json')
            write_json(destination, {'schema_version': settings['schema_version'], 'paper_id': paper_id,
                       'source_sha256': paper['source_sha256'], 'extraction_version': paper_version,
                       'concepts': [to_dict(c) for c in concepts],
                       'relations': [to_dict(r) for r in relations], 'local_to_global': local_to_global,
                       'category_counts': {category: sum(c.category == category for c in concepts)
                                           for category in ATTRIBUTE_TYPES},
                       'diagnostics': diagnostics})
            progress.finish('extract', paper_id, artifact=str(destination))
            log_event(directory / 'events.jsonl', 'extracted', paper_id=paper_id,
                      concepts=len(concepts), relations=len(relations), diagnostics=len(diagnostics))
        except Exception as error:
            raw_response = getattr(error, 'raw_response', None)
            write_json(raw_dir / 'failure.json', {'stage': stage, 'error_type': type(error).__name__,
                       'raw_response': raw_response, 'diagnostics': diagnostics})
            progress.finish('extract', paper_id, error_type=type(error).__name__)
            raise RuntimeError(f'Extraction failed for paper {paper_id} ({type(error).__name__}); inspect saved responses') from None
