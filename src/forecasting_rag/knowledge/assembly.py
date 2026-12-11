"""Assemble G_init from completed ingestion and extraction artifacts."""
import sqlite3
from ..models import stable_id
from ..runtime.artifacts import fingerprint, read_json, write_json
from ..runtime.logging import log_event
from .storage import GraphStore
from .validation import validate_initial_records


def run_assemble(config, rows, progress, args):
    directory = config.path('corpus', 'run_dir') / 'knowledge'
    concept_schema = read_json(config.path('extraction', 'concept_schema'))
    relation_schema = read_json(config.path('extraction', 'relation_schema'))
    with GraphStore(directory / 'graph.sqlite') as graph:
        for row in rows:
            paper_id = row['paper_id']
            artifacts = {}
            for stage in ('ingest', 'extract'):
                item = progress.state['items'].get(f'{stage}:{paper_id}', {})
                if item.get('status') != 'completed':
                    raise ValueError(f'Run {stage} first for paper {paper_id}')
                artifacts[stage] = read_json(item['artifact'])
            if not progress.start('assemble', paper_id, args.retry_failed,
                                  restart_completed=getattr(args, 'rebuild', False)):
                continue
            try:
                report = validate_initial_records(artifacts['ingest'], artifacts['extract'],
                                                  concept_schema, relation_schema)
                extraction = artifacts['extract']
                record_hash = fingerprint(extraction)
                graph.replace_paper(artifacts['ingest']['paper'], extraction['concepts'],
                                    extraction['relations'], extraction['extraction_version'], record_hash)
                destination = directory / 'assembly' / (stable_id('paper', paper_id) + '.json')
                write_json(destination, {**report, 'record_fingerprint': record_hash,
                                          'database': str(directory / 'graph.sqlite')})
                progress.finish('assemble', paper_id, artifact=str(destination))
                log_event(config.path('corpus', 'run_dir') / 'events.jsonl', 'assembled', **report)
            except Exception as error:
                progress.finish('assemble', paper_id, error_type=type(error).__name__)
                if isinstance(error, sqlite3.IntegrityError):
                    raise RuntimeError(f'Graph ID or reference conflict for paper {paper_id}; transaction rolled back') from None
                raise RuntimeError(f'Graph assembly failed for paper {paper_id} ({type(error).__name__})') from None
        graph.export(directory)
        write_json(directory / 'summary.json', graph.summary())
