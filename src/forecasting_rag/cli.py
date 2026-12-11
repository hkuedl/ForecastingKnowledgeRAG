"""Command-line entry point for knowledge construction and retrieval."""
import argparse
import json
from .config import PATH_KEYS, load_config
from .runtime.artifacts import file_hash, read_json
from .runtime.progress import RunProgress
from .ingestion.corpus import load_manifest, run_ingest, prepare_corpus
from .indexing import run_index_text
from .extraction import run_extract
from .knowledge.assembly import run_assemble
from .normalization import run_normalize
from .indexing.concepts import run_index_concepts
from .knowledge.linking import run_link
from .retrieval.pipeline import run_retrieve_text, run_retrieve_graph, run_query

# Stage handlers receive (config, selected_manifest_rows, progress, parsed_args).
STAGE_HANDLERS = {'ingest': run_ingest, 'index-text': run_index_text, 'extract': run_extract,
                  'assemble': run_assemble, 'normalize': run_normalize,
                  'index-concepts': run_index_concepts, 'link': run_link,
                  'retrieve-text': run_retrieve_text, 'retrieve-graph': run_retrieve_graph, 'query': run_query}
STAGES = ('ingest', 'index-text', 'extract', 'assemble', 'normalize', 'link',
          'index-concepts', 'retrieve-text', 'retrieve-graph', 'query')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='forecasting-rag')
    parser.add_argument('--root', help='Repository root for config and relative paths')
    parser.add_argument('--config-dir')
    parser.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('config', help='Validate and display configuration without API calls')
    sub.add_parser('status', help='Read existing run progress')
    prepare = sub.add_parser('prepare', help='Create a manifest from local PDF or Markdown papers')
    prepare.add_argument('--input-dir', help='Input directory; default: data/papers')
    prepare.add_argument('--execute', action='store_true')
    prepare.add_argument('--overwrite', action='store_true')
    for name in STAGES:
        command = sub.add_parser(name, help='Inspect a stage plan or explicitly execute it')
        selection = command.add_mutually_exclusive_group()
        selection.add_argument('--ids', nargs='+')
        selection.add_argument('--all', action='store_true')
        command.add_argument('--execute', action='store_true')
        command.add_argument('--retry-failed', action='store_true')
        if name == 'query':
            command.add_argument('--variant', default='full', help='Profile from configs/ablations.yaml')
        if name == 'assemble':
            command.add_argument('--rebuild', action='store_true', help='Replace selected completed paper subgraphs')
        if name in {'query', 'retrieve-text', 'retrieve-graph'}:
            command.add_argument('--question', required=True)
            command.add_argument('--history', help='JSON user/assistant history file')
            command.add_argument('--task', choices=['auto', 'qa', 'recommendation'], default='auto')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.root, args.config_dir, args.set)
        if args.command == 'prepare':
            result = prepare_corpus(config, args.input_dir, execute=args.execute, overwrite=args.overwrite)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == 'config':
            print(json.dumps({'root': str(config.root), 'fingerprint': config.fingerprint,
                              'config': config.values}, ensure_ascii=False, indent=2))
            return 0
        run_dir = config.path('corpus', 'run_dir')
        if args.command == 'status':
            path = run_dir / 'progress.json'
            print(json.dumps(read_json(path) if path.exists() else {'status': 'not_started'},
                             ensure_ascii=False, indent=2))
            return 0
        ids = args.ids if args.ids is not None else config['corpus']['paper_ids']
        if not args.all and not ids:
            raise ValueError('Select --ids (or corpus.paper_ids), or explicitly use --all')
        plan = {'stage': args.command, 'paper_ids': 'all' if args.all else ids,
                'run_dir': str(run_dir), 'execute': False}
        if not args.execute:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        manifest_path = config.path('corpus', 'manifest_path')
        rows = load_manifest(config)
        selected = rows if args.all else [row for row in rows if str(row['paper_id']) in ids]
        if not args.all and set(ids) != {str(row['paper_id']) for row in selected}:
            raise ValueError('Some selected paper IDs are missing from the manifest')
        if config['corpus']['verify_source_hashes']:
            for row in selected:
                if file_hash(row['path']) != row['sha256']:
                    raise ValueError(f'Source hash mismatch: {row["paper_id"]}')
        artifact_hashes = {}
        for section, settings in config.values.items():
            for key in settings:
                if key in PATH_KEYS and key not in {'run_dir', 'manifest_path'}:
                    path = config.path(section, key)
                    artifact_hashes[f'{section}.{key}'] = file_hash(path)
        identity = {'config': config.values, 'artifact_hashes': artifact_hashes,
                    'manifest_sha256': file_hash(manifest_path),
                    'paper_ids': sorted(str(row['paper_id']) for row in selected)}
        with RunProgress(run_dir, identity).locked() as progress:
            STAGE_HANDLERS[args.command](config, selected, progress, args)
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.exit(2, f'Error: {error}\n')


if __name__ == '__main__':
    main()
