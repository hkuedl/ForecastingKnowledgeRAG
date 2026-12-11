"""Cross-paper normalization orchestration with preserved paper-local nodes."""
from ..knowledge.storage import GraphStore
from ..indexing.concepts import build_concept_index
from ..models import stable_id
from ..providers.chat import ChatProvider
from ..providers.embedding import EmbeddingProvider
from ..runtime.artifacts import fingerprint, write_json
from ..runtime.cache import ResponseCache
from ..runtime.logging import log_event
from .candidates import recall_candidates
from .adjudication import PairAdjudicator
from .clustering import cluster_concepts


def run_normalize(config, rows, progress, args):
    run_dir = config.path('corpus', 'run_dir')
    directory = run_dir / 'normalization'
    corpus_id = stable_id('corpus', sorted(row['paper_id'] for row in rows))
    for row in rows:
        if progress.state['items'].get(f'assemble:{row["paper_id"]}', {}).get('status') != 'completed':
            raise ValueError(f'Run assemble first for paper {row["paper_id"]}')
    if not (run_dir / 'knowledge/graph.sqlite').exists():
        raise ValueError('Initial graph database is missing')
    if not progress.start('normalize', corpus_id, args.retry_failed):
        return
    try:
        settings = config['normalization']
        prompt = config.path('normalization', 'prompt').read_text(encoding='utf-8')
        cache = ResponseCache(run_dir / 'cache')
        embedding = EmbeddingProvider(config['providers']['embedding'], cache, run_dir / 'calls.jsonl')
        chat = ChatProvider(config['providers']['chat'], cache, run_dir / 'calls.jsonl')
        with GraphStore(run_dir / 'knowledge/graph.sqlite') as graph:
            papers = {row[0] for row in graph.connection.execute('SELECT paper_id FROM papers')}
            if papers != {row['paper_id'] for row in rows}:
                raise ValueError('Graph paper set differs from selected corpus')
            concepts = [node['data'] for node in graph.nodes('raw')]
            edges = [edge['data'] for edge in graph.edges('domain')]
            candidates = []
            if concepts:
                raw_index = build_concept_index(concepts, embedding, config['indexing'])
                raw_index.save(directory / 'raw_vectors.npz')
                candidates = recall_candidates(concepts, raw_index, settings['candidate_top_k'])
            write_json(directory / 'candidates.json', candidates)
            adjudicator = PairAdjudicator(concepts, edges, chat, prompt, directory,
                                           settings['batch_size'], config['extraction']['max_output_tokens'])
            adjudicator.judge([(p['left_id'], p['right_id']) for p in candidates])
            normalized, mapping, rejected = cluster_concepts(concepts, candidates, adjudicator)
            write_json(directory / 'decisions.json', list(adjudicator.decisions.values()))
            write_json(directory / 'groups.json', normalized)
            write_json(directory / 'mapping.json', mapping)
            write_json(directory / 'diagnostics.json', rejected)
            graph.replace_normalization(normalized)
            graph.export(run_dir / 'knowledge')
            write_json(run_dir / 'knowledge/summary.json', graph.summary())
        report = {'raw_concepts': len(concepts), 'normalized_concepts': len(normalized),
                  'singleton_groups': sum(n['adjudication'] == 'singleton' for n in normalized),
                  'candidate_pairs': len(candidates), 'adjudicated_pairs': len(adjudicator.decisions),
                  'mapping_count': len(mapping), 'groups_fingerprint': fingerprint(normalized)}
        write_json(directory / 'summary.json', report)
        progress.finish('normalize', corpus_id, artifact=str(directory / 'summary.json'))
        log_event(run_dir / 'events.jsonl', 'normalized', **report)
    except Exception as error:
        write_json(directory / 'failure.json', {'error_type': type(error).__name__,
                   'raw_response': getattr(error, 'raw_response', None)})
        progress.finish('normalize', corpus_id, error_type=type(error).__name__)
        raise RuntimeError(f'Normalization failed ({type(error).__name__}); inspect normalization artifacts') from None
