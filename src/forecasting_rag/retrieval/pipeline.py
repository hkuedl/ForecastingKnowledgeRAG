"""Stage-specific retrieval commands sharing query analysis and artifact handling."""
import json
from ..models import stable_id, to_dict
from ..providers.chat import ChatProvider
from ..providers.embedding import EmbeddingProvider
from ..runtime.artifacts import file_hash, fingerprint, read_json, write_json
from ..runtime.cache import ResponseCache
from ..runtime.logging import log_event
from ..knowledge.storage import GraphStore
from .query_analysis import analyze_query, validate_history
from .text import TextRetriever
from .graph import GraphRetriever


def run_retrieve_text(config, rows, progress, args):
    return _run_retrieval('text', config, rows, progress, args)


def run_retrieve_graph(config, rows, progress, args):
    return _run_retrieval('graph', config, rows, progress, args)


def _run_retrieval(mode, config, rows, progress, args):
    run_dir = config.path('corpus', 'run_dir')
    corpus_id = stable_id('corpus', sorted(row['paper_id'] for row in rows))
    prerequisite = 'index-text-build' if mode == 'text' else 'index-concepts'
    if progress.state['items'].get(f'{prerequisite}:{corpus_id}', {}).get('status') != 'completed':
        raise ValueError(f'Complete {prerequisite} before retrieve-{mode}')
    question = args.question
    if not question.strip():
        raise ValueError('Question cannot be empty')
    history_path = getattr(args, 'history', None)
    history = validate_history(read_json(history_path) if history_path else [])
    task = getattr(args, 'task', 'auto')
    target = run_dir / 'indexes' / ('text' if mode == 'text' else 'concepts')
    manifest = read_json(target / 'manifest.json')
    graph_hash = None
    if mode == 'text':
        papers = set(manifest['paper_ids'])
    else:
        database = run_dir / 'knowledge/graph.sqlite'
        if not database.exists():
            raise ValueError('Knowledge graph database is missing')
        with GraphStore(database) as graph:
            papers = {row[0] for row in graph.connection.execute('SELECT paper_id FROM papers')}
        graph_hash = file_hash(database)
    if papers != {row['paper_id'] for row in rows}:
        raise ValueError('Retrieval paper set differs from selected corpus')
    rewrite_prompt = config.path('retrieval', 'rewrite_prompt').read_text(encoding='utf-8')
    parse_prompt = config.path('retrieval', 'parse_prompt').read_text(encoding='utf-8')
    request = {'question': question, 'history': history, 'task': task, 'retrieval_mode': mode,
               'config_fingerprint': config.fingerprint, 'rewrite_prompt': rewrite_prompt,
               'parse_prompt': parse_prompt, 'index_manifest_sha256': file_hash(target / 'manifest.json'),
               'graph_sha256': graph_hash}
    query_id = stable_id('query', fingerprint(request))
    directory = run_dir / 'queries' / query_id
    destination = directory / 'retrieval_trace.json'
    stage = 'retrieve-' + mode
    if not progress.start(stage, query_id, args.retry_failed):
        print(json.dumps({'query_id': query_id, 'status': 'already_completed', 'artifact': str(destination)}))
        return
    try:
        write_json(directory / 'request.json', request)
        cache = ResponseCache(run_dir / 'cache')
        chat = ChatProvider(config['providers']['chat'], cache, run_dir / 'calls.jsonl')
        embedding = EmbeddingProvider(config['providers']['embedding'], cache, run_dir / 'calls.jsonl')
        analysis, diagnostics = analyze_query(question, history, chat, rewrite_prompt, parse_prompt,
                                              task=task, max_output_tokens=config['retrieval']['analysis_max_output_tokens'],
                                              artifact_dir=directory)
        trace = {'query_id': query_id, 'stage': mode + '_retrieval',
                 'analysis': to_dict(analysis), 'diagnostics': diagnostics}
        if mode == 'text':
            retriever = TextRetriever.load(target, embedding, config['retrieval'])
            result = retriever.retrieve(analysis.rewritten_query)
            trace.update(text=to_dict(result), section_paths=retriever.section_paths,
                         initial_chunk_ids=[item.id for item in result.fused])
            counts = {'chunks': len(result.chunks)}
        else:
            retriever = GraphRetriever.load(run_dir, embedding, config['retrieval'],
                                            config['indexing']['embedding_batch_size'])
            result = retriever.retrieve(analysis)
            trace.update(graph=to_dict(result), initial_concept_ids=[item.id for item in result.ranked])
            counts = {'concepts': len(result.ranked), 'converged': result.ppr.converged}
        write_json(directory / 'analysis.json', to_dict(analysis))
        write_json(destination, trace)
        progress.finish(stage, query_id, artifact=str(destination))
        log_event(run_dir / 'events.jsonl', mode + '_retrieved', query_id=query_id, **counts)
        print(json.dumps({'query_id': query_id, **counts, 'artifact': str(destination)}))
    except Exception as error:
        write_json(directory / 'failure.json', {'error_type': type(error).__name__,
                   'raw_response': getattr(error, 'raw_response', None)})
        progress.finish(stage, query_id, error_type=type(error).__name__)
        raise RuntimeError(f'{mode.title()} retrieval failed ({type(error).__name__}); inspect query artifacts') from None


def run_query(config, rows, progress, args):
    """Full assistance: overlap text retrieval with graph-oriented query parsing."""
    from concurrent.futures import ThreadPoolExecutor
    from .query_analysis import rewrite_query, parse_query
    from .variants import load_variant
    from .text import TextRetrievalResult
    from .graph import GraphRetrievalResult
    from .seeds import SeedResult
    from .ppr import PPRResult
    import time
    from .expansion import expand_evidence
    from .integration import integrate_evidence
    from ..generation.qa import answer_question
    from ..generation.recommendation import recommend_methods
    from ..generation.citations import render_answer
    from ..runtime.artifacts import atomic_write_text

    run_dir = config.path('corpus', 'run_dir')
    corpus_id = stable_id('corpus', sorted(row['paper_id'] for row in rows))
    for stage in ('index-text-build', 'index-concepts', 'link'):
        if progress.state['items'].get(f'{stage}:{corpus_id}', {}).get('status') != 'completed':
            raise ValueError(f'Complete {stage} before query')
    if not args.question.strip():
        raise ValueError('Question cannot be empty')
    history_path = getattr(args, 'history', None)
    history = validate_history(read_json(history_path) if history_path else [])
    task = getattr(args, 'task', 'auto')
    variant_name = getattr(args, 'variant', 'full')
    variant, retrieval_settings = load_variant(config, variant_name)
    text_dir = run_dir / 'indexes/text'
    knowledge_dir = run_dir / 'knowledge'
    selected = {row['paper_id'] for row in rows}
    if set(read_json(text_dir / 'manifest.json')['paper_ids']) != selected or set(
            read_json(knowledge_dir / 'manifest.json')['papers']) != selected:
        raise ValueError('Knowledge/index corpus differs from query selection')
    prompts = {
        'rewrite': config.path('retrieval', 'rewrite_prompt').read_text(encoding='utf-8'),
        'parse': config.path('retrieval', 'parse_prompt').read_text(encoding='utf-8'),
        'qa': config.path('generation', 'qa_prompt').read_text(encoding='utf-8'),
        'recommendation': config.path('generation', 'recommendation_prompt').read_text(encoding='utf-8')}
    schema = read_json(config.path('generation', 'answer_schema'))
    request = {'question': args.question, 'history': history, 'task': task, 'mode': 'full',
               'config_fingerprint': config.fingerprint, 'prompts': prompts, 'answer_schema': schema,
               'variant': variant_name, 'variant_settings': variant,
               'knowledge_manifest_sha256': file_hash(knowledge_dir / 'manifest.json'),
               'graph_sha256': file_hash(knowledge_dir / 'graph.sqlite'),
               'text_index_sha256': file_hash(text_dir / 'manifest.json'),
               'concept_index_sha256': file_hash(run_dir / 'indexes/concepts/manifest.json')}
    query_id = stable_id('query', fingerprint(request))
    directory = run_dir / 'queries' / query_id
    if not progress.start('query', query_id, args.retry_failed):
        print((directory / 'answer.md').read_text(encoding='utf-8'))
        return
    phase = 'load'
    started = time.monotonic()
    try:
        write_json(directory / 'request.json', request)
        cache = ResponseCache(run_dir / 'cache')
        chat = ChatProvider(config['providers']['chat'], cache, run_dir / 'calls.jsonl')
        embedding = EmbeddingProvider(config['providers']['embedding'], cache, run_dir / 'calls.jsonl')
        text_retriever = TextRetriever.load(text_dir, embedding, retrieval_settings)
        graph_retriever = (GraphRetriever.load(run_dir, embedding, retrieval_settings,
                                               config['indexing']['embedding_batch_size'], variant['normalization'])
                           if variant['graph'] else None)
        phase = 'query_analysis_and_retrieval'
        analysis = rewrite_query(args.question, history, chat, prompts['rewrite'], task=task,
                                  max_output_tokens=config['retrieval']['analysis_max_output_tokens'],
                                  artifact_dir=directory)
        with ThreadPoolExecutor(max_workers=2) as pool:
            text_future = pool.submit(text_retriever.retrieve, analysis.rewritten_query) if variant['text'] else None
            analysis, diagnostics = parse_query(analysis, chat, prompts['parse'],
                                                max_output_tokens=config['retrieval']['analysis_max_output_tokens'],
                                                artifact_dir=directory)
            graph_future = pool.submit(graph_retriever.retrieve, analysis) if graph_retriever else None
            text = text_future.result() if text_future else TextRetrievalResult(analysis.rewritten_query)
            graph = (graph_future.result() if graph_future else
                     GraphRetrievalResult(SeedResult(), PPRResult(skipped_reason='disabled_by_variant')))
        write_json(directory / 'analysis.json', to_dict(analysis))
        trace = {'query_id': query_id, 'variant': variant_name, 'variant_settings': variant,
                 'effective_retrieval_settings': retrieval_settings, 'analysis': to_dict(analysis), 'diagnostics': diagnostics,
                 'text': to_dict(text), 'graph': to_dict(graph),
                 'initial_chunk_ids': [item.id for item in text.fused],
                 'initial_concept_ids': [item.id for item in graph.ranked]}
        phase = 'expansion_and_integration'
        with GraphStore(knowledge_dir / 'graph.sqlite') as store:
            papers = {row[0] for row in store.connection.execute('SELECT paper_id FROM papers')}
            if papers != selected:
                raise ValueError('Graph paper set differs from query selection')
            expansion = expand_evidence(text, graph, store, text_to_graph=variant['text_to_graph'],
                                        graph_to_text=variant['graph_to_text'], include_normalized=variant['normalization'])
            bundle, selection = integrate_evidence(analysis, text, graph, expansion, store,
                                                    retrieval_settings, text_retriever.section_paths)
        trace.update(expansion=to_dict(expansion), selection=selection)
        write_json(directory / 'retrieval_trace.json', trace)
        write_json(directory / 'evidence_bundle.json', to_dict(bundle))
        phase = 'generation'
        generator = answer_question if analysis.task == 'qa' else recommend_methods
        generation_settings = {**config['generation'], 'allow_text_methods': not variant['graph']}
        generation_prompt = prompts[analysis.task]
        if not variant['graph']:
            generation_prompt += ('\nText-only ablation: no graph Method records are provided. For recommendations, '
                                  'identify complete methods strictly from cited chunks; set method_id=null and '
                                  'supply method_name. Do not invent graph identifiers or source methods.')
        answer, validation, budget = generator(bundle, chat, generation_prompt, schema,
                                                generation_settings, tokenizer=config['indexing']['tokenizer'],
                                                artifact_dir=directory)
        rendered, references = render_answer(answer, bundle)
        write_json(directory / 'answer.json', to_dict(answer))
        write_json(directory / 'answer_validation.json', validation)
        write_json(directory / 'references.json', references)
        atomic_write_text(directory / 'answer.md', rendered)
        trace.update(evidence_budget=budget, answer_validation=validation,
                     elapsed_seconds=round(time.monotonic() - started, 6))
        write_json(directory / 'retrieval_trace.json', trace)
        progress.finish('query', query_id, artifact=str(directory / 'answer.md'))
        log_event(run_dir / 'events.jsonl', 'answered', query_id=query_id, task=analysis.task,
                  chunks=len(bundle.chunks), concepts=len(bundle.raw_concepts) + len(bundle.normalized_concepts))
        print(rendered)
    except Exception as error:
        write_json(directory / 'failure.json', {'phase': phase, 'error_type': type(error).__name__,
                   'message': str(error) if type(error) is ValueError else None,
                   'raw_response': getattr(error, 'raw_response', None)})
        progress.finish('query', query_id, error_type=type(error).__name__)
        raise RuntimeError(f'Query failed during {phase} ({type(error).__name__}); inspect query artifacts') from None
