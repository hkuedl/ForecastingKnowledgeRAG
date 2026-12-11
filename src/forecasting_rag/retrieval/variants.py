"""Explicit query-time experimental variants; never modify the stored knowledge base."""
import yaml


def load_variant(config, name):
    profiles = yaml.safe_load(config.path('retrieval', 'ablations_path').read_text(encoding='utf-8'))
    if name not in profiles:
        raise ValueError(f'Unknown query variant: {name}')
    profile = {**profiles['full'], **(profiles[name] or {})}
    if set(profile) != {'text', 'graph', 'normalization', 'relation_weighting', 'text_to_graph', 'graph_to_text'}:
        raise ValueError('Invalid ablation profile keys')
    if any(type(value) is not bool for value in profile.values()) or not (profile['text'] or profile['graph']):
        raise ValueError('A variant needs boolean flags and at least one retrieval branch')
    settings = dict(config['retrieval'])
    if not profile['relation_weighting']:
        settings['relation_lambda'] = 0.0
    # Give a single branch the same maximum total chunk allowance as the full method.
    total = settings['text_evidence_limit'] + settings['graph_evidence_limit']
    if not profile['graph']:
        settings['text_evidence_limit'] = total
        settings['text_initial_top_k'] = max(settings['text_initial_top_k'], total)
    if not profile['text']:
        settings['graph_evidence_limit'] = total
    return profile, settings
