"""Load small YAML sections; resolve project paths without invoking providers."""
from copy import deepcopy
from pathlib import Path
import yaml
from .runtime.artifacts import fingerprint

SECTIONS = ('corpus', 'extraction', 'normalization', 'indexing', 'retrieval',
            'generation', 'providers', 'linking')
PATH_KEYS = {'manifest_path', 'run_dir', 'concept_schema', 'relation_schema',
             'concept_prompt', 'relation_prompt', 'section_prompt', 'prompt',
             'answer_schema', 'qa_prompt', 'recommendation_prompt', 'rewrite_prompt', 'parse_prompt', 'ablations_path'}


class Config:
    def __init__(self, root, values):
        self.root = Path(root).resolve()
        self.values = deepcopy(values)

    def __getitem__(self, section):
        return self.values[section]

    def path(self, section, key):
        path = Path(self.values[section][key]).expanduser()
        return path if path.is_absolute() else (self.root / path).resolve()

    @property
    def fingerprint(self):
        return fingerprint(self.values)

    def validate(self):
        for section in SECTIONS:
            if not isinstance(self.values.get(section), dict):
                raise ValueError(f'Missing configuration section: {section}')
        for section, values in self.values.items():
            for key, value in values.items():
                if key in PATH_KEYS and (not isinstance(value, str) or not value):
                    raise ValueError(f'{section}.{key} must be a path string')
        positive = {'indexing': ['chunk_max_tokens', 'embedding_batch_size', 'bm25_k1'],
                    'extraction': ['workers', 'max_output_tokens'],
                    'normalization': ['candidate_top_k', 'batch_size'],
                    'linking': ['semantic_top_k'],
                    'retrieval': ['analysis_max_output_tokens', 'sparse_top_k', 'dense_top_k', 'rrf_k', 'text_initial_top_k',
                                  'seed_top_k_per_concept', 'graph_initial_top_k',
                                  'ppr_tolerance', 'ppr_max_iterations',
                                  'text_evidence_limit', 'graph_evidence_limit'],
                    'generation': ['max_evidence_tokens', 'max_output_tokens']}
        for section, keys in positive.items():
            for key in keys:
                value = self[section].get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                    raise ValueError(f'{section}.{key} must be positive')
        for section, keys in positive.items():
            for key in keys:
                if key not in {'bm25_k1', 'ppr_tolerance'} and not isinstance(self[section][key], int):
                    raise ValueError(f'{section}.{key} must be an integer')
        if not -1 <= self['linking']['semantic_min_similarity'] <= 1:
            raise ValueError('linking.semantic_min_similarity must be in [-1, 1]')
        if not 0 <= self['indexing']['bm25_b'] <= 1:
            raise ValueError('bm25_b must be in [0, 1]')
        if not 0 < self['retrieval']['ppr_alpha'] < 1 or self['retrieval']['relation_lambda'] < 0:
            raise ValueError('Invalid PPR parameters')
        fixed = [('generation', 'overflow_policy', 'error'),
                 ('generation', 'require_claim_citations', True),
                 ('indexing', 'cross_section_chunks', False),
                 ('indexing', 'chunk_overlap_tokens', 0),
                 ('normalization', 'singleton_for_unmatched', True),
                 ('normalization', 'domain_reverse_edges', False),
                 ('normalization', 'normalization_edges', ['normalized_as', 'has_instance']),
                 ('retrieval', 'include_paper_nodes', False),
                 ('retrieval', 'dangling_distribution', 'personalization'),
                 ('retrieval', 'expansion_hops', 1),
                 ('retrieval', 'graph_chunk_score', 'max_initial_concept_ppr'),
                 ('retrieval', 'deduplicate_after_branch_selection', True),
                 ('retrieval', 'semantic_link_candidates_in_evidence', False)]
        for section, key, expected in fixed:
            if self[section].get(key) != expected:
                raise ValueError(f'{section}.{key} is a fixed method boundary')
        if self['corpus']['input_format'] not in {'markdown', 'pdf'}:
            raise ValueError('corpus.input_format must be markdown or pdf')
        if self['extraction'].get('section_mode') not in {'llm', 'headings'}:
            raise ValueError('extraction.section_mode must be llm or headings')
        ids = self['corpus'].get('paper_ids')
        if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
            raise ValueError('corpus.paper_ids must be a list of strings')
        for kind in ('chat', 'embedding'):
            provider = self['providers'].get(kind, {})
            if provider.get('provider') != 'openai_compatible':
                raise ValueError('Only openai_compatible is implemented')
            for key in ('api_key_env', 'base_url_env'):
                if not isinstance(provider.get(key), str) or not provider[key]:
                    raise ValueError(f'providers.{kind}.{key} must name an environment variable')
            if provider.get('model') is not None and not isinstance(provider['model'], str):
                raise ValueError(f'providers.{kind}.model must be a string or null')
        return self


def load_config(root=None, config_dir=None, overrides=()):
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    directory = Path(config_dir) if config_dir else root / 'configs'
    if not directory.is_absolute():
        directory = root / directory
    values = {name: yaml.safe_load((directory / f'{name}.yaml').read_text())
              for name in SECTIONS}
    for override in overrides:
        key, separator, raw = override.partition('=')
        if not separator:
            raise ValueError('Overrides use section.key=value')
        parts = key.split('.')
        target = values
        for part in parts[:-1]:
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f'Unknown configuration key: {key}')
        target[parts[-1]] = yaml.safe_load(raw)
    return Config(root, values).validate()
