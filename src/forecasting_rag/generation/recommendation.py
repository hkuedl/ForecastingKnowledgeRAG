"""Scenario-specific recommendations over retrieved Methods and supporting passages."""
from . import generate_answer


def recommend_methods(bundle, provider, prompt, schema, settings, **kwargs):
    if bundle.query.task != 'recommendation':
        raise ValueError('Recommendation generation requires task=recommendation')
    return generate_answer(bundle, provider, prompt, schema, settings, **kwargs)
