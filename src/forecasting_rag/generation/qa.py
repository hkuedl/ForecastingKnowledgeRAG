"""Professional QA over the selected evidence bundle."""
from . import generate_answer


def answer_question(bundle, provider, prompt, schema, settings, **kwargs):
    if bundle.query.task != 'qa':
        raise ValueError('QA generation requires task=qa')
    return generate_answer(bundle, provider, prompt, schema, settings, **kwargs)
