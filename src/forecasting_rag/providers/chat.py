"""JSON-object generation with local JSON Schema validation."""
import json
from jsonschema import validators, ValidationError
from .base import Provider


class ChatProvider(Provider):
    def generate(self, system, user, schema, *, max_output_tokens=4000, **parameters):
        validator_class = validators.validator_for(schema)
        validator_class.check_schema(schema)
        validator = validator_class(schema)

        def validate(data):
            try:
                validator.validate(data)
            except ValidationError:
                raise ValueError('Output does not match schema') from None
            return data

        instructions = system + '\nReturn one JSON object matching this JSON Schema:\n' + json.dumps(schema)
        payload = {'messages': [{'role': 'system', 'content': instructions},
                                {'role': 'user', 'content': user}],
                   'response_format': {'type': 'json_object'},
                   'max_completion_tokens': max_output_tokens}
        if parameters.keys() & {'model', 'messages', 'response_format', 'max_completion_tokens'}:
            raise ValueError('Reserved chat request parameter')
        payload.update(parameters)
        return self.request('chat/completions', payload, validator=validate, identity=schema)

    def parse(self, raw):
        choice = raw['choices'][0]
        if choice.get('finish_reason') != 'stop' or choice['message'].get('refusal'):
            raise ValueError('Incomplete or refused response')
        return json.loads(choice['message']['content'])
