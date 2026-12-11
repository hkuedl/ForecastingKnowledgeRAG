"""Minimal OpenAI-compatible HTTP transport, with no automatic retries."""
from dataclasses import asdict, dataclass
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from ..runtime.logging import log_event


class ProviderError(RuntimeError):
    def __init__(self, message, raw_response=None):
        super().__init__(message)
        self.raw_response = raw_response


@dataclass
class ModelResult:
    data: object
    model: str
    usage: dict
    status: str = 'completed'
    request_id: str | None = None
    cached: bool = False
    raw_response: dict | None = None


class Provider:
    def __init__(self, settings, cache=None, log_path=None, timeout=120):
        self.settings = dict(settings)
        self.cache = cache
        self.log_path = log_path
        self.timeout = timeout

    def request(self, endpoint, payload, *, validator=None, identity=None):
        model = self.settings.get('model')
        if not model or not model.strip():
            raise ValueError('Select a provider model before execution')
        base = os.environ.get(self.settings['base_url_env'], 'https://api.openai.com/v1').rstrip('/')
        if not base.startswith(('https://', 'http://')) or '@' in base or '?' in base or '#' in base:
            raise ValueError('Use a plain HTTP(S) provider URL without credentials or query parameters')
        body = {'model': model, **payload}
        cache_identity = {'version': 1, 'provider': self.settings['provider'],
                          'base_url': base, 'endpoint': endpoint, 'body': body,
                          'validation': identity}
        key = self.cache.key(cache_identity) if self.cache else None
        if self.cache:
            cached = self.cache.get(key)
            if cached is not None:
                result = ModelResult(**cached)
                if validator:
                    result.data = validator(result.data)
                result.cached = True
                self._log(endpoint, model, 'cache_hit', result=result)
                return result
        secret = os.environ.get(self.settings['api_key_env'])
        if not secret:
            raise ValueError(f'Missing environment variable {self.settings["api_key_env"]}')
        raw = None
        started = time.monotonic()
        try:
            request = Request(base + '/' + endpoint, data=json.dumps(body).encode(),
                              headers={'Authorization': 'Bearer ' + secret,
                                       'Content-Type': 'application/json'}, method='POST')
            with urlopen(request, timeout=self.timeout) as response:
                raw = json.load(response)
                request_id = response.headers.get('x-request-id')
            data = self.parse(raw)
            if validator:
                data = validator(data)
            result = ModelResult(data, raw.get('model', model), raw.get('usage') or {},
                                 request_id=request_id, raw_response=raw)
        except HTTPError as error:
            self._log(endpoint, model, 'failed', http_status=error.code)
            raise ProviderError(f'Provider HTTP {error.code}') from None
        except (URLError, TimeoutError, OSError):
            self._log(endpoint, model, 'failed', error_type='transport')
            raise ProviderError('Provider transport failed') from None
        except (ValueError, KeyError, IndexError, TypeError):
            self._log(endpoint, model, 'failed', error_type='response_validation')
            raise ProviderError('Provider returned an invalid or incomplete response', raw_response=raw) from None
        if self.cache:
            self.cache.put(key, asdict(result))
        self._log(endpoint, model, 'completed', result=result,
                  elapsed_seconds=round(time.monotonic() - started, 3))
        return result

    def _log(self, endpoint, model, status, result=None, **metadata):
        if self.log_path:
            log_event(self.log_path, 'model_call', endpoint=endpoint,
                      configured_model=model, status=status,
                      returned_model=result.model if result else None,
                      usage=result.usage if result else {}, **metadata)

    def parse(self, raw):
        raise NotImplementedError
