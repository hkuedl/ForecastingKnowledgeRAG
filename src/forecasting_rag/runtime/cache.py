"""Content-addressed successful model responses, scoped to a run."""
from pathlib import Path
from .artifacts import fingerprint, read_json, write_json


class ResponseCache:
    def __init__(self, directory):
        self.directory = Path(directory)

    def key(self, request):
        return fingerprint(request)

    def get(self, key):
        path = self.directory / f'{key}.json'
        return read_json(path) if path.exists() else None

    def put(self, key, result):
        write_json(self.directory / f'{key}.json', result)
