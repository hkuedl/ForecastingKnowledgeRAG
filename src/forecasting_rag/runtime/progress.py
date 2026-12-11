"""One writer per run; explicit retry of interrupted or failed items."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
from .artifacts import fingerprint, read_json, write_json
from .logging import utc_now


class RunProgress:
    def __init__(self, run_dir, identity):
        self.directory = Path(run_dir)
        self.identity = identity
        self.path = self.directory / 'progress.json'
        self.state = None

    @contextmanager
    def locked(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / 'run.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another writer is using this run directory') from None
            try:
                digest = fingerprint(self.identity)
                self.state = read_json(self.path) if self.path.exists() else {
                    'fingerprint': digest, 'identity': self.identity, 'items': {}}
                if self.state['fingerprint'] != digest:
                    raise ValueError('Run inputs/configuration changed; choose a new run directory')
                write_json(self.path, self.state)
                yield self
            finally:
                self.state = None
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _items(self):
        if self.state is None:
            raise RuntimeError('Progress updates require the run lock')
        return self.state['items']

    def start(self, stage, item_id, retry_failed=False, *, restart_completed=False):
        key = f'{stage}:{item_id}'
        previous = self._items().get(key)
        if previous and previous['status'] == 'completed' and not restart_completed:
            return False
        if previous and previous['status'] != 'completed' and not retry_failed:
            raise RuntimeError('Item failed/interrupted; use explicit retry_failed')
        self._items()[key] = {'stage': stage, 'item_id': item_id,
                             'status': 'running', 'updated_at': utc_now()}
        write_json(self.path, self.state)
        return True

    def finish(self, stage, item_id, *, error_type=None, artifact=None):
        key = f'{stage}:{item_id}'
        item = self._items()[key]
        item.update(status='failed' if error_type else 'completed',
                    updated_at=utc_now(), error_type=error_type, artifact=artifact)
        write_json(self.path, self.state)
