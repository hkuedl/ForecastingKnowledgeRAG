"""Persist only explicitly selected operational metadata."""
import json
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def log_event(path, event, **fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'time': utc_now(), 'event': event, **fields},
                                ensure_ascii=False, allow_nan=False) + '\n')
