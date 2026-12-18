"""Local SQLite persistence for explicit analysis runs."""
from datetime import datetime, timezone
from contextlib import contextmanager
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3

import pandas as pd


class HistoryStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv('DATAPILOT_DB_PATH', '.datapilot/history.sqlite3'))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute('''CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, name TEXT NOT NULL, rows INTEGER NOT NULL,
                target TEXT, original_json TEXT NOT NULL, clean_json TEXT NOT NULL, payload_json TEXT NOT NULL
            )''')

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def save(self, key, name, original, clean, payload):
        timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
        with self.connect() as connection:
            connection.execute('''INSERT INTO analyses (id, created_at, name, rows, target, original_json, clean_json, payload_json)
                                  VALUES (?, ?, ?, ?, ?, ?, ?, ?)''', (
                key, timestamp, name, len(original), payload.get('ml', {}).get('target'),
                original.to_json(orient='table', index=False, double_precision=15),
                clean.to_json(orient='table', index=False, double_precision=15),
                json.dumps(payload, ensure_ascii=False, allow_nan=False),
            ))
        return timestamp

    def list(self):
        with self.connect() as connection:
            rows = connection.execute('SELECT id, created_at, name, rows, target FROM analyses ORDER BY created_at DESC, rowid DESC').fetchall()
        return [dict(row) for row in rows]

    def load(self, key):
        with self.connect() as connection:
            row = connection.execute('SELECT * FROM analyses WHERE id = ?', (key,)).fetchone()
        if row is None:
            return None
        return {'name': row['name'], 'created_at': row['created_at'],
                'data': pd.read_json(StringIO(row['original_json']), orient='table'),
                'clean': pd.read_json(StringIO(row['clean_json']), orient='table'),
                'payload': json.loads(row['payload_json'])}
