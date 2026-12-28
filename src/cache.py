"""Three-level versioned SQLite cache for document, chunk, and reduction artifacts."""

import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Optional

from src import config

logger = logging.getLogger(__name__)


def build_cache_key(
    level: str,
    file_sha256: str,
    provider: str = "",
    model_id: str = "",
    chunk_sha256: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a deterministic SHA-256 cache key incorporating all version identifiers."""
    payload: Dict[str, Any] = {
        "level": level,
        "file_sha256": file_sha256,
        "chunk_sha256": chunk_sha256,
        "provider": provider,
        "model_id": model_id,
        "prompt_version": config.PROMPT_VERSION,
        "schema_version": config.SCHEMA_VERSION,
        "parser_version": config.PARSER_VERSION,
        "chunker_version": config.CHUNKER_VERSION,
    }
    if extra:
        payload["extra"] = extra
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PipelineCache:
    """Thread-safe local SQLite cache supporting document, chunk, and reduction levels."""

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        base_dir = Path(cache_dir or config.CACHE_DIR)
        base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = base_dir / "pipeline_cache.sqlite3"
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    level TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_file_level ON cache_entries(file_sha256, level)"
            )
            conn.commit()

    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve a cached JSON dict by key, returning None on miss or decode error."""
        try:
            with self._lock, self._connect() as conn:
                row = conn.execute(
                    "SELECT payload_json FROM cache_entries WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
            if not row:
                return None
            return json.loads(row[0])
        except Exception as e:
            logger.warning("Cache read failed for key=%s: %s", cache_key[:12], e)
            return None

    def set(
        self,
        cache_key: str,
        level: str,
        file_sha256: str,
        payload: Dict[str, Any],
    ) -> None:
        """Persist a JSON-serializable payload under the given key."""
        try:
            serialized = json.dumps(payload)
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO cache_entries
                        (cache_key, level, file_sha256, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cache_key, level, file_sha256, serialized, time.time()),
                )
                conn.commit()
        except Exception as e:
            logger.warning("Cache write failed for key=%s: %s", cache_key[:12], e)

    def delete_for_file(self, file_sha256: str, level: Optional[str] = None) -> int:
        """Invalidate cached entries for a specific file (optionally scoped to one level)."""
        with self._lock, self._connect() as conn:
            if level:
                cur = conn.execute(
                    "DELETE FROM cache_entries WHERE file_sha256 = ? AND level = ?",
                    (file_sha256, level),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM cache_entries WHERE file_sha256 = ?",
                    (file_sha256,),
                )
            conn.commit()
            return cur.rowcount
