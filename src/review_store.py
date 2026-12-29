"""Separate SQLite store for human review decisions (accept / correct).

Stored in its own database file (`review_decisions.sqlite3`), strictly isolated
from the LLM extraction cache (`pipeline_cache.sqlite3`), so clearing the cache
never discards human review decisions and edits never mutate cached LLM outputs.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, List, Literal, Optional

from src import config

logger = logging.getLogger(__name__)

ReviewDecision = Literal["accepted", "corrected"]


class ReviewStore:
    """Thread-safe persistent SQLite store for human accept/correct overrides."""

    def __init__(self, cache_dir: Optional[str] = None, db_filename: str = "review_decisions.sqlite3") -> None:
        base_dir = Path(cache_dir or config.CACHE_DIR)
        base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = base_dir / db_filename
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS field_reviews (
                    doc_sha256 TEXT NOT NULL,
                    field_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    corrected_value TEXT,
                    reviewer_note TEXT,
                    original_value TEXT,
                    original_review_status TEXT,
                    prompt_version TEXT,
                    schema_version TEXT,
                    parser_version TEXT,
                    chunker_version TEXT,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (doc_sha256, field_id)
                )
                """
            )
            conn.commit()

    def save_decision(
        self,
        *,
        doc_sha256: str,
        field_id: str,
        decision: ReviewDecision,
        corrected_value: Optional[str] = None,
        reviewer_note: Optional[str] = None,
        original_value: Optional[str] = None,
        original_review_status: Optional[str] = None,
        prompt_version: str = "",
        schema_version: str = "",
        parser_version: str = "",
        chunker_version: str = "",
    ) -> None:
        """Persist or overwrite a human review decision for one (document, field)."""
        if decision not in ("accepted", "corrected"):
            raise ValueError(f"Unsupported review decision '{decision}'. Expected 'accepted' or 'corrected'.")
        clean_corrected = (corrected_value or "").strip() or None if decision == "corrected" else None
        clean_note = (reviewer_note or "").strip() or None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO field_reviews (
                    doc_sha256, field_id, decision, corrected_value, reviewer_note,
                    original_value, original_review_status,
                    prompt_version, schema_version, parser_version, chunker_version,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_sha256,
                    field_id,
                    decision,
                    clean_corrected,
                    clean_note,
                    original_value,
                    original_review_status,
                    prompt_version or config.PROMPT_VERSION,
                    schema_version or config.SCHEMA_VERSION,
                    parser_version or config.PARSER_VERSION,
                    chunker_version or config.CHUNKER_VERSION,
                    time.time(),
                ),
            )
            conn.commit()

    def get_for_document(self, doc_sha256: str) -> Dict[str, Dict[str, Any]]:
        """Return all saved review decisions keyed by `field_id` for a document."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT field_id, decision, corrected_value, reviewer_note,
                       original_value, original_review_status,
                       prompt_version, schema_version, parser_version, chunker_version,
                       updated_at
                FROM field_reviews
                WHERE doc_sha256 = ?
                """,
                (doc_sha256,),
            ).fetchall()
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            out[r[0]] = {
                "field_id": r[0],
                "decision": r[1],
                "corrected_value": r[2],
                "reviewer_note": r[3],
                "original_value": r[4],
                "original_review_status": r[5],
                "prompt_version": r[6],
                "schema_version": r[7],
                "parser_version": r[8],
                "chunker_version": r[9],
                "updated_at": r[10],
            }
        return out

    def delete_decision(self, doc_sha256: str, field_id: str) -> int:
        """Remove a saved review decision for one (document, field)."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM field_reviews WHERE doc_sha256 = ? AND field_id = ?",
                (doc_sha256, field_id),
            )
            conn.commit()
            return cur.rowcount

    def list_all(self) -> List[Dict[str, Any]]:
        """Return all saved decisions across documents (useful for audit export)."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_sha256, field_id, decision, corrected_value, reviewer_note, updated_at FROM field_reviews"
            ).fetchall()
        return [
            {
                "doc_sha256": r[0],
                "field_id": r[1],
                "decision": r[2],
                "corrected_value": r[3],
                "reviewer_note": r[4],
                "updated_at": r[5],
            }
            for r in rows
        ]
