import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ragvault.chunker import Chunk, VaultFile, chunk_note

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes(
    path TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    mtime REAL NOT NULL,
    content_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_path TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    breadcrumb TEXT NOT NULL,
    display_text TEXT NOT NULL,
    embed_text TEXT NOT NULL,
    links TEXT NOT NULL DEFAULT '[]',
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_note ON chunks(note_path);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class StoreError(Exception):
    pass


class EmptyIndexError(StoreError):
    pass


@dataclass
class ChunkRow:
    id: int
    note_path: str
    title: str
    breadcrumb: str
    display_text: str
    embed_text: str
    links: list[str]


@dataclass
class SyncStats:
    added: int = 0
    changed: int = 0
    deleted: int = 0
    unchanged: int = 0
    embedded: int = 0


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.db = sqlite3.connect(db_path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def sync(self, files: list[VaultFile], embedder) -> SyncStats:
        try:
            return self._sync(files, embedder)
        except Exception:
            self.db.rollback()
            raise

    def _sync(self, files: list[VaultFile], embedder) -> SyncStats:
        stats = SyncStats()
        existing = dict(self.db.execute("SELECT path, content_hash FROM notes"))
        seen = set()
        pending: list[Chunk] = []

        for file in files:
            seen.add(file.rel_path)
            digest = hashlib.sha256(file.content.encode()).hexdigest()
            if existing.get(file.rel_path) == digest:
                stats.unchanged += 1
                continue
            chunks = chunk_note(file.rel_path, file.content)
            if file.rel_path in existing:
                stats.changed += 1
            else:
                stats.added += 1
            title = chunks[0].title if chunks else Path(file.rel_path).stem
            self.db.execute("DELETE FROM chunks WHERE note_path = ?", (file.rel_path,))
            self.db.execute(
                "INSERT OR REPLACE INTO notes(path, title, mtime, content_hash) VALUES(?,?,?,?)",
                (file.rel_path, title, file.mtime, digest),
            )
            pending.extend(chunks)

        for path in set(existing) - seen:
            self.db.execute("DELETE FROM notes WHERE path = ?", (path,))
            stats.deleted += 1

        if pending:
            vectors = embedder.embed_documents([c.embed_text for c in pending])
            self.db.executemany(
                "INSERT INTO chunks(note_path, breadcrumb, display_text, embed_text, links, embedding)"
                " VALUES(?,?,?,?,?,?)",
                [
                    (
                        c.note_path,
                        c.breadcrumb,
                        c.display_text,
                        c.embed_text,
                        json.dumps(c.links),
                        vectors[i].astype(np.float32).tobytes(),
                    )
                    for i, c in enumerate(pending)
                ],
            )
            stats.embedded = len(pending)

        self.set_meta("last_index", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.db.commit()
        return stats

    def load(self) -> tuple[np.ndarray, list[ChunkRow]]:
        cursor = self.db.execute(
            "SELECT c.id, c.note_path, n.title, c.breadcrumb, c.display_text,"
            " c.embed_text, c.links, c.embedding"
            " FROM chunks c JOIN notes n ON n.path = c.note_path ORDER BY c.id"
        )
        rows: list[ChunkRow] = []
        blobs: list[bytes] = []
        for id_, path, title, crumb, display, embed_text, links, blob in cursor:
            rows.append(ChunkRow(id_, path, title, crumb, display, embed_text, json.loads(links)))
            blobs.append(blob)
        if not rows:
            raise EmptyIndexError("No index found — run: python -m ragvault index")
        if len({len(b) for b in blobs}) > 1:
            raise StoreError(
                "Index has mixed embedding dimensions (embed model changed?) — "
                "rebuild with: python -m ragvault index --rebuild"
            )
        matrix = np.stack([np.frombuffer(b, dtype=np.float32) for b in blobs])
        return matrix, rows

    def stats(self) -> dict:
        notes = self.db.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        meta = dict(self.db.execute("SELECT key, value FROM meta"))
        return {
            "notes": notes,
            "chunks": chunks,
            "embed_model": meta.get("embed_model"),
            "last_index": meta.get("last_index"),
            "db_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?,?)", (key, value))
        self.db.commit()

    def close(self) -> None:
        self.db.close()
