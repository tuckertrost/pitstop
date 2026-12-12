"""Pitstop's data in one SQLite file, `pitstop.db`.

Each chunk is stored three ways, linked by `chunk_id`:

- `chunks`: its text, heading and pages;
- `chunk_vectors`: its embedding, for search by meaning (sqlite-vec);
- `chunk_fts`: its words, for search by keyword (SQLite's FTS5).

`SqliteStore.build` opens the file for ingestion, creating it if needed. `SqliteStore.open` is
for the apps: read-only, so they can't change the data.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import sqlite_vec

from pitstop.core.models import Chunk, Document, EmbeddingInfo, ScoredChunk, Vehicle
from pitstop.core.store import StoreError

# The vector table's size is set by the embedding model, hence the {dims}.
SCHEMA = """
CREATE TABLE build_info (           -- what made the embeddings; one row per EmbeddingInfo field
  key          TEXT PRIMARY KEY,
  value        TEXT NOT NULL
);

CREATE TABLE vehicles (
  vehicle_id   TEXT PRIMARY KEY,
  year         INTEGER NOT NULL,
  make         TEXT NOT NULL,
  model        TEXT NOT NULL,
  source_names TEXT NOT NULL        -- JSON
);

CREATE TABLE documents (
  document_id  TEXT PRIMARY KEY,
  vehicle_id   TEXT NOT NULL REFERENCES vehicles,
  kind         TEXT NOT NULL,
  title        TEXT,
  source_url   TEXT,
  retrieved_on TEXT,
  page_count   INTEGER
);

CREATE TABLE chunks (
  chunk_id     TEXT PRIMARY KEY,
  vehicle_id   TEXT NOT NULL REFERENCES vehicles,
  document_id  TEXT NOT NULL REFERENCES documents,
  heading_path TEXT NOT NULL,
  page_start   INTEGER,             -- printed page numbers, for citations
  page_end     INTEGER,
  source_file  TEXT NOT NULL,       -- where it starts in the PDF, for tracing
  source_page  INTEGER NOT NULL,
  kind         TEXT NOT NULL,
  text         TEXT NOT NULL,
  token_count  INTEGER NOT NULL
);

CREATE VIRTUAL TABLE chunk_vectors USING vec0(
  chunk_id     TEXT PRIMARY KEY,
  vehicle_id   TEXT PARTITION KEY,  -- search only inside one vehicle
  embedding    FLOAT[{dims}] distance_metric=cosine
);

-- porter: "checking" also finds "check" and "checks".
CREATE VIRTUAL TABLE chunk_fts USING fts5(
  chunk_id UNINDEXED, vehicle_id UNINDEXED, heading_path, text, tokenize = 'porter unicode61'
);
"""

CHUNK_COLUMNS = (
    "chunk_id, vehicle_id, document_id, heading_path, page_start, page_end, "
    "source_file, source_page, kind, text, token_count"
)
# The same, for queries that join `chunks` (as c) with a search table.
JOINED_COLUMNS = ", ".join(f"c.{name}" for name in CHUNK_COLUMNS.split(", "))


class SqliteStore:
    """A `Store` in one SQLite file. Use it in a `with` block, or call `close`."""

    def __init__(self, connection: sqlite3.Connection, embedding_info: EmbeddingInfo) -> None:
        self._db = connection
        self._embedding_info = embedding_info

    @classmethod
    def open(cls, path: Path) -> SqliteStore:
        """Open an existing file, read-only."""
        if not path.exists():
            raise StoreError(f"{path} not found. Build it with `pitstop-ingest build`.")
        db = _connect(f"{path.resolve().as_uri()}?mode=ro")
        try:
            return cls(db, _read_info(db, path))
        except BaseException:
            db.close()
            raise

    @classmethod
    def build(cls, path: Path, embedding_info: EmbeddingInfo) -> SqliteStore:
        """Open a file to write to, creating it and its tables if needed.

        A file whose embeddings were made another way is refused: mixing the two would give
        wrong search results without any error.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        db = _connect(path.resolve().as_uri())
        try:
            if new:
                _create_tables(db, embedding_info)
            elif (existing := _read_info(db, path)) != embedding_info:
                raise StoreError(
                    f"{path} holds embeddings from {existing.describe()}, not "
                    f"{embedding_info.describe()}. Delete it and build every vehicle again."
                )
            return cls(db, embedding_info)
        except BaseException:
            db.close()
            raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> SqliteStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- reading ------------------------------------------------------------------------

    @property
    def embedding_info(self) -> EmbeddingInfo:
        return self._embedding_info

    def get_vehicle(self, vehicle_id: str) -> Vehicle | None:
        row = self._db.execute(
            "SELECT vehicle_id, year, make, model, source_names FROM vehicles WHERE vehicle_id = ?",
            (vehicle_id,),
        ).fetchone()
        return _vehicle(row) if row else None

    def list_vehicles(self) -> list[Vehicle]:
        rows = self._db.execute(
            "SELECT vehicle_id, year, make, model, source_names FROM vehicles ORDER BY vehicle_id"
        )
        return [_vehicle(row) for row in rows]

    def get_chunk(self, chunk_id: str) -> Chunk:
        row = self._db.execute(
            f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            raise KeyError(chunk_id)
        return Chunk(*row)

    def chunks_on_page(self, vehicle_id: str, page: int) -> list[Chunk]:
        rows = self._db.execute(
            f"""
            SELECT {CHUNK_COLUMNS} FROM chunks
            WHERE vehicle_id = ? AND ? BETWEEN page_start AND COALESCE(page_end, page_start)
            ORDER BY chunk_id
            """,
            (vehicle_id, page),
        )
        return [Chunk(*row) for row in rows]

    def vector_search(
        self, vehicle_id: str, embedding: Sequence[float], k: int
    ) -> list[ScoredChunk]:
        if len(embedding) != self._embedding_info.dims:
            raise StoreError(
                f"The question's embedding has {len(embedding)} dimensions; "
                f"stored ones have {self._embedding_info.dims}."
            )
        rows = self._db.execute(
            f"""
            SELECT {JOINED_COLUMNS}, 1 - v.distance
            FROM chunk_vectors v JOIN chunks c ON c.chunk_id = v.chunk_id
            WHERE v.vehicle_id = ? AND v.embedding MATCH ? AND v.k = ?
            ORDER BY v.distance, c.chunk_id
            """,
            (vehicle_id, sqlite_vec.serialize_float32(list(embedding)), k),
        )
        return [ScoredChunk(Chunk(*row[:-1]), row[-1]) for row in rows]

    def keyword_search(self, vehicle_id: str, query: str, k: int) -> list[ScoredChunk]:
        match = fts_query(query)
        if not match:
            return []
        # bm25() is lower for better matches, so it's negated into a score.
        rows = self._db.execute(
            f"""
            SELECT {JOINED_COLUMNS}, -bm25(chunk_fts)
            FROM chunk_fts JOIN chunks c ON c.chunk_id = chunk_fts.chunk_id
            WHERE chunk_fts MATCH ? AND chunk_fts.vehicle_id = ?
            ORDER BY bm25(chunk_fts), c.chunk_id
            LIMIT ?
            """,
            (match, vehicle_id, k),
        )
        return [ScoredChunk(Chunk(*row[:-1]), row[-1]) for row in rows]

    # --- writing ------------------------------------------------------------------------

    def replace_vehicle(
        self,
        vehicle: Vehicle,
        documents: Sequence[Document],
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Store a vehicle, replacing everything stored for it before.

        It's one transaction: if anything fails, the old data stays as it was.
        `embeddings[i]` belongs to `chunks[i]`.
        """
        vehicle_id = vehicle.vehicle_id
        if any(item.vehicle_id != vehicle_id for item in (*documents, *chunks)):
            raise ValueError(f"every document and chunk must belong to {vehicle_id}")
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")

        with self._db as db:
            for table in ("chunk_fts", "chunk_vectors", "chunks", "documents", "vehicles"):
                db.execute(f"DELETE FROM {table} WHERE vehicle_id = ?", (vehicle_id,))
            db.execute(
                "INSERT INTO vehicles VALUES (?, ?, ?, ?, ?)",
                (
                    vehicle_id,
                    vehicle.year,
                    vehicle.make,
                    vehicle.model,
                    json.dumps(vehicle.source_names),
                ),
            )
            db.executemany(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        d.document_id,
                        d.vehicle_id,
                        d.kind,
                        d.title,
                        d.source_url,
                        d.retrieved_on,
                        d.page_count,
                    )
                    for d in documents
                ],
            )
            db.executemany(
                f"INSERT INTO chunks ({CHUNK_COLUMNS}) VALUES ({', '.join('?' * 11)})",
                [
                    (
                        c.chunk_id,
                        c.vehicle_id,
                        c.document_id,
                        c.heading_path,
                        c.page_start,
                        c.page_end,
                        c.source_file,
                        c.source_page,
                        c.kind,
                        c.text,
                        c.token_count,
                    )
                    for c in chunks
                ],
            )
            db.executemany(
                "INSERT INTO chunk_vectors (chunk_id, vehicle_id, embedding) VALUES (?, ?, ?)",
                [
                    (c.chunk_id, vehicle_id, sqlite_vec.serialize_float32(list(embedding)))
                    for c, embedding in zip(chunks, embeddings, strict=True)
                ],
            )
            db.executemany(
                "INSERT INTO chunk_fts (chunk_id, vehicle_id, heading_path, text) "
                "VALUES (?, ?, ?, ?)",
                [(c.chunk_id, vehicle_id, c.heading_path, c.text) for c in chunks],
            )


def fts_query(text: str) -> str:
    """Turn a question into an FTS5 query: any of its words, best matches first.

    FTS5 has its own query language, where "-", ":", "*" or a word such as NOT would cause an
    error or change the meaning. Quoting each word makes it plain text. A word such as "0W-20"
    stays together, so its parts must be found side by side. Control characters count as
    spaces: SQLite takes a NUL as the end of the query.
    """
    plain = "".join(char if char.isprintable() else " " for char in text)
    words = (word.replace('"', "") for word in plain.split())
    return " OR ".join(f'"{word}"' for word in words if any(char.isalnum() for char in word))


def _connect(uri: str) -> sqlite3.Connection:
    db = sqlite3.connect(uri, uri=True)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.execute("PRAGMA foreign_keys = ON")
    return db


def _create_tables(db: sqlite3.Connection, info: EmbeddingInfo) -> None:
    db.executescript(SCHEMA.format(dims=info.dims))
    with db:
        db.executemany(
            "INSERT INTO build_info VALUES (?, ?)",
            [
                ("embed_model", info.model),
                ("embed_dims", str(info.dims)),
                ("embed_runtime", info.runtime),
            ],
        )


def _read_info(db: sqlite3.Connection, path: Path) -> EmbeddingInfo:
    try:
        info = dict(db.execute("SELECT key, value FROM build_info").fetchall())
        return EmbeddingInfo(info["embed_model"], int(info["embed_dims"]), info["embed_runtime"])
    except (sqlite3.DatabaseError, KeyError) as exc:
        raise StoreError(
            f"{path} isn't a finished Pitstop database ({exc}). Delete it and build it again."
        ) from exc


def _vehicle(row: tuple) -> Vehicle:
    return Vehicle(*row[:4], source_names=json.loads(row[4]))
