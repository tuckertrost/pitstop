"""Pitstop's data in one SQLite file, `pitstop.db`.

Each chunk is stored three ways, linked by `chunk_id`:

- `chunks`: its text, heading and pages;
- `chunk_vectors`: its embedding, for search by meaning (sqlite-vec);
- `chunk_fts`: its words, for search by keyword (SQLite's FTS5).

A described picture has a row in both search tables too, with the `chunk_id` of the chunk it
belongs to. So "the light that looks like a horseshoe" finds the text that explains the light,
though that text never says what the light looks like.

`figures` has each different picture once, and `figure_occurrences` every place one is printed.
The pictures themselves are WebP files in a `figures` folder beside the database.

Recalls, complaints, MPG and trouble codes have their own tables, in `sqlite_car_data.py`.

`SqliteStore.build` opens the file for ingestion, creating it if needed. `SqliteStore.open` is
for the apps: read-only, so they can't change the data.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path

import sqlite_vec

from pitstop.core.car_data import (
    CarData,
    Complaint,
    Recall,
    SafetyRating,
    Snapshot,
    TroubleCode,
    Tsb,
    Variant,
)
from pitstop.core.models import Chunk, Document, EmbeddingInfo, Figure, ScoredChunk, Vehicle
from pitstop.core.sqlite_car_data import (
    TABLES,
    delete_car_data,
    has_codes,
    insert_car_data,
    read_code,
    read_snapshot,
    replace_codes,
)
from pitstop.core.store import StoreError

# Raise this when the tables change, so a file with the old ones is refused with a clear message.
SCHEMA_VERSION = "7"

VEHICLE_COLUMNS = "vehicle_id, year, make, model, power, source_names"

# The vector table's size is set by the embedding model, hence the {dims}.
SCHEMA = """
CREATE TABLE build_info (           -- SCHEMA_VERSION, and one row per EmbeddingInfo field
  key          TEXT PRIMARY KEY,
  value        TEXT NOT NULL
);

CREATE TABLE vehicles (
  vehicle_id   TEXT PRIMARY KEY,
  year         INTEGER NOT NULL,
  make         TEXT NOT NULL,
  model        TEXT NOT NULL,
  power        TEXT NOT NULL,       -- JSON: which versions the manual covers, such as ["gas"]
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

CREATE TABLE figures (              -- a picture, stored once and shared across vehicles
  figure_id    TEXT PRIMARY KEY,    -- "honda/3f9a1c04d2e7", for figures/honda/3f9a1c04d2e7.webp
  width        INTEGER NOT NULL,
  height       INTEGER NOT NULL,
  words        TEXT NOT NULL,       -- the words in it, and how it looks; '' if not described
  looks        TEXT NOT NULL
);

CREATE TABLE figure_occurrences (   -- each place a picture is printed, in the manual's order
  figure_id    TEXT NOT NULL REFERENCES figures,
  vehicle_id   TEXT NOT NULL REFERENCES vehicles,
  chunk_id     TEXT REFERENCES chunks,
  kind         TEXT NOT NULL,
  name         TEXT NOT NULL,
  page         INTEGER,
  source_file  TEXT NOT NULL,
  source_page  INTEGER NOT NULL
);

-- Both search tables have one row for a chunk's text, and one for each described picture in it.
CREATE VIRTUAL TABLE chunk_vectors USING vec0(
  vehicle_id   TEXT PARTITION KEY,  -- search only inside one vehicle
  embedding    FLOAT[{dims}] distance_metric=cosine,
  +chunk_id    TEXT,
  +figure_id   TEXT                 -- '' for the chunk's own text
);

-- porter: "checking" also finds "check" and "checks".
CREATE VIRTUAL TABLE chunk_fts USING fts5(
  chunk_id UNINDEXED, vehicle_id UNINDEXED, figure_id UNINDEXED, heading_path, text,
  tokenize = 'porter unicode61'
);
"""

CHUNK_COLUMNS = (
    "chunk_id, vehicle_id, document_id, heading_path, page_start, page_end, "
    "source_file, source_page, kind, text, token_count"
)
# The same, for queries that join `chunks` (as c) with a search table.
JOINED_COLUMNS = ", ".join(f"c.{name}" for name in CHUNK_COLUMNS.split(", "))
OCCURRENCE_COLUMNS = "figure_id, vehicle_id, chunk_id, kind, name, page, source_file, source_page"

# The chunks with a described picture. A picture is found through its chunk, so one without a
# chunk can't be, and one that is in a chunk twice counts once.
DESCRIBED_IN_CHUNKS = """
    SELECT DISTINCT o.chunk_id, o.vehicle_id, o.figure_id
    FROM figure_occurrences o JOIN figures f ON f.figure_id = o.figure_id
    WHERE o.chunk_id IS NOT NULL AND (f.words <> '' OR f.looks <> '')"""
ADD_VECTOR = (
    "INSERT INTO chunk_vectors (chunk_id, vehicle_id, figure_id, embedding) VALUES (?, ?, ?, ?)"
)
ADD_WORDS = (
    "INSERT INTO chunk_fts (chunk_id, vehicle_id, figure_id, heading_path, text) "
    "VALUES (?, ?, ?, ?, ?)"
)


class SqliteStore:
    """A `Store` in one SQLite file. Use it in a `with` block, or call `close`."""

    def __init__(
        self, connection: sqlite3.Connection, embedding_info: EmbeddingInfo, figures_dir: Path
    ) -> None:
        self._db = connection
        self._embedding_info = embedding_info
        self.figures_dir = figures_dir

    @classmethod
    def open(cls, path: Path) -> SqliteStore:
        """Open an existing file, read-only."""
        if not path.exists():
            raise StoreError(f"{path} not found. Build it with `pitstop-ingest build`.")
        db = _connect(f"{path.resolve().as_uri()}?mode=ro")
        try:
            return cls(db, _read_info(db, path), path.parent / "figures")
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
            return cls(db, embedding_info, path.parent / "figures")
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
            f"SELECT {VEHICLE_COLUMNS} FROM vehicles WHERE vehicle_id = ?",
            (vehicle_id,),
        ).fetchone()
        return _vehicle(row) if row else None

    def list_vehicles(self) -> list[Vehicle]:
        rows = self._db.execute(f"SELECT {VEHICLE_COLUMNS} FROM vehicles ORDER BY vehicle_id")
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

    def figures_for_chunks(self, chunk_ids: Sequence[str]) -> list[Figure]:
        return self._figures(f"o.chunk_id IN ({', '.join('?' * len(chunk_ids))})", chunk_ids)

    def figures_on_page(self, vehicle_id: str, page: int) -> list[Figure]:
        return self._figures("o.vehicle_id = ? AND o.page = ?", (vehicle_id, page))

    def figures(self, vehicle_id: str) -> list[Figure]:
        """All of a vehicle's pictures, in the manual's order."""
        return self._figures("o.vehicle_id = ?", (vehicle_id,))

    def _figures(self, where: str, values: Sequence[object]) -> list[Figure]:
        columns = ", ".join(f"o.{name}" for name in OCCURRENCE_COLUMNS.split(", "))
        rows = self._db.execute(
            f"""
            SELECT {columns}, f.width, f.height, f.words, f.looks
            FROM figure_occurrences o JOIN figures f ON f.figure_id = o.figure_id
            WHERE {where}
            ORDER BY o.rowid
            """,
            tuple(values),
        )
        return [Figure(*row) for row in rows]

    def figure_bytes(self, figure_id: str) -> bytes:
        # Only IDs in the database are read, so a made-up one can't reach other files.
        if figure_id not in self.figure_ids():
            raise KeyError(figure_id)
        path = self.figures_dir / f"{figure_id}.webp"
        try:
            return path.read_bytes()
        except FileNotFoundError:
            raise StoreError(f"{path} is missing. Run `pitstop-ingest build` again.") from None

    def figure_ids(self, *, except_vehicle: str | None = None) -> set[str]:
        """The IDs of all stored pictures, or of those that the other vehicles use."""
        rows = self._db.execute(
            "SELECT DISTINCT figure_id FROM figure_occurrences WHERE vehicle_id IS NOT ?",
            (except_vehicle,),
        )
        return {figure_id for (figure_id,) in rows}

    def recalls(self, vehicle_id: str) -> Snapshot[Recall] | None:
        return read_snapshot(self._db, vehicle_id, "recalls")

    def complaints(self, vehicle_id: str) -> Snapshot[Complaint] | None:
        return read_snapshot(self._db, vehicle_id, "complaints")

    def tsbs(self, vehicle_id: str) -> Snapshot[Tsb] | None:
        return read_snapshot(self._db, vehicle_id, "tsbs")

    def safety_ratings(self, vehicle_id: str) -> Snapshot[SafetyRating] | None:
        return read_snapshot(self._db, vehicle_id, "safety_ratings")

    def variants(self, vehicle_id: str) -> Snapshot[Variant] | None:
        return read_snapshot(self._db, vehicle_id, "variants")

    def trouble_code(self, code: str) -> TroubleCode | None:
        if not has_codes(self._db):
            raise StoreError("The database has no trouble codes. Run `pitstop-ingest build`.")
        return read_code(self._db, code.strip().upper())

    def vector_search(
        self, vehicle_id: str, embedding: Sequence[float], k: int
    ) -> list[ScoredChunk]:
        if len(embedding) != self._embedding_info.dims:
            raise StoreError(
                f"The question's embedding has {len(embedding)} dimensions; "
                f"stored ones have {self._embedding_info.dims}."
            )
        # A chunk with pictures can be found several times, and counts once, by its best match.
        # Each has one row for its text, so looking at `k` rows more than there are rows for
        # pictures always gives at least `k` chunks.
        [pictures] = self._db.execute(
            f"SELECT COUNT(*) FROM ({DESCRIBED_IN_CHUNKS} AND o.vehicle_id = ?)", (vehicle_id,)
        ).fetchone()
        rows = self._db.execute(
            f"""
            WITH near AS MATERIALIZED (
              SELECT chunk_id, distance FROM chunk_vectors
              WHERE vehicle_id = ? AND embedding MATCH ? AND k = ?
            ),
            best AS (SELECT chunk_id, MIN(distance) AS distance FROM near GROUP BY chunk_id)
            SELECT {JOINED_COLUMNS}, 1 - best.distance
            FROM best JOIN chunks c ON c.chunk_id = best.chunk_id
            ORDER BY best.distance, c.chunk_id
            LIMIT ?
            """,
            (vehicle_id, sqlite_vec.serialize_float32(list(embedding)), k + pictures, k),
        )
        return [ScoredChunk(Chunk(*row[:-1]), row[-1]) for row in rows]

    def keyword_search(self, vehicle_id: str, query: str, k: int) -> list[ScoredChunk]:
        match = fts_query(query)
        if not match:
            return []
        # bm25() is lower for better matches, so it's negated into a score. A chunk counts once,
        # by its best match: its text or one of its pictures.
        rows = self._db.execute(
            f"""
            WITH found AS MATERIALIZED (
              SELECT chunk_id, bm25(chunk_fts) AS score FROM chunk_fts
              WHERE chunk_fts MATCH ? AND vehicle_id = ?
            ),
            best AS (SELECT chunk_id, MIN(score) AS score FROM found GROUP BY chunk_id)
            SELECT {JOINED_COLUMNS}, -best.score
            FROM best JOIN chunks c ON c.chunk_id = best.chunk_id
            ORDER BY best.score, c.chunk_id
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
        figures: Sequence[Figure] = (),
        figure_embeddings: Mapping[str, Sequence[float]] | None = None,
        car_data: CarData | None = None,
    ) -> None:
        """Store a vehicle, replacing everything stored for it before.

        It's one transaction: if anything fails, the old data stays as it was.
        `embeddings[i]` belongs to `chunks[i]`. `figure_embeddings` has one for each described
        picture's `search_text`, by figure ID. Other vehicles that share a picture get its new
        description too.
        """
        figure_embeddings = figure_embeddings or {}
        vehicle_id = vehicle.vehicle_id
        if any(item.vehicle_id != vehicle_id for item in (*documents, *chunks, *figures)):
            raise ValueError(f"every document, chunk and figure must belong to {vehicle_id}")
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        for figure in figures:
            if figure.search_text and figure.figure_id not in figure_embeddings:
                raise ValueError(f"{figure.figure_id} has a description but no embedding")

        with self._db as db:
            delete_car_data(db, vehicle_id)
            for table in (
                "figure_occurrences",
                "chunk_fts",
                "chunk_vectors",
                "chunks",
                "documents",
                "vehicles",
            ):
                db.execute(f"DELETE FROM {table} WHERE vehicle_id = ?", (vehicle_id,))
            db.execute(
                "DELETE FROM figures WHERE figure_id NOT IN "
                "(SELECT figure_id FROM figure_occurrences)"
            )
            db.execute(
                "INSERT INTO vehicles VALUES (?, ?, ?, ?, ?, ?)",
                (
                    vehicle_id,
                    vehicle.year,
                    vehicle.make,
                    vehicle.model,
                    json.dumps(vehicle.power),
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
                ADD_VECTOR,
                [
                    (c.chunk_id, vehicle_id, "", sqlite_vec.serialize_float32(list(embedding)))
                    for c, embedding in zip(chunks, embeddings, strict=True)
                ],
            )
            db.executemany(
                ADD_WORDS, [(c.chunk_id, vehicle_id, "", c.heading_path, c.text) for c in chunks]
            )
            db.executemany(
                # A picture shared with another vehicle is there already. Its words may be new.
                "INSERT INTO figures VALUES (?, ?, ?, ?, ?) ON CONFLICT (figure_id) "
                "DO UPDATE SET words = excluded.words, looks = excluded.looks",
                [(f.figure_id, f.width, f.height, f.words, f.looks) for f in figures],
            )
            db.executemany(
                f"INSERT INTO figure_occurrences ({OCCURRENCE_COLUMNS}) "
                f"VALUES ({', '.join('?' * 8)})",
                [
                    (
                        f.figure_id,
                        f.vehicle_id,
                        f.chunk_id,
                        f.kind,
                        f.name,
                        f.page,
                        f.source_file,
                        f.source_page,
                    )
                    for f in figures
                ],
            )
            self._make_searchable({f.figure_id: f for f in figures}, figure_embeddings)
            if car_data:
                insert_car_data(db, vehicle_id, car_data)

    def replace_trouble_codes(self, codes: Snapshot[TroubleCode]) -> None:
        """Store the trouble codes, which are the same for every car, replacing the old ones."""
        with self._db as db:
            replace_codes(db, codes)

    def _make_searchable(
        self, figures: Mapping[str, Figure], embeddings: Mapping[str, Sequence[float]]
    ) -> None:
        """Replace these pictures' rows in the search tables, for every vehicle that has them."""
        for table in ("chunk_vectors", "chunk_fts"):
            rows = self._db.execute(f"SELECT rowid, figure_id FROM {table} WHERE figure_id <> ''")
            old = [(rowid,) for rowid, figure_id in rows.fetchall() if figure_id in figures]
            self._db.executemany(f"DELETE FROM {table} WHERE rowid = ?", old)
        places = [
            (chunk_id, vehicle_id, figure_id)
            for chunk_id, vehicle_id, figure_id in self._db.execute(DESCRIBED_IN_CHUNKS).fetchall()
            if figure_id in figures
        ]
        vectors = {
            figure_id: sqlite_vec.serialize_float32(list(embedding))
            for figure_id, embedding in embeddings.items()
        }
        self._db.executemany(ADD_VECTOR, [(*place, vectors[place[2]]) for place in places])
        self._db.executemany(
            ADD_WORDS, [(*place, "", figures[place[2]].search_text) for place in places]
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
    db.executescript(SCHEMA.format(dims=info.dims) + TABLES)
    with db:
        db.executemany(
            "INSERT INTO build_info VALUES (?, ?)",
            [
                ("schema", SCHEMA_VERSION),
                ("embed_model", info.model),
                ("embed_dims", str(info.dims)),
                ("embed_runtime", info.runtime),
            ],
        )


def _read_info(db: sqlite3.Connection, path: Path) -> EmbeddingInfo:
    try:
        info = dict(db.execute("SELECT key, value FROM build_info").fetchall())
        found = EmbeddingInfo(info["embed_model"], int(info["embed_dims"]), info["embed_runtime"])
    except (sqlite3.DatabaseError, KeyError) as exc:
        raise StoreError(
            f"{path} isn't a finished Pitstop database ({exc}). Delete it and build it again."
        ) from exc
    if info.get("schema") != SCHEMA_VERSION:
        raise StoreError(
            f"{path} was made by another version of Pitstop. Delete it and build every "
            "vehicle again."
        )
    return found


def _vehicle(row: tuple) -> Vehicle:
    return Vehicle(*row[:4], power=tuple(json.loads(row[4])), source_names=json.loads(row[5]))
