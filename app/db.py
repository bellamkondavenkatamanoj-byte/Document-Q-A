from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import settings

SCHEMA = f"""
SELECT pg_advisory_xact_lock(727274);
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    title text NOT NULL,
    filename text NOT NULL UNIQUE,
    sha256 text NOT NULL,
    pages int NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
    ordinal int NOT NULL,
    section text NOT NULL,
    content text NOT NULL,
    segments jsonb NOT NULL,   -- [[page, sentence], ...]: lets a citation name its exact page
    embedding vector({settings.embed_dim}) NOT NULL,
    tsv tsvector NOT NULL,
    UNIQUE (document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
"""

pool = ConnectionPool(
    settings.database_url,
    min_size=1,
    max_size=10,
    open=False,
    kwargs={"row_factory": dict_row},
    configure=register_vector,
)


def open_pool() -> None:
    """Create the schema (the pool needs the vector type to exist), then connect."""
    import psycopg

    with psycopg.connect(settings.database_url) as conn:
        conn.execute(SCHEMA)
    pool.open(wait=True)
