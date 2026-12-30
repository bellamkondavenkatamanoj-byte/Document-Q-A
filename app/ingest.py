"""Ingest files or folders:  python -m app.ingest data/"""

import hashlib
import logging
import re
import sys
from pathlib import Path

from psycopg.types.json import Jsonb

from . import models
from .chunk import chunk
from .db import open_pool, pool
from .parse import SUFFIXES, parse


class EmptyDocument(ValueError):
    pass


def ingest(path: Path, filename: str | None = None) -> dict:
    """Parse, chunk, embed and store one file. An unchanged file is skipped, a changed one replaced."""
    filename = filename or path.name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pool.connection() as conn:
        old = conn.execute("SELECT id, title, sha256 FROM documents WHERE filename = %s", (filename,)).fetchone()
    if old and old["sha256"] == digest:
        return {"id": old["id"], "title": old["title"], "chunks": 0, "status": "unchanged"}

    units, pages = parse(path)
    chunks = chunk(units)
    if not chunks:
        raise EmptyDocument(f"no text found in {filename} (scanned PDFs need tesseract)")
    title = re.sub(r"[_\-\s]+", " ", Path(filename).stem).strip()
    # The title and section travel with each chunk, so "waiting period" in policy A
    # is distinguishable from the same clause in policy B.
    indexed = [f"{title}\n{c.section}\n{c.content}" for c in chunks]
    vectors = models.embed_passages(indexed)

    with pool.connection() as conn:
        conn.execute("DELETE FROM documents WHERE filename = %s", (filename,))
        doc_id = conn.execute(
            "INSERT INTO documents (title, filename, sha256, pages) VALUES (%s, %s, %s, %s) RETURNING id",
            (title, filename, digest, pages),
        ).fetchone()["id"]
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (document_id, ordinal, section, content, segments, embedding, tsv)
                   VALUES (%s, %s, %s, %s, %s, %s, to_tsvector('english', %s))""",
                [
                    (doc_id, i, c.section, c.content, Jsonb(c.segments), v, text)
                    for i, (c, v, text) in enumerate(zip(chunks, vectors, indexed, strict=True))
                ],
            )
    return {"id": doc_id, "title": title, "chunks": len(chunks), "status": "replaced" if old else "added"}


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    files: list[Path] = []
    for arg in map(Path, sys.argv[1:]):
        files += sorted(p for p in arg.rglob("*") if p.suffix.lower() in SUFFIXES) if arg.is_dir() else [arg]
    open_pool()
    failed = 0
    for path in files:
        try:
            r = ingest(path)
            print(f"{r['status']:>9}  {path.name}  ({r['chunks']} chunks)")
        except Exception as e:  # one bad file must not stop the batch
            failed += 1
            print(f"   FAILED  {path.name}: {e}")
    pool.close()
    return 1 if failed or not files else 0


if __name__ == "__main__":
    sys.exit(main())
