import os
import re
import zlib

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag_test")
os.environ["DATABASE_URL"] = TEST_DB  # never touch the real database
os.environ["ADMIN_TOKEN"] = "secret"
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-never-sent")

import numpy as np  # noqa: E402
import psycopg  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import models  # noqa: E402


def fake_embedding(text: str) -> np.ndarray:
    """Hashed bag of words: similar text gets similar vectors, with no model download."""
    v = np.full(384, 1e-6, dtype=np.float32)
    for w in re.findall(r"\w+", text.lower()):
        v[zlib.crc32(w.encode()) % 384] += 1
    return v / np.linalg.norm(v)


def fake_rerank(question: str, passages: list[str]) -> list[float]:
    q = set(re.findall(r"\w+", question.lower()))
    return [float(len(q & set(re.findall(r"\w+", p.lower())))) for p in passages]


@pytest.fixture(scope="session")
def client():
    admin_url, name = TEST_DB.rsplit("/", 1)
    with psycopg.connect(f"{admin_url}/postgres", autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
            conn.execute(f'CREATE DATABASE "{name}"')
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def clean(monkeypatch, request):
    monkeypatch.setattr(models, "embed_passages", lambda ts: [fake_embedding(t) for t in ts])
    monkeypatch.setattr(models, "embed_query", fake_embedding)
    monkeypatch.setattr(models, "rerank_scores", fake_rerank)
    if "client" in request.fixturenames:
        request.getfixturevalue("client")
        from app.db import pool

        with pool.connection() as conn:
            conn.execute("TRUNCATE documents CASCADE")
