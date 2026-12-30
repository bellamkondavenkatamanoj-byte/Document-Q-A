"""Local ONNX models: an embedder and a cross-encoder reranker. Both run on CPU."""

from functools import lru_cache

import numpy as np

from .config import settings


@lru_cache
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(settings.embed_model, cache_dir=settings.model_cache)


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(settings.rerank_model, cache_dir=settings.model_cache)


def embed_passages(texts: list[str]) -> list[np.ndarray]:
    return list(_embedder().embed(texts, batch_size=32))


def embed_query(text: str) -> np.ndarray:
    return next(iter(_embedder().query_embed(text)))


def rerank_scores(question: str, passages: list[str]) -> list[float]:
    return [float(s) for s in _reranker().rerank(question, passages)]
