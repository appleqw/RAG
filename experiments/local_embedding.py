import asyncio

import numpy as np

from experiments.config import EMBEDDING_MODEL

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


async def local_embedding_func(texts: list[str]) -> np.ndarray:
    model = _get_model()

    embeddings = await asyncio.to_thread(
        model.encode,
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return np.asarray(embeddings, dtype=np.float32)
