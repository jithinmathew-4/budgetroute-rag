
from collections import defaultdict

import numpy as np

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.retrieval import search_chunks


def search_multi_query(
    query_embeddings: list[np.ndarray],
    embeddings: np.ndarray,
    chunks: list[Chunk],
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
) -> list[tuple[Chunk, float]]:
    """
    Retrieve chunks using multiple query embeddings.

    Each query independently retrieves candidate chunks.
    Reciprocal Rank Fusion combines the rankings.
    """

    if not query_embeddings:
        raise ValueError("At least one query embedding is required")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than zero")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero")

    fused_scores = defaultdict(float)
    chunk_lookup = {}

    for query_embedding in query_embeddings:
        results = search_chunks(
            query_embedding,
            embeddings,
            chunks,
            top_k=candidate_k,
        )

        for rank, (chunk, _) in enumerate(results, start=1):
            chunk_id = (chunk.source, chunk.chunk_index)

            fused_scores[chunk_id] += 1.0 / (rrf_k + rank)
            chunk_lookup[chunk_id] = chunk

    ranked_chunks = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True,
    )

    return [
        (chunk_lookup[chunk_id], fused_scores[chunk_id])
        for chunk_id in ranked_chunks[:top_k]
    ]
