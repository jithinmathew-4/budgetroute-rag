import re

from rank_bm25 import BM25Okapi

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.retrieval import search_chunks


def tokenize(text: str) -> list[str]:
    """Split CamelCase and convert text into lowercase word tokens."""

    # DecisionTreeRegressor -> Decision Tree Regressor
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)

    return re.findall(r"\b\w+\b", text.lower())


def expand_query_tokens(tokens: list[str]) -> list[str]:
    """Add useful variations for technical search terms."""

    synonyms = {
        "regressor": ["regression"],
        "regression": ["regressor"],
        "predictions": ["predict"],
        "prediction": ["predict"],
    }

    expanded = list(tokens)

    for token in tokens:
        expanded.extend(synonyms.get(token, []))

    return expanded


def search_bm25(
    query: str,
    chunks: list[Chunk],
    top_k: int = 5,
) -> list[tuple[Chunk, float]]:
    """Retrieve chunks using BM25 keyword relevance."""

    if not query.strip():
        raise ValueError("Query must not be empty")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    if not chunks:
        return []

    tokenized_chunks = [tokenize(chunk.text) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)

    query_tokens = expand_query_tokens(tokenize(query))
    scores = bm25.get_scores(query_tokens)

    best_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )[:top_k]

    return [
        (chunks[index], float(scores[index]))
        for index in best_indices
    ]


def reciprocal_rank_fusion(
    semantic_results: list[tuple[Chunk, float]],
    keyword_results: list[tuple[Chunk, float]],
    top_k: int = 5,
    k: int = 60,
    keyword_weight: float = 1.0,
) -> list[tuple[Chunk, float]]:
    """Combine semantic and keyword rankings using weighted RRF."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if keyword_weight <= 0:
        raise ValueError("keyword_weight must be greater than zero")

    fused_scores = {}
    chunk_lookup = {}

    for results, weight in (
        (semantic_results, 1.0),
        (keyword_results, keyword_weight),
    ):
        for rank, (chunk, _) in enumerate(results, start=1):
            chunk_id = (chunk.source, chunk.chunk_index)

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + weight / (k + rank)
            )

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


def search_hybrid(
    query: str,
    query_embedding,
    embeddings,
    chunks: list[Chunk],
    top_k: int = 5,
    candidate_k: int = 20,
) -> list[tuple[Chunk, float]]:
    """Retrieve using semantic search and BM25, then fuse rankings."""

    semantic_results = search_chunks(
        query_embedding,
        embeddings,
        chunks,
        top_k=candidate_k,
    )

    keyword_results = search_bm25(
        query,
        chunks,
        top_k=candidate_k,
    )

    return reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=top_k,
    )
