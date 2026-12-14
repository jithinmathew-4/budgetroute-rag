
import numpy as np
import pytest

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.hybrid_retrieval import (
    tokenize,
    search_bm25,
    reciprocal_rank_fusion,
    search_hybrid,
)


@pytest.fixture
def sample_chunks():
    return [
        Chunk(
            source="modules/tree.rst",
            chunk_index=1,
            text="Decision trees are used for classification.",
            token_count=8,
        ),
        Chunk(
            source="modules/tree.rst",
            chunk_index=8,
            text="DecisionTreeRegressor predicts continuous numerical values.",
            token_count=8,
        ),
        Chunk(
            source="modules/ensemble.rst",
            chunk_index=26,
            text="Gradient boosting combines multiple weak learners.",
            token_count=8,
        ),
    ]


def test_tokenize():
    assert tokenize("DecisionTreeRegressor Predicts Values") == [
        "decision",
        "tree",
        "regressor",
        "predicts",
        "values",
    ]


def test_search_bm25_returns_relevant_chunk(sample_chunks):
    results = search_bm25(
        "DecisionTreeRegressor predicts",
        sample_chunks,
        top_k=3,
    )

    assert results[0][0].chunk_index == 8


def test_search_bm25_rejects_empty_query(sample_chunks):
    with pytest.raises(ValueError):
        search_bm25("", sample_chunks)


def test_search_bm25_rejects_invalid_top_k(sample_chunks):
    with pytest.raises(ValueError):
        search_bm25("decision tree", sample_chunks, top_k=0)


def test_reciprocal_rank_fusion_combines_rankings(sample_chunks):
    semantic_results = [
        (sample_chunks[0], 0.9),
        (sample_chunks[2], 0.8),
    ]

    keyword_results = [
        (sample_chunks[1], 5.0),
        (sample_chunks[0], 3.0),
    ]

    results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=3,
    )

    # Chunk 1 appears in both rankings and should rank first.
    assert results[0][0].chunk_index == 1

    # Both result lists should contribute unique chunks.
    assert {chunk.chunk_index for chunk, _ in results} == {1, 8, 26}


def test_reciprocal_rank_fusion_rejects_invalid_top_k(sample_chunks):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], top_k=0)


def test_search_hybrid_combines_retrieval_methods(sample_chunks):
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.7, 0.7],
        ],
        dtype=np.float32,
    )

    query_embedding = np.array(
        [0.0, 1.0],
        dtype=np.float32,
    )

    results = search_hybrid(
        query="DecisionTreeRegressor predicts",
        query_embedding=query_embedding,
        embeddings=embeddings,
        chunks=sample_chunks,
        top_k=3,
        candidate_k=3,
    )

    assert len(results) == 3
    assert results[0][0].chunk_index == 8
