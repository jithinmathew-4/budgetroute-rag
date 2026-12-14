
import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.embeddings import embed_query
from budgetroute_rag.multi_query_retrieval import search_multi_query
from budgetroute_rag.query_expansion import generate_search_queries
from budgetroute_rag.retrieval import search_chunks


MODEL_NAME = "BAAI/bge-small-en-v1.5"

CHUNKS_PATH = Path("data/chunks/chunks.jsonl")
EMBEDDINGS_PATH = Path("data/index/embeddings.npy")
QUESTIONS_PATH = Path("data/evaluation/questions.json")
EXPANSIONS_PATH = Path("data/evaluation/expanded_queries.json")

TOP_K = 5
CANDIDATE_K = 10
RRF_K = 60


def load_chunks() -> list[Chunk]:
    """Load chunks from JSONL, using only supported Chunk fields."""

    allowed_fields = {field.name for field in fields(Chunk)}
    chunks = []

    with CHUNKS_PATH.open(encoding="utf-8") as file:
        for line in file:
            data = json.loads(line)
            chunk_data = {
                key: value
                for key, value in data.items()
                if key in allowed_fields
            }
            chunks.append(Chunk(**chunk_data))

    return chunks


def load_expanded_queries(
    questions: list[dict],
    regenerate: bool = False,
) -> dict[str, list[str]]:
    """Load cached queries or generate and save them once."""

    if EXPANSIONS_PATH.exists() and not regenerate:
        with EXPANSIONS_PATH.open(encoding="utf-8") as file:
            cached = json.load(file)

        cached_queries = {
            item["question"]: item["queries"]
            for item in cached
        }

        if all(
            question["question"] in cached_queries
            for question in questions
        ):
            print("Using previously generated search queries.")
            return cached_queries

    print("Generating search queries with local Ollama model...")

    expanded_queries = {}

    for index, item in enumerate(questions, start=1):
        question = item["question"]

        print(f"\nGenerating queries {index}/{len(questions)}")
        print("Question:", question)

        queries = generate_search_queries(
            question,
            num_queries=2,
        )

        expanded_queries[question] = queries

        for query in queries:
            print("  -", query)

    saved_data = [
        {
            "question": question,
            "queries": queries,
        }
        for question, queries in expanded_queries.items()
    ]

    EXPANSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with EXPANSIONS_PATH.open("w", encoding="utf-8") as file:
        json.dump(saved_data, file, indent=4)

    print(f"\nSaved generated queries to: {EXPANSIONS_PATH}")

    return expanded_queries


def calculate_metrics(
    results: list,
    relevant_chunks: list[dict],
) -> tuple[float, float, float]:
    """Calculate Precision@K, Recall@K and MRR."""

    relevant_ids = {
        (item["source"], item["chunk_index"])
        for item in relevant_chunks
    }

    retrieved_ids = [
        (chunk.source, chunk.chunk_index)
        for chunk, _ in results
    ]

    hits = sum(
        chunk_id in relevant_ids
        for chunk_id in retrieved_ids
    )

    precision = hits / TOP_K
    recall = hits / len(relevant_ids) if relevant_ids else 0.0

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    return precision, recall, reciprocal_rank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Generate fresh query expansions instead of using the cache.",
    )
    args = parser.parse_args()

    print("Loading evaluation questions...")
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        questions = json.load(file)

    print("Loading document chunks...")
    chunks = load_chunks()

    print("Loading document embeddings...")
    embeddings = np.load(EMBEDDINGS_PATH)

    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match "
            f"embedding count ({len(embeddings)})"
        )

    print("Loading BGE embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    expanded_queries = load_expanded_queries(
        questions,
        regenerate=args.regenerate,
    )

    baseline_totals = np.zeros(3, dtype=float)
    multi_query_totals = np.zeros(3, dtype=float)

    print("\n" + "=" * 85)
    print("MULTI-QUERY RETRIEVAL EVALUATION")
    print("=" * 85)

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        relevant = item["relevant_chunks"]

        # Original BGE retrieval
        original_embedding = embed_query(question, model)

        baseline_results = search_chunks(
            original_embedding,
            embeddings,
            chunks,
            top_k=TOP_K,
        )

        # Original question plus generated search queries
        all_queries = [question] + expanded_queries[question]

        query_embeddings = [
            embed_query(query, model)
            for query in all_queries
        ]

        multi_results = search_multi_query(
            query_embeddings=query_embeddings,
            embeddings=embeddings,
            chunks=chunks,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K,
        )

        baseline_metrics = calculate_metrics(
            baseline_results,
            relevant,
        )

        multi_metrics = calculate_metrics(
            multi_results,
            relevant,
        )

        baseline_totals += baseline_metrics
        multi_query_totals += multi_metrics

        print(f"\nQ{index:02}: {question}")

        print(
            f"  BGE baseline: "
            f"P@5={baseline_metrics[0]:.3f} | "
            f"R@5={baseline_metrics[1]:.3f} | "
            f"MRR={baseline_metrics[2]:.3f}"
        )

        print(
            f"  Multi-query:  "
            f"P@5={multi_metrics[0]:.3f} | "
            f"R@5={multi_metrics[1]:.3f} | "
            f"MRR={multi_metrics[2]:.3f}"
        )

        print("  Multi-query top results:")

        for rank, (chunk, score) in enumerate(multi_results, start=1):
            print(
                f"    {rank}. {chunk.source} | "
                f"Chunk {chunk.chunk_index} | "
                f"RRF score: {score:.5f}"
            )

    count = len(questions)

    baseline_average = baseline_totals / count
    multi_average = multi_query_totals / count

    print("\n" + "=" * 85)
    print("FINAL AGGREGATE RESULTS")
    print("=" * 85)

    print(
        f"{'Method':<20}"
        f"{'Precision@5':>15}"
        f"{'Recall@5':>13}"
        f"{'MRR':>12}"
    )

    print("-" * 60)

    print(
        f"{'BGE baseline':<20}"
        f"{baseline_average[0]:>15.4f}"
        f"{baseline_average[1]:>13.4f}"
        f"{baseline_average[2]:>12.4f}"
    )

    print(
        f"{'Multi-query':<20}"
        f"{multi_average[0]:>15.4f}"
        f"{multi_average[1]:>13.4f}"
        f"{multi_average[2]:>12.4f}"
    )

    print("-" * 60)
    print("Evaluation questions:", count)
    print("Candidate depth per query:", CANDIDATE_K)
    print("Queries per question: original + 2 generated")


if __name__ == "__main__":
    main()
