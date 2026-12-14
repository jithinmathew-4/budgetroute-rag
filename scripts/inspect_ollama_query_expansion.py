
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.embeddings import embed_query
from budgetroute_rag.retrieval import search_chunks


MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOP_K = 5

QUESTIONS_PATH = Path("data/evaluation/questions.json")
EXPANSIONS_PATH = Path("data/evaluation/ollama_expanded_queries.json")
CHUNKS_PATH = Path("data/chunks/chunks.jsonl")
EMBEDDINGS_PATH = Path("data/index/embeddings.npy")


def load_chunks():
    with CHUNKS_PATH.open(encoding="utf-8") as file:
        return [
            Chunk(**json.loads(line))
            for line in file
        ]


def get_relevant_ids(item):
    return {
        (chunk["source"], chunk["chunk_index"])
        for chunk in item["relevant_chunks"]
    }


def print_results(title, results, relevant_ids):
    print(f"\n{title}")
    print("-" * 75)

    for rank, (chunk, score) in enumerate(results, start=1):
        key = (chunk.source, chunk.chunk_index)
        marker = " <-- RELEVANT" if key in relevant_ids else ""

        print(
            f"{rank}. {chunk.source} | "
            f"Chunk {chunk.chunk_index} | "
            f"Score: {score:.4f}{marker}"
        )


def main():
    questions = json.loads(
        QUESTIONS_PATH.read_text(encoding="utf-8")
    )

    expansions = json.loads(
        EXPANSIONS_PATH.read_text(encoding="utf-8")
    )

    chunks = load_chunks()
    embeddings = np.load(EMBEDDINGS_PATH)

    model = SentenceTransformer(MODEL_NAME)

    print("\nOLLAMA QUERY EXPANSION: RANKING INSPECTION")
    print("=" * 85)

    for index, (item, expansion) in enumerate(
        zip(questions, expansions), start=1
    ):
        original_query = item["question"]
        expanded_query = expansion["expanded_query"]

        original_embedding = embed_query(original_query, model)
        expanded_embedding = embed_query(expanded_query, model)

        original_results = search_chunks(
            original_embedding,
            embeddings,
            chunks,
            top_k=TOP_K,
        )

        expanded_results = search_chunks(
            expanded_embedding,
            embeddings,
            chunks,
            top_k=TOP_K,
        )

        original_ids = {
            (chunk.source, chunk.chunk_index)
            for chunk, _ in original_results
        }

        expanded_ids = {
            (chunk.source, chunk.chunk_index)
            for chunk, _ in expanded_results
        }

        relevant_ids = get_relevant_ids(item)

        # Only show questions where the retrieved top five changed.
        if original_ids == expanded_ids:
            continue

        print("\n" + "=" * 85)
        print(f"QUESTION Q{index:02d}: {original_query}")
        print("=" * 85)

        print("\nOLLAMA EXPANSION:")
        print(expanded_query)

        print_results(
            "ORIGINAL BGE TOP 5",
            original_results,
            relevant_ids,
        )

        print_results(
            "EXPANDED BGE TOP 5",
            expanded_results,
            relevant_ids,
        )

        improved = expanded_ids & relevant_ids
        missed = original_ids - expanded_ids
        newly_retrieved = expanded_ids - original_ids

        print("\nRANKING CHANGES")
        print("-" * 75)
        print(f"Relevant chunks in expanded top 5: {len(improved)}")

        print("\nNewly retrieved chunks:")
        for source, chunk_index in sorted(newly_retrieved):
            marker = (
                " (RELEVANT)"
                if (source, chunk_index) in relevant_ids
                else ""
            )
            print(f"  {source} | Chunk {chunk_index}{marker}")

        print("\nChunks removed from original top 5:")
        for source, chunk_index in sorted(missed):
            marker = (
                " (RELEVANT)"
                if (source, chunk_index) in relevant_ids
                else ""
            )
            print(f"  {source} | Chunk {chunk_index}{marker}")

    print("\n" + "=" * 85)
    print("INSPECTION COMPLETE")


if __name__ == "__main__":
    main()
