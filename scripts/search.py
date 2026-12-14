
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.embeddings import embed_query
from budgetroute_rag.retrieval import search_chunks
from budgetroute_rag.generation import generate_answer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

CHUNK_PATH = Path("data/chunks/chunks.jsonl")
EMBEDDING_PATH = Path("data/index/embeddings.npy")


def main():
    print("Loading BGE model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Loading stored chunks...")
    with CHUNK_PATH.open("r", encoding="utf-8") as file:
        chunks = [
            Chunk(**json.loads(line))
            for line in file
        ]

    print("Loading document embeddings...")
    embeddings = np.load(EMBEDDING_PATH)

    query = input("\nEnter your question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    print("\nGenerating query embedding...")
    query_embedding = embed_query(query, model)

    print("Searching relevant chunks using BGE...")
    results = search_chunks(
        query_embedding,
        embeddings,
        chunks,
        top_k=5,
    )

    print("\nGenerating answer using Llama...")

    answer = generate_answer(
        question=query,
        retrieved_chunks=results,
    )

    print("\n" + "=" * 55)
    print("                  ANSWER")
    print("=" * 55)
    print(answer)
    print("=" * 55)


if __name__ == "__main__":
    main()
