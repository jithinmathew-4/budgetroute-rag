
import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.embeddings import embed_query
from budgetroute_rag.retrieval import search_chunks
from budgetroute_rag.generation import generate_answer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUESTIONS_PATH = Path("data/evaluation/answer_questions.json")
CHUNKS_PATH = Path("data/chunks/chunks.jsonl")
EMBEDDINGS_PATH = Path("data/index/embeddings.npy")

RESULTS_PATH = Path("results/evaluation/answer_results.json")

TOP_K = 5


def load_questions():
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def load_chunks():
    with CHUNKS_PATH.open(encoding="utf-8") as file:
        return [Chunk(**json.loads(line)) for line in file]


def main():
    print("\nLoading evaluation dataset...")

    questions = load_questions()
    chunks = load_chunks()
    embeddings = np.load(EMBEDDINGS_PATH)

    print(f"Questions: {len(questions)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")

    print("\nLoading BGE model...")
    embedding_model = SentenceTransformer(MODEL_NAME)

    evaluation_results = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        reference_answer = item["reference_answer"]

        print(f"\nProcessing question {index}/{len(questions)}...")
        print(f"Question: {question}")

        # Convert question into a BGE vector
        query_embedding = embed_query(question, embedding_model)

        # Retrieve the five most relevant chunks
        retrieved_chunks = search_chunks(
    query_embedding,
    embeddings,
    chunks,
    top_k=TOP_K,
)

        # Measure answer generation time
        start_time = time.perf_counter()

        generated_answer = generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        generation_time = time.perf_counter() - start_time

        evaluation_results.append({
            "question": question,
            "reference_answer": reference_answer,
            "generated_answer": generated_answer,
            "retrieved_sources": [
                {
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                    "similarity": float(score),
                }
                for chunk, score in retrieved_chunks
            ],
            "generation_time_seconds": round(generation_time, 2),
        })

        print(f"Generation time: {generation_time:.2f} seconds")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(evaluation_results, file, indent=4, ensure_ascii=False)

    average_time = sum(
        item["generation_time_seconds"]
        for item in evaluation_results
    ) / len(evaluation_results)

    print("\n" + "=" * 60)
    print("             ANSWER EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Questions evaluated: {len(evaluation_results)}")
    print(f"Average generation time: {average_time:.2f} seconds")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
