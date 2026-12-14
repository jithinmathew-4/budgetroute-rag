import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.embeddings import embed_query
from budgetroute_rag.retrieval import search_chunks


MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUESTIONS_PATH = Path("data/evaluation/questions.json")
CHUNKS_PATH = Path("data/chunks/chunks.jsonl")

BASELINE_PATH = Path("data/index/embeddings.npy")
CONTEXTUAL_PATH = Path("data/index/contextual_embeddings.npy")

TOP_K = 5


def load_chunks():
    with CHUNKS_PATH.open(encoding="utf-8") as file:
        return [Chunk(**json.loads(line)) for line in file]


def calculate_metrics(results, relevant_chunks):
    retrieved = {
        (chunk.source, chunk.chunk_index)
        for chunk, _ in results
    }

    relevant = {
        (item["source"], item["chunk_index"])
        for item in relevant_chunks
    }

    relevant_retrieved = retrieved & relevant

    precision = len(relevant_retrieved) / len(results) if results else 0.0
    recall = len(relevant_retrieved) / len(relevant) if relevant else 0.0

    mrr = 0.0

    for rank, (chunk, _) in enumerate(results, start=1):
        if (chunk.source, chunk.chunk_index) in relevant:
            mrr = 1 / rank
            break

    return precision, recall, mrr


def main():
    print("\nLoading evaluation data...")

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    chunks = load_chunks()

    baseline = np.load(BASELINE_PATH)
    contextual = np.load(CONTEXTUAL_PATH)

    print(f"Questions: {len(questions)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Baseline shape: {baseline.shape}")
    print(f"Contextual shape: {contextual.shape}")

    if baseline.shape != contextual.shape:
        raise ValueError("Embedding matrix shapes do not match.")

    if baseline.shape[0] != len(chunks):
        raise ValueError("Baseline embedding count does not match chunks.")

    if contextual.shape[0] != len(chunks):
        raise ValueError("Contextual embedding count does not match chunks.")

    print("\nLoading BGE model...")
    model = SentenceTransformer(MODEL_NAME)

    totals = {
        "Baseline": [0.0, 0.0, 0.0],
        "Contextual": [0.0, 0.0, 0.0],
    }

    for index, question in enumerate(questions, start=1):
        query_embedding = embed_query(question["question"], model)

        baseline_results = search_chunks(
            query_embedding, baseline, chunks, top_k=TOP_K
        )

        contextual_results = search_chunks(
            query_embedding, contextual, chunks, top_k=TOP_K
        )

        baseline_scores = calculate_metrics(
            baseline_results, question["relevant_chunks"]
        )

        contextual_scores = calculate_metrics(
            contextual_results, question["relevant_chunks"]
        )

        for i in range(3):
            totals["Baseline"][i] += baseline_scores[i]
            totals["Contextual"][i] += contextual_scores[i]

        print(
            f"Q{index:02d} | "
            f"Baseline P={baseline_scores[0]:.2f} "
            f"R={baseline_scores[1]:.2f} "
            f"MRR={baseline_scores[2]:.2f} | "
            f"Contextual P={contextual_scores[0]:.2f} "
            f"R={contextual_scores[1]:.2f} "
            f"MRR={contextual_scores[2]:.2f}"
        )

    count = len(questions)

    print("\n" + "=" * 65)
    print("       BASELINE VS CONTEXTUAL RETRIEVAL")
    print("=" * 65)

    for name, scores in totals.items():
        print(f"\n{name}")
        print("-" * 35)
        print(f"Precision@{TOP_K}: {scores[0] / count:.4f}")
        print(f"Recall@{TOP_K}:    {scores[1] / count:.4f}")
        print(f"MRR:               {scores[2] / count:.4f}")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
