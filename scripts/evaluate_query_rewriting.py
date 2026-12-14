import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.embeddings import embed_query
from budgetroute_rag.query_rewriting import rewrite_query


MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOP_K = 5
CACHE_PATH = Path("data/evaluation/rewritten_queries.json")


def load_chunks():
    with open("data/chunks/chunks.jsonl") as f:
        return [Chunk(**json.loads(line)) for line in f]


def calculate_metrics(results, relevant_chunks):
    relevant = {
        (item["source"], item["chunk_index"])
        for item in relevant_chunks
    }

    retrieved = [
        (chunk.source, chunk.chunk_index)
        for chunk, _ in results
    ]

    hits = sum(item in relevant for item in retrieved)

    precision = hits / TOP_K
    recall = hits / len(relevant) if relevant else 0.0

    reciprocal_rank = 0.0

    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


def retrieve(query, model, embeddings, chunks):
    query_embedding = embed_query(query, model)
    scores = embeddings @ query_embedding

    indices = np.argsort(scores)[::-1][:TOP_K]

    return [
        (chunks[int(i)], float(scores[i]))
        for i in indices
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate all rewritten queries.",
    )
    args = parser.parse_args()

    questions = json.load(open("data/evaluation/questions.json"))
    chunks = load_chunks()
    embeddings = np.load("data/index/embeddings.npy")

    model = SentenceTransformer(MODEL_NAME)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if CACHE_PATH.exists() and not args.regenerate:
        with open(CACHE_PATH) as f:
            cache = json.load(f)
    else:
        cache = {}

    baseline_metrics = []
    rewritten_metrics = []

    print("\nGENERATING AND EVALUATING QUERIES")

    for number, item in enumerate(questions, start=1):
        question = item["question"]

        print(f"\n[{number}/{len(questions)}] {question}")

        if question not in cache:
            cache[question] = rewrite_query(question)

            with open(CACHE_PATH, "w") as f:
                json.dump(cache, f, indent=4)

        rewritten = cache[question]

        print("Rewritten:", rewritten)

        baseline_results = retrieve(
            question, model, embeddings, chunks
        )

        rewritten_results = retrieve(
            rewritten, model, embeddings, chunks
        )

        baseline = calculate_metrics(
            baseline_results, item["relevant_chunks"]
        )

        improved = calculate_metrics(
            rewritten_results, item["relevant_chunks"]
        )

        baseline_metrics.append(baseline)
        rewritten_metrics.append(improved)

        print(
            f"Baseline:  P@5={baseline[0]:.3f} "
            f"R@5={baseline[1]:.3f} "
            f"MRR={baseline[2]:.3f}"
        )

        print(
            f"Rewritten: P@5={improved[0]:.3f} "
            f"R@5={improved[1]:.3f} "
            f"MRR={improved[2]:.3f}"
        )

    baseline_avg = np.mean(baseline_metrics, axis=0)
    rewritten_avg = np.mean(rewritten_metrics, axis=0)

    print("\n" + "=" * 65)
    print("FINAL AGGREGATE RESULTS")
    print("=" * 65)

    print(
        f"\nOriginal BGE | "
        f"P@5={baseline_avg[0]:.4f} "
        f"R@5={baseline_avg[1]:.4f} "
        f"MRR={baseline_avg[2]:.4f}"
    )

    print(
        f"Rewritten BGE | "
        f"P@5={rewritten_avg[0]:.4f} "
        f"R@5={rewritten_avg[1]:.4f} "
        f"MRR={rewritten_avg[2]:.4f}"
    )

    print("\nEXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()