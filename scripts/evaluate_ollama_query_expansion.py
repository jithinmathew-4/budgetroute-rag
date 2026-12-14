import json
from pathlib import Path

import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.embeddings import embed_query
from budgetroute_rag.retrieval import search_chunks


MODEL_NAME = "BAAI/bge-small-en-v1.5"
OLLAMA_MODEL = "llama3.2:3b"

QUESTIONS_PATH = Path("data/evaluation/questions.json")
CHUNKS_PATH = Path("data/chunks/chunks.jsonl")
EMBEDDINGS_PATH = Path("data/index/embeddings.npy")
OUTPUT_PATH = Path(
    "data/evaluation/ollama_expanded_queries.json"
)

TOP_K = 5


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_chunks():
    with CHUNKS_PATH.open(encoding="utf-8") as file:
        return [
            Chunk(**json.loads(line))
            for line in file
        ]


def generate_expanded_query(question):
    """Use Ollama to expand one question for dense retrieval."""

    system_prompt = """
You are a query expansion component for a RAG system
searching technical scikit-learn documentation.

Expand the user's original question for semantic search.

Rules:
1. Preserve the original question's exact intent.
2. Keep the original question in the expanded query.
3. Append useful technical terminology, synonyms,
   class names, API names, method names, and related concepts.
4. Prefer terminology likely to appear in scikit-learn docs.
5. Do not answer the question.
6. Do not introduce unrelated concepts.
7. Do not invent APIs or technical details.
8. Produce ONE expanded query, not multiple queries.
9. Keep the expansion concise and useful.

Return valid JSON only, in this structure:

{
    "expanded_query": "Original question plus useful technical terms"
}
"""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Original question:\n{question}",
            },
        ],
        format="json",
        options={"temperature": 0.1},
    )

    try:
        data = json.loads(response.message.content)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            f"Ollama returned invalid JSON for: {question}"
        ) from exc

    expanded = data.get("expanded_query")

    if not isinstance(expanded, str) or not expanded.strip():
        raise ValueError(
            f"Ollama returned an empty expansion for: {question}"
        )

    expanded = expanded.strip()

    if question.casefold() not in expanded.casefold():
        expanded = f"{question} {expanded}"

    return expanded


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

    precision = (
        len(relevant_retrieved) / TOP_K
        if results else 0.0
    )

    recall = (
        len(relevant_retrieved) / len(relevant)
        if relevant else 0.0
    )

    mrr = 0.0

    for rank, (chunk, _) in enumerate(results, start=1):
        if (chunk.source, chunk.chunk_index) in relevant:
            mrr = 1 / rank
            break

    return precision, recall, mrr


def main():
    print("\nLoading evaluation questions...")
    questions = load_json(QUESTIONS_PATH)
    chunks = load_chunks()
    embeddings = np.load(EMBEDDINGS_PATH)

    print(f"Questions: {len(questions)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embeddings: {embeddings.shape}")

    if embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding count does not match chunks.")

    print(f"\nGenerating {len(questions)} expansions with Ollama...")
    expansions = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]

        print(f"\nGenerating Q{index:02d}...")

        expanded = generate_expanded_query(question)

        expansions.append({
            "question": question,
            "expanded_query": expanded,
        })

        print("Original:", question)
        print("Expanded:", expanded)

        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_PATH.write_text(
            json.dumps(expansions, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print("\nAll expansions saved.")
    print("Output:", OUTPUT_PATH)

    print("\nLoading BGE model...")
    model = SentenceTransformer(MODEL_NAME)

    totals = {
        "Baseline": [0.0, 0.0, 0.0],
        "Expanded": [0.0, 0.0, 0.0],
    }

    print("\nEvaluating original and expanded queries...")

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

        original_scores = calculate_metrics(
            original_results, item["relevant_chunks"]
        )

        expanded_scores = calculate_metrics(
            expanded_results, item["relevant_chunks"]
        )

        for metric_index in range(3):
            totals["Baseline"][metric_index] += (
                original_scores[metric_index]
            )
            totals["Expanded"][metric_index] += (
                expanded_scores[metric_index]
            )

        print(
            f"Q{index:02d} | "
            f"Baseline P={original_scores[0]:.2f} "
            f"R={original_scores[1]:.2f} "
            f"MRR={original_scores[2]:.2f} | "
            f"Expanded P={expanded_scores[0]:.2f} "
            f"R={expanded_scores[1]:.2f} "
            f"MRR={expanded_scores[2]:.2f}"
        )

    count = len(questions)

    print("\n" + "=" * 70)
    print("       BASELINE VS OLLAMA QUERY EXPANSION")
    print("=" * 70)

    for name, scores in totals.items():
        print(f"\n{name}")
        print("-" * 35)
        print(f"Precision@{TOP_K}: {scores[0] / count:.4f}")
        print(f"Recall@{TOP_K}:    {scores[1] / count:.4f}")
        print(f"MRR:               {scores[2] / count:.4f}")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
