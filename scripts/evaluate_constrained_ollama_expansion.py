
import json
import re
from pathlib import Path

import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

QUESTIONS_PATH = Path("data/evaluation/questions.json")
CHUNKS_PATH = Path("data/chunks/chunks.jsonl")
EMBEDDINGS_PATH = Path("data/index/embeddings.npy")

OUTPUT_PATH = Path(
    "data/evaluation/constrained_ollama_expanded_queries.json"
)

MODEL_NAME = "llama3.2:3b"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

TOP_K = 5
MAX_TERMS = 5


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_questions():
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def load_chunks():
    chunks = []

    with CHUNKS_PATH.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(Chunk(**json.loads(line)))

    return chunks


def load_embeddings():
    return np.load(EMBEDDINGS_PATH)


# --------------------------------------------------
# CONSTRAINED QUERY EXPANSION
# --------------------------------------------------

def expand_query(question):
    prompt = f"""
You are a technical search-query expansion assistant
for scikit-learn documentation.

Your task is to identify up to 5 short technical terms
or phrases that improve retrieval for the question.

Rules:
1. Preserve the exact meaning and intent of the question.
2. Return only terms directly related to the question.
3. Prefer technical synonyms, relevant concepts, and
   exact scikit-learn class or function names.
4. Do not introduce other algorithms, metrics, tasks,
   APIs, or unrelated concepts.
5. Do not answer the question.
6. Do not rewrite or paraphrase the question.
7. Return between 1 and 5 concise terms.
8. If no additional terms are useful, return an empty list.

Return valid JSON in this exact format:
{{"terms": ["term 1", "term 2"]}}

Original question:
{question}
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        format="json",
        options={
            "temperature": 0.1,
        },
    )

    content = response["message"]["content"]
    result = json.loads(content)

    terms = result.get("terms", [])

    if not isinstance(terms, list):
        return question

    cleaned_terms = []

    for term in terms:
        if not isinstance(term, str):
            continue

        term = re.sub(r"\s+", " ", term).strip()

        if not term or term.lower() == question.lower():
            continue

        if term.lower() not in [
            existing.lower() for existing in cleaned_terms
        ]:
            cleaned_terms.append(term)

        if len(cleaned_terms) >= MAX_TERMS:
            break

    if not cleaned_terms:
        return question

    return question + " " + " ".join(cleaned_terms)


# --------------------------------------------------
# QUERY EMBEDDING AND RETRIEVAL
# --------------------------------------------------

def retrieve(query, chunks, embeddings, model):
    query_embedding = model.encode(
        [
            "Represent this sentence for searching relevant passages: "
            + query
        ],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    scores = embeddings @ query_embedding

    top_indices = np.argsort(scores)[::-1][:TOP_K]

    return [
        chunks[index]
        for index in top_indices
    ]


# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------

def get_relevant_ids(question_data):
    return {
        (
            item["source"],
            item["chunk_index"],
        )
        for item in question_data["relevant_chunks"]
    }


def evaluate_question(question_data, retrieved_chunks):
    relevant_ids = get_relevant_ids(question_data)

    retrieved_ids = [
        (chunk.source, chunk.chunk_index)
        for chunk in retrieved_chunks
    ]

    relevant_retrieved = [
        chunk_id
        for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    ]

    precision = len(relevant_retrieved) / TOP_K

    recall = (
        len(relevant_retrieved) / len(relevant_ids)
        if relevant_ids
        else 0.0
    )

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


def evaluate_all(questions, queries, chunks, embeddings, model):
    results = []

    for question_data, query in zip(questions, queries):
        retrieved = retrieve(
            query,
            chunks,
            embeddings,
            model,
        )

        metrics = evaluate_question(
            question_data,
            retrieved,
        )

        results.append(metrics)

    return results


def print_metrics(title, results):
    precision = np.mean(
        [result["precision"] for result in results]
    )

    recall = np.mean(
        [result["recall"] for result in results]
    )

    mrr = np.mean(
        [result["mrr"] for result in results]
    )

    print("\n" + title)
    print("-" * 40)
    print(f"Precision@{TOP_K}: {precision:.4f}")
    print(f"Recall@{TOP_K}:    {recall:.4f}")
    print(f"MRR:               {mrr:.4f}")

    return {
        "precision": precision,
        "recall": recall,
        "mrr": mrr,
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("Loading evaluation questions...")
    questions = load_questions()

    print(f"Questions: {len(questions)}")

    print("\nLoading document chunks...")
    chunks = load_chunks()

    print(f"Chunks: {len(chunks)}")

    print("\nLoading document embeddings...")
    embeddings = load_embeddings()

    print(f"Embeddings: {embeddings.shape}")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunk count does not match embedding count."
        )

    print("\nLoading BGE embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Generate constrained expansions.
    print("\nGenerating constrained Ollama expansions...")

    expanded_queries = []

    for index, question_data in enumerate(questions, start=1):
        original_question = question_data["question"]

        print(
            f"\n[{index}/{len(questions)}] "
            f"{original_question}"
        )

        expanded_query = expand_query(original_question)

        expanded_queries.append(expanded_query)

        print(f"Expanded: {expanded_query}")

        # Save progress after every question.
        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        OUTPUT_PATH.write_text(
            json.dumps(
                expanded_queries,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # Evaluate original questions.
    print("\nEvaluating original BGE queries...")

    original_results = evaluate_all(
        questions,
        [item["question"] for item in questions],
        chunks,
        embeddings,
        model,
    )

    # Evaluate constrained expansions.
    print("\nEvaluating constrained expanded queries...")

    expanded_results = evaluate_all(
        questions,
        expanded_queries,
        chunks,
        embeddings,
        model,
    )

    # Print aggregate results.
    print("\n" + "=" * 55)
    print("BASELINE VS CONSTRAINED QUERY EXPANSION")
    print("=" * 55)

    baseline_metrics = print_metrics(
        "Original BGE",
        original_results,
    )

    expanded_metrics = print_metrics(
        "Constrained Ollama Expansion",
        expanded_results,
    )

    # Print question-level MRR comparison.
    print("\nQUESTION-LEVEL MRR COMPARISON")
    print("-" * 55)

    for index, (original, expanded) in enumerate(
        zip(original_results, expanded_results),
        start=1,
    ):
        difference = expanded["mrr"] - original["mrr"]

        print(
            f"Q{index:02d} | "
            f"Baseline: {original['mrr']:.2f} | "
            f"Constrained: {expanded['mrr']:.2f} | "
            f"Change: {difference:+.2f}"
        )

    print("\nMRR CHANGE")
    print("-" * 40)
    print(
        f"{expanded_metrics['mrr'] - baseline_metrics['mrr']:+.4f}"
    )

    print("\nEvaluation complete.")
    print(f"Expanded queries saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
