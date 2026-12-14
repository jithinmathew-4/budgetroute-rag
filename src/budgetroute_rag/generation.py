
import ollama

from budgetroute_rag.chunking import Chunk


def generate_answer(
    question: str,
    retrieved_chunks: list[tuple[Chunk, float]],
    model: str = "llama3.2:3b",
) -> str:
    """Generate a grounded answer using retrieved documentation."""

    if not question.strip():
        raise ValueError("Question must not be empty")

    if not retrieved_chunks:
        raise ValueError("At least one retrieved chunk is required")

    context_parts = []

    for rank, (chunk, score) in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Document {rank}]\n"
            f"Source: {chunk.source}\n"
            f"Retrieval score: {score:.4f}\n"
            f"Content:\n{chunk.text}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
You are a precise technical assistant answering questions
about the scikit-learn documentation.

Your answers must be grounded in the documentation supplied
by the user.

STRICT RULES:

1. Use only information supported by the supplied context.
2. Never invent technical details, examples, parameters,
   algorithm behaviour, or implementation steps.
3. Answer the exact question. Avoid unrelated information.
4. Do not confuse related technical concepts.
5. Do not repeat the same explanation in different words.
6. Do not assume that a retrieved passage is relevant
   merely because it appears in the context.
7. Do not treat retrieval scores as evidence of factual correctness.
8. If the context is insufficient, explicitly say so.
9. If a passage is incomplete, do not invent its missing content.
10. Do not claim that an algorithm always behaves in a certain
    way unless the supplied documentation supports that claim.

ANSWER FORMAT:

- Start with a direct answer.
- Use numbered steps only when explaining a process.
- Use bullet points for important details.
- Keep the answer concise and easy to understand.
- Include examples only when supported by the context.
- Avoid unnecessary introductions and conclusions.

Before responding, check that every factual statement
is supported by the supplied documentation.
"""

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Retrieved documentation:\n{context}"
                ),
            },
        ],
        options={"temperature": 0.1},
    )

    return response.message.content.strip()
