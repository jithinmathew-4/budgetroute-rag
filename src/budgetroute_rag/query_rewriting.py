import ollama


def rewrite_query(
    question: str,
    model: str = "llama3.2:3b",
) -> str:
    """Rewrite a user question into a focused technical search query."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a search query rewriting assistant. "
                    "Rewrite the user's question as ONE focused technical "
                    "search query suitable for semantic vector retrieval. "
                    "Preserve the original intent and scope. "
                    "Use precise technical terminology where appropriate. "
                    "Do not introduce unrelated concepts or assumptions. "
                    "Do not answer the question. "
                    "Return only the rewritten query."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        options={"temperature": 0.0},
    )

    rewritten = response["message"]["content"].strip()
    rewritten = rewritten.strip('"').strip("'")

    if not rewritten:
        raise ValueError("The model returned an empty rewritten query.")

    return rewritten