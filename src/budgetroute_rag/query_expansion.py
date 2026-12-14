
import json
import ollama


def generate_search_queries(
    question: str,
    model: str = "llama3.2:3b",
    num_queries: int = 2,
) -> list[str]:
    """Generate distinct, focused retrieval queries from a question."""

    if not question.strip():
        raise ValueError("Question must not be empty")

    if num_queries <= 0:
        raise ValueError("num_queries must be greater than zero")

    system_prompt = f"""
You are a query expansion component in a RAG system
for scikit-learn documentation.

Generate exactly {num_queries} distinct search queries
based on the user's original question.

IMPORTANT RULES:

1. Preserve the original question's intent.
2. Do not simply rephrase the original question.
3. Each query must target a different piece of information.
4. Use terminology likely to appear in technical documentation.
5. Do not answer the question.
6. Do not introduce unrelated concepts.
7. Do not invent technical details.
8. Make every query independently understandable.

SPECIAL INSTRUCTIONS:

For comparison questions:
- Create separate queries for each concept being compared.
- Do not make both queries generic comparison questions.
- Focus each query on the specific behaviour or functionality
  of one concept.

For process questions:
- Use different queries to target different stages or aspects
  of the process.

For definition questions:
- Use one query for the definition.
- Use another query for the underlying mechanism or purpose.

EXAMPLE:

Original question:
"What is the difference between a decision tree classifier
and a decision tree regressor?"

Good queries:
- "How does DecisionTreeClassifier make class predictions?"
- "How does DecisionTreeRegressor predict numerical values?"

Bad queries:
- "Decision tree classifier vs regressor"
- "Difference between decision tree classifier and regressor"

Return valid JSON in this exact structure:

{{
    "queries": [
        "First focused search query",
        "Second focused search query"
    ]
}}

Return JSON only.
"""

    response = ollama.chat(
        model=model,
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
            "Ollama returned invalid JSON for query expansion"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("Query expansion response must be a JSON object")

    queries = data.get("queries")

    if not isinstance(queries, list):
        raise ValueError("Query expansion response must contain a list")

    cleaned_queries = []
    seen = {question.strip().casefold()}

    for query in queries:
        if not isinstance(query, str):
            continue

        query = query.strip()

        if not query or query.casefold() in seen:
            continue

        seen.add(query.casefold())
        cleaned_queries.append(query)

        if len(cleaned_queries) == num_queries:
            break

    if not cleaned_queries:
        raise ValueError(
            "Ollama did not generate any valid search queries"
        )

    return cleaned_queries
