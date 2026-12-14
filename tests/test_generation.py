
from unittest.mock import patch

import pytest

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.generation import generate_answer


def test_generate_answer_rejects_empty_question():
    with pytest.raises(ValueError, match="Question must not be empty"):
        generate_answer("   ", [])


def test_generate_answer_rejects_empty_chunks():
    with pytest.raises(ValueError, match="At least one retrieved chunk is required"):
        generate_answer("What is a decision tree?", [])


@patch("budgetroute_rag.generation.ollama.chat")
def test_generate_answer_calls_ollama(mock_chat):
    mock_chat.return_value.message.content = (
        "A decision tree is a supervised learning method."
    )

    chunk = Chunk(
        source="modules/tree.rst",
        chunk_index=0,
        text="Decision trees are supervised learning methods.",
        token_count=8,
    )

    result = generate_answer(
        "What is a decision tree?",
        [(chunk, 0.91)],
    )

    assert result == "A decision tree is a supervised learning method."
    mock_chat.assert_called_once()

    call_arguments = mock_chat.call_args.kwargs

    assert call_arguments["model"] == "llama3.2:3b"

    messages = call_arguments["messages"]
    user_message = messages[1]["content"]

    assert "What is a decision tree?" in user_message
    assert "Decision trees are supervised learning methods." in user_message
    assert "modules/tree.rst" in user_message
