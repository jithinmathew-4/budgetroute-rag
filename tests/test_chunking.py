import re
import pytest

from budgetroute_rag.ingest import Document
from budgetroute_rag.chunking import chunk_documents



class FakeTokenizer:
    """A lightweight tokenizer for unit testing."""

    def encode(self, text, add_special_tokens=False):
        tokens = text.split()

        if add_special_tokens:
            return [101] + tokens + [102]

        return tokens

    def __call__(
        self,
        text,
        add_special_tokens=False,
        return_offsets_mapping=False,
    ):
        matches = list(re.finditer(r"\S+", text))

        result = {
            "input_ids": list(range(len(matches))),
        }

        if return_offsets_mapping:
            result["offset_mapping"] = [
                match.span() for match in matches
            ]

        return result

class WordPieceFakeTokenizer:
    """Simulates a tokenizer that splits one word into subword tokens."""

    def _get_offsets(self, text):
        offsets = []

        for match in re.finditer(r"\S+", text):
            word = match.group()

            if word == "beta":
                # Simulate beta being split into be + ta.
                offsets.append((match.start(), match.start() + 2))
                offsets.append((match.start() + 2, match.end()))
            else:
                offsets.append(match.span())

        return offsets

    def encode(self, text, add_special_tokens=False):
        tokens = self._get_offsets(text)
        token_ids = list(range(len(tokens)))

        if add_special_tokens:
            return [101] + token_ids + [102]

        return token_ids

    def __call__(
        self,
        text,
        add_special_tokens=False,
        return_offsets_mapping=False,
    ):
        offsets = self._get_offsets(text)

        result = {"input_ids": list(range(len(offsets)))}

        if return_offsets_mapping:
            result["offset_mapping"] = offsets

        return result

@pytest.fixture
def tokenizer():
    return FakeTokenizer()


def test_short_document_creates_one_chunk(tokenizer):
    document = Document(
        source="guide.rst",
        text="Machine learning is interesting.",
    )

    chunks = chunk_documents([document], tokenizer)

    assert len(chunks) == 1
    assert chunks[0].source == "guide.rst"
    assert chunks[0].chunk_index == 0


def test_chunk_size_does_not_exceed_limit(tokenizer):
    document = Document(
        source="guide.rst",
        text="machine " * 300,
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=100,
        overlap=20,
    )

    for chunk in chunks:
        assert chunk.token_count <= 100


def test_overlap_is_preserved(tokenizer):
    document = Document(
        source="guide.rst",
        text=" ".join(f"word{i}" for i in range(10)),
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=6,
        overlap=2,
    )

    first_tokens = chunks[0].text.split()
    second_tokens = chunks[1].text.split()

    assert first_tokens[-2:] == second_tokens[:2]


def test_chunk_indexes_restart_for_each_document(tokenizer):
    documents = [
        Document(source="first.rst", text="first " * 300),
        Document(source="second.rst", text="second " * 300),
    ]

    chunks = chunk_documents(documents, tokenizer)

    first_indexes = [
        chunk.chunk_index for chunk in chunks
        if chunk.source == "first.rst"
    ]
    second_indexes = [
        chunk.chunk_index for chunk in chunks
        if chunk.source == "second.rst"
    ]

    assert first_indexes[0] == 0
    assert second_indexes[0] == 0


def test_rejects_invalid_chunk_size(tokenizer):
    document = Document(source="guide.rst", text="Some text")

    with pytest.raises(ValueError):
        chunk_documents(
            [document],
            tokenizer,
            chunk_size=0,
        )


def test_rejects_invalid_overlap(tokenizer):
    document = Document(source="guide.rst", text="Some text")

    with pytest.raises(ValueError):
        chunk_documents(
            [document],
            tokenizer,
            chunk_size=100,
            overlap=100,
        )


def test_rejects_impossible_model_limit(tokenizer):
    document = Document(
        source="guide.rst",
        text="word " * 10,
    )



    with pytest.raises(ValueError):
        chunk_documents(
            [document],
            tokenizer,
            chunk_size=10,
            overlap=0,
            max_seq_length=2,
        )

def test_preserves_original_text_formatting(tokenizer):
    original_text = "Compare cv_splitters and fold-to-fold results."

    document = Document(
        source="guide.rst",
        text=original_text,
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=100,
        overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].text == original_text
def test_does_not_split_words_at_subword_boundaries():
    tokenizer = WordPieceFakeTokenizer()

    document = Document(
        source="wordpiece_test.rst",
        text="alpha beta gamma delta",
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=2,
        overlap=0,
    )

    chunk_texts = [chunk.text for chunk in chunks]

    assert chunk_texts == [
        "alpha",
        "beta",
        "gamma delta",
    ]

def test_prefers_paragraph_boundaries(tokenizer):
    document = Document(
        source="guide.rst",
        text=(
            "First paragraph contains useful information.\n\n"
            "Second paragraph contains additional information.\n\n"
            "Third paragraph explains another concept."
        ),
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=7,
        overlap=0,
    )

    for chunk in chunks:
        assert "\n\n" not in chunk.text or chunk.token_count <= 7


def test_preserves_heading_with_following_content(tokenizer):
    document = Document(
        source="guide.rst",
        text=(
            "Classification\n"
            "==============\n\n"
            "A classifier predicts class labels."
        ),
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=100,
        overlap=0,
    )

    assert len(chunks) == 1
    assert "Classification" in chunks[0].text
    assert "A classifier predicts class labels." in chunks[0].text
def test_keeps_multiline_bullet_together(tokenizer):
    first_bullet = (
        "- Decision trees can be unstable because small variations in\n"
        "  the data might result in a completely different tree being generated."
    )

    second_bullet = (
        "- Another limitation explains why decision trees may not "
        "generalize well to unseen data."
    )

    document = Document(
        source="guide.rst",
        text=(
            "Introduction contains some general information.\n\n"
            f"{first_bullet}\n\n"
            f"{second_bullet}"
        ),
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=22,
        overlap=0,
    )

    matching_chunks = [
        chunk for chunk in chunks
        if "Decision trees can be unstable" in chunk.text
    ]

    assert len(matching_chunks) == 1
    assert " ".join(first_bullet.split()) in " ".join(
    matching_chunks[0].text.split()
)
def test_keeps_paragraph_together_when_it_fits(tokenizer):
    paragraph = (
        "Decision trees recursively split the data "
        "using feature values to make predictions."
    )

    document = Document(
        source="guide.rst",
        text=(
            "Introduction contains general information.\n\n"
            f"{paragraph}\n\n"
            "Another paragraph explains a different concept."
        ),
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=22,
        overlap=0,
    )

    matching_chunks = [
        chunk for chunk in chunks
        if "Decision trees recursively" in chunk.text
    ]

    assert len(matching_chunks) == 1
    assert paragraph in matching_chunks[0].text
def test_heading_stays_with_its_content_when_chunking(tokenizer):
    heading = "Classification"
    content = (
        "A decision tree classifier predicts class labels "
        "by recursively splitting training data."
    )

    document = Document(
        source="guide.rst",
        text=(
            "Previous section contains some general information.\n\n"
            f"{heading}\n"
            "==============\n\n"
            f"{content}"
        ),
    )

    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=14,
        overlap=0,
    )

    matching_chunks = [
        chunk for chunk in chunks
        if "A decision tree classifier" in chunk.text
    ]

    assert len(matching_chunks) == 1
    assert heading in matching_chunks[0].text
