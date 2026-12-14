
from dataclasses import dataclass
from typing import Any

from budgetroute_rag.ingest import Document


@dataclass(frozen=True)
class Chunk:
    """Represents one chunk of a source document."""

    source: str
    chunk_index: int
    text: str
    token_count: int


def _align_end_to_word_boundary(
    text: str,
    offsets: list[tuple[int, int]],
    start: int,
    end: int,
) -> int:
    """Move the chunk end backwards to a whitespace boundary."""

    if end >= len(offsets):
        return end

    for candidate in range(end, start, -1):
        previous_end = offsets[candidate - 1][1]
        next_start = offsets[candidate][0]

        if text[previous_end:next_start].isspace():
            return candidate

    return end


def _align_start_to_word_boundary(
    text: str,
    offsets: list[tuple[int, int]],
    start: int,
    minimum_start: int,
    maximum_start: int,
) -> int:
    """Move the chunk start forward to a whitespace boundary."""

    candidate = max(start, minimum_start)

    while candidate < maximum_start:
        previous_end = offsets[candidate - 1][1]
        current_start = offsets[candidate][0]

        if text[previous_end:current_start].isspace():
            return candidate

        candidate += 1

    return candidate


def _split_into_blocks(text: str) -> list[str]:
    """Split text into paragraphs and other logical blocks."""

    blocks = []
    current_block = []

    for line in text.splitlines():
        if line.strip():
            current_block.append(line)
        elif current_block:
            blocks.append("\n".join(current_block))
            current_block = []

    if current_block:
        blocks.append("\n".join(current_block))

    return blocks


def _get_heading(block: str) -> str | None:
    """Return an RST heading title when the block contains one."""

    lines = [line.strip() for line in block.splitlines()]

    if len(lines) < 2:
        return None

    valid_chars = "=-~^\"'+#*"

    def is_underline(line: str) -> bool:
        return (
            len(line) >= 3
            and len(set(line)) == 1
            and line[0] in valid_chars
        )

    # Standard RST heading:
    #
    # Classification
    # ==============
    if is_underline(lines[-1]):
        title = lines[-2]

        if title and len(lines[-1]) >= len(title):
            return title

    # RST heading with an overline:
    #
    # ==============
    # Classification
    # ==============
    if (
        len(lines) >= 3
        and is_underline(lines[0])
        and is_underline(lines[-1])
        and lines[0][0] == lines[-1][0]
    ):
        title = lines[1]

        if title and len(lines[0]) >= len(title):
            return title

    return None


def _split_into_sections(
    text: str,
) -> list[tuple[str | None, list[str]]]:
    """Group logical blocks under their RST section headings."""

    sections = []
    current_heading = None
    current_blocks = []

    for block in _split_into_blocks(text):
        heading = _get_heading(block)

        if heading is not None:
            if current_blocks:
                sections.append((current_heading, current_blocks))

            current_heading = heading
            current_blocks = []
        else:
            current_blocks.append(block)

    if current_blocks:
        sections.append((current_heading, current_blocks))

    return sections


def chunk_documents(
    documents: list[Document],
    tokenizer: Any,
    chunk_size: int = 400,
    overlap: int = 60,
    max_seq_length: int = 512,
) -> list[Chunk]:
    """Create section-aware chunks while respecting tokenizer limits."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size"
        )

    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be greater than zero")

    special_tokens = (
        len(tokenizer.encode("", add_special_tokens=True))
        - len(tokenizer.encode("", add_special_tokens=False))
    )

    max_content_tokens = min(chunk_size, max_seq_length - special_tokens)

    if max_content_tokens <= 0:
        raise ValueError("Model sequence limit is too small")

    chunks = []

    for document in documents:
        sections = _split_into_sections(document.text)
        chunk_index = 0

        for heading, blocks in sections:
            prefix = heading or ""

            prefix_tokens = len(
                tokenizer.encode(prefix, add_special_tokens=False)
            )

            if prefix_tokens >= max_content_tokens:
                prefix = ""

            def render(chunk_blocks: list[str]) -> str:
                body = "\n\n".join(chunk_blocks)
                return f"{prefix}\n\n{body}" if prefix else body

            def count(text: str) -> int:
                return len(
                    tokenizer.encode(text, add_special_tokens=False)
                )

            def fits(chunk_blocks: list[str]) -> bool:
                return count(render(chunk_blocks)) <= max_content_tokens

            def save(chunk_blocks: list[str]) -> None:
                nonlocal chunk_index

                if not chunk_blocks:
                    return

                chunk_text = render(chunk_blocks)
                token_count = count(chunk_text)

                if token_count > max_content_tokens:
                    raise ValueError(
                        f"Chunk exceeds limit: {document.source}, "
                        f"{token_count} tokens"
                    )

                chunks.append(
                    Chunk(
                        source=document.source,
                        chunk_index=chunk_index,
                        text=chunk_text,
                        token_count=token_count,
                    )
                )
                chunk_index += 1

            def split_block(block: str) -> None:
                nonlocal chunk_index

                encoded = tokenizer(
                    block,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                )
                offsets = encoded["offset_mapping"]

                start = 0
                effective_overlap = min(overlap, max_content_tokens - 1)

                while start < len(offsets):
                    end = min(start + max_content_tokens, len(offsets))

                    end = _align_end_to_word_boundary(
                        block, offsets, start, end
                    )

                    if end <= start:
                        end = min(start + max_content_tokens, len(offsets))

                    while end > start:
                        body = block[
                            offsets[start][0]:offsets[end - 1][1]
                        ]
                        chunk_text = render([body])

                        if count(chunk_text) <= max_content_tokens:
                            break

                        end -= 1

                        end = _align_end_to_word_boundary(
                            block, offsets, start, end
                        )

                    if end <= start:
                        raise ValueError(
                            f"Cannot fit text with section heading: "
                            f"{document.source}"
                        )

                    save([body])

                    if end >= len(offsets):
                        break

                    next_start = max(end - effective_overlap, start + 1)

                    start = _align_start_to_word_boundary(
                        block,
                        offsets,
                        next_start,
                        start + 1,
                        end,
                    )

            current_blocks = []

            for block in blocks:
                if fits(current_blocks + [block]):
                    current_blocks.append(block)
                    continue

                previous_blocks = current_blocks.copy()
                save(current_blocks)
                current_blocks = []

                # Preserve complete trailing blocks as overlap when possible.
                overlap_blocks = []

                for previous_block in reversed(previous_blocks):
                    trial = [previous_block] + overlap_blocks
                    overlap_text = "\n\n".join(trial)

                    if (
                        count(overlap_text) <= overlap
                        and fits(trial + [block])
                    ):
                        overlap_blocks = trial
                    else:
                        break

                current_blocks = overlap_blocks

                if fits(current_blocks + [block]):
                    current_blocks.append(block)
                elif fits([block]):
                    current_blocks = [block]
                else:
                    save(current_blocks)
                    current_blocks = []
                    split_block(block)

            save(current_blocks)

    return chunks