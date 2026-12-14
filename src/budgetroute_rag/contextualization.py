
from functools import lru_cache
from pathlib import Path

from budgetroute_rag.chunking import Chunk


VALID_ADORNMENTS = "=-~^\"'+#*"


def _is_adornment(line: str) -> bool:
    stripped = line.strip()
    return (
        len(stripped) >= 3
        and len(set(stripped)) == 1
        and stripped[0] in VALID_ADORNMENTS
    )


def extract_rst_headings(text: str) -> list[str]:
    lines = text.splitlines()
    headings = []

    for index in range(len(lines) - 1):
        title = lines[index].strip()
        underline = lines[index + 1].strip()

        if (
            title
            and _is_adornment(underline)
            and len(underline) >= len(title)
        ):
            headings.append(title)

    return headings


@lru_cache(maxsize=512)
def build_document_context(source: str, document_root: str) -> str:
    document_path = Path(document_root) / source

    if not document_path.exists():
        raise FileNotFoundError(document_path)

    text = document_path.read_text(encoding="utf-8")
    headings = extract_rst_headings(text)

    if headings:
        title = headings[0]
    else:
        title = Path(source).stem.replace("_", " ")

    return f"Document: {title}"


def build_contextual_text(
    chunk: Chunk,
    document_root: str,
) -> str:
    context = build_document_context(
        chunk.source,
        document_root,
    )

    return f"{context}\n\n{chunk.text}"
