import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from budgetroute_rag.chunking import Chunk
from budgetroute_rag.contextualization import build_contextual_text


MODEL_NAME = "BAAI/bge-small-en-v1.5"

CHUNK_PATH = Path("data/chunks/chunks.jsonl")
DOCUMENT_ROOT = Path("data/raw/scikit-learn-source/doc")
OUTPUT_PATH = Path("data/index/contextual_embeddings.npy")

BATCH_SIZE = 32


def load_chunks():
    with CHUNK_PATH.open(encoding="utf-8") as file:
        return [
            Chunk(**json.loads(line))
            for line in file
        ]


def main():
    print("\nLoading existing chunks...")
    chunks = load_chunks()
    print(f"Chunks loaded: {len(chunks)}")

    print("\nLoading BGE embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("\nAdding document and section context...")
    contextual_texts = [
        build_contextual_text(chunk, str(DOCUMENT_ROOT))
        for chunk in chunks
    ]

    print("\nGenerating contextual embeddings...")
    embeddings = model.encode(
        contextual_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_PATH, embeddings)

    print("\n" + "=" * 50)
    print("CONTEXTUAL EMBEDDING GENERATION COMPLETE")
    print("=" * 50)

    print(f"Chunks: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding dtype: {embeddings.dtype}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nExample contextual input:")
    print("-" * 50)
    print(contextual_texts[8])


if __name__ == "__main__":
    main()
