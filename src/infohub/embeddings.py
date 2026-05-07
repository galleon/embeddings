import logging
from pathlib import Path

import pandas as pd
from openai import OpenAI

from infohub.text_processing import extract_and_chunk

logger = logging.getLogger(__name__)

_EMBED_MODEL = "text-embedding-3-small"
_BATCH_SIZE = 100


def calculate_embeddings(
    texts: list[str],
    client: OpenAI | None = None,
    model: str = _EMBED_MODEL,
    batch_size: int = _BATCH_SIZE,
) -> list[list[float]]:
    """Return one embedding vector per input text, processed in batches."""
    if not texts:
        return []

    client = client or OpenAI()
    embeddings: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        logger.info(
            "Embedding batch %d–%d of %d",
            start + 1,
            start + len(batch),
            len(texts),
        )
        response = client.embeddings.create(input=batch, model=model)
        embeddings.extend(item.embedding for item in response.data)

    return embeddings


def process_html_file(
    file_path: str | Path,
    client: OpenAI | None = None,
    max_tokens: int = 512,
    embed_model: str = _EMBED_MODEL,
    batch_size: int = _BATCH_SIZE,
) -> dict:
    """Extract, chunk, and embed a single HTML file.

    Returns a dict with keys:
        file_path  – absolute path string
        chunks     – list of text strings
        embeddings – list of embedding vectors (one per chunk)
    """
    path = Path(file_path).resolve()
    chunks = extract_and_chunk(path, max_tokens=max_tokens)
    logger.info("%s → %d chunks", path.name, len(chunks))

    embeddings = calculate_embeddings(
        chunks, client=client, model=embed_model, batch_size=batch_size
    )

    return {
        "file_path": str(path),
        "chunks": chunks,
        "embeddings": embeddings,
    }


def process_html_directory(
    directory: str | Path,
    client: OpenAI | None = None,
    max_tokens: int = 512,
    embed_model: str = _EMBED_MODEL,
    batch_size: int = _BATCH_SIZE,
) -> pd.DataFrame:
    """Process all HTML files in a directory and return a flat DataFrame.

    Columns: file_path (str), chunk (str), embedding (list[float])
    """
    html_files = sorted(Path(directory).rglob("*.html"))
    if not html_files:
        logger.warning("No HTML files found in %s", directory)
        return pd.DataFrame(columns=["file_path", "chunk", "embedding"])

    client = client or OpenAI()
    rows: list[dict] = []

    for html_file in html_files:
        result = process_html_file(
            html_file,
            client=client,
            max_tokens=max_tokens,
            embed_model=embed_model,
            batch_size=batch_size,
        )
        for chunk, embedding in zip(result["chunks"], result["embeddings"]):
            rows.append(
                {
                    "file_path": result["file_path"],
                    "chunk": chunk,
                    "embedding": embedding,
                }
            )

    return pd.DataFrame(rows)
