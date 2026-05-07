from pathlib import Path

import tiktoken
from bs4 import BeautifulSoup


def extract_text_from_html(file_path: str | Path) -> str:
    """Read an HTML file and return its visible plain text."""
    path = Path(file_path)
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            raw = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raw = path.read_bytes().decode("utf-8", errors="replace")

    soup = BeautifulSoup(raw, "html.parser")

    for tag in soup(["script", "style"]):
        tag.decompose()

    return soup.get_text(separator=" ", strip=True)


def chunk_text(text: str, max_tokens: int = 512, model: str = "cl100k_base") -> list[str]:
    """Split text into chunks that each fit within max_tokens."""
    enc = tiktoken.get_encoding(model)
    words = text.split()
    chunks: list[str] = []
    current_words: list[str] = []
    current_token_count = 0

    for word in words:
        word_tokens = len(enc.encode(word + " "))
        if current_token_count + word_tokens > max_tokens:
            if current_words:
                chunks.append(" ".join(current_words))
            current_words = [word]
            current_token_count = word_tokens
        else:
            current_words.append(word)
            current_token_count += word_tokens

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def extract_and_chunk(
    file_path: str | Path,
    max_tokens: int = 512,
    model: str = "cl100k_base",
) -> list[str]:
    """Extract plain text from an HTML file and split it into token-bounded chunks."""
    text = extract_text_from_html(file_path)
    return chunk_text(text, max_tokens=max_tokens, model=model)
