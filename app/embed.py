from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

try:
    from pypdf import PdfReader
except ImportError:
    try:
        from PyPDF2 import PdfReader
    except ImportError as exc:
        raise ImportError(
            "A PDF reader library is required. Install it via pip: `pip install pypdf` or `pip install PyPDF2`."
        ) from exc

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError as exc:
        raise ImportError(
            "langchain_text_splitters is required. Install it via pip: `pip install langchain-text-splitters`."
        ) from exc


def set_hf_token() -> None:
    """Ensure HF_TOKEN is available for Hugging Face Hub downloads."""
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        os.environ.setdefault("HF_HUB_TOKEN", hf_token)
        print("Using HF_TOKEN for Hugging Face Hub downloads.")
    else:
        print(
            "Warning: HF_TOKEN is not set. Model downloads may be slower or rate-limited."
        )

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise ImportError(
        "sentence-transformers is required. Install it via pip: `pip install sentence-transformers`."
    ) from exc

import numpy as np


def load_documents(source_dir: str | Path) -> list[str]:
    """Load all PDF documents from a directory and return raw text pages."""
    source_path = Path(source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Documents folder not found: {source_path}")

    pdf_paths = sorted(source_path.rglob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {source_path.resolve()}")

    pages: list[str] = []
    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text)
    return pages


def chunk_texts(
    texts: Iterable[str],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text into chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text("\n\n".join(texts))


def embed_chunks(
    chunks: list[str],
    model_name: str = "all-mpnet-base-v2",
    batch_size: int = 16,
) -> np.ndarray:
    """Generate embeddings for text chunks in batches."""
    if not chunks:
        return np.zeros((0, 0), dtype=np.float32)

    model = SentenceTransformer(model_name)
    embeddings_list: list[np.ndarray] = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_embeddings = model.encode(
            batch,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        embeddings_list.append(batch_embeddings)

    embeddings = np.vstack(embeddings_list)
    return embeddings


def save_embeddings(embeddings: np.ndarray, output_path: str | Path) -> None:
    """Save embeddings array to a NumPy .npy file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output_path), embeddings)


def main() -> None:
    set_hf_token()
    project_root = Path(__file__).resolve().parent.parent
    documents_dir = project_root / "documents"
    output_file = project_root / "vector_db" / "embeddings.npy"

    print(f"Loading PDFs from: {documents_dir}")
    pages = load_documents(documents_dir)
    print(f"Loaded {len(pages)} PDF page(s) from documents.")

    chunks = chunk_texts(pages, chunk_size=1000, chunk_overlap=200)
    print(f"Created {len(chunks)} chunks.")

    embeddings = embed_chunks(chunks, model_name="all-mpnet-base-v2", batch_size=16)
    print(f"Embedding array shape: {embeddings.shape}")
    if embeddings.ndim == 2:
        print(f"Embedding dimensions: {embeddings.shape[1]}")
    else:
        print("Embedding result has unexpected number of dimensions.")

    save_embeddings(embeddings, output_file)
    print(f"Saved embeddings to: {output_file.resolve()}")


if __name__ == "__main__":
    main()
