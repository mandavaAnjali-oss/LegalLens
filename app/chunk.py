from pathlib import Path

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError as exc:
    raise ImportError(
        "langchain_text_splitters is required for chunking. Install it via pip."
    ) from exc


def chunk_file_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split a single text string into chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)


def load_pdf_text(pdf_path: Path) -> str:
    """Extract all text from a PDF file."""
    try:
        from pypdf import PdfReader
    except ImportError:
        from PyPDF2 import PdfReader

    reader = PdfReader(str(pdf_path))
    text_parts: list[str] = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return the number of pages in a PDF file."""
    try:
        from pypdf import PdfReader
    except ImportError:
        from PyPDF2 import PdfReader

    reader = PdfReader(str(pdf_path))
    return len(reader.pages)


def chunk_documents(
    source_dir: str | Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    extensions: tuple[str, ...] = (".pdf",)
) -> None:
    source_dir = Path(source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Source path not found: {source_dir}")

    pdf_paths = sorted(
        p for p in source_dir.rglob("*") if p.suffix.lower() in extensions
    )

    if not pdf_paths:
        print(f"No PDF files found in {source_dir.resolve()}")
        return

    print(f"Found {len(pdf_paths)} PDF file(s) in {source_dir.resolve()}")

    total_pages = 0
    total_chunks = 0

    for pdf_path in pdf_paths:
        try:
            text = load_pdf_text(pdf_path)
            page_count = get_pdf_page_count(pdf_path)
        except Exception as exc:
            print(f"Skipping {pdf_path}: {exc}")
            continue

        print(f"Processing {pdf_path.name}: {page_count} page(s), extracted {len(text)} characters")

        chunks = chunk_file_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print(
            f"  {pdf_path.name}: created {len(chunks)} chunk(s) "
            f"(size={chunk_size}, overlap={chunk_overlap})"
        )

        total_pages += page_count
        total_chunks += len(chunks)

    print(f"Total extracted pages estimate: {total_pages}")
    print(f"Total chunks created: {total_chunks}")


if __name__ == "__main__":
    chunk_documents("documents")
