from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader


def get_pdf_page_count(pdf_path: str | Path) -> int:
    """Return the number of pages in a PDF file."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if not pdf_path.is_file():
        raise ValueError(f"Path is not a file: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    return len(reader.pages)


def get_pdf_page_counts(root: str | Path, extensions: tuple[str, ...] = (".pdf",)) -> dict[Path, int]:
    """Return a mapping of PDF file paths to page counts for a directory or a single file."""
    root = Path(root)
    if root.is_file():
        return {root: get_pdf_page_count(root)}

    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")

    page_counts: dict[Path, int] = {}
    for path in root.rglob("*"):
        if path.suffix.lower() in extensions:
            page_counts[path] = get_pdf_page_count(path)
    return page_counts


if __name__ == "__main__":
    source = Path("documents")
    counts = get_pdf_page_counts(source)

    if not counts:
        print("No PDF files found in the documents folder.")
    else:
        print(f"Found {len(counts)} PDF file(s) in {source.resolve()}")
        for pdf_path, page_count in sorted(counts.items()):
            print(f"{pdf_path}: {page_count} pages")

    