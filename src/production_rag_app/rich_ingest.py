from pathlib import Path

from docling.document_converter import DocumentConverter
from rich import print

from production_rag_app.config import RAW_DATA_DIR


def inspect_pdf(path: Path) -> None:
    converter = DocumentConverter()
    result = converter.convert(path)

    markdown = result.document.export_to_markdown()

    print(f"\n[bold cyan]File:[/bold cyan] {path}")
    print(f"[bold cyan]Markdown length:[/bold cyan] {len(markdown)} characters\n")
    print(markdown[:3000])


def main() -> None:
    pdfs = sorted(RAW_DATA_DIR.rglob("*.pdf"))

    if not pdfs:
        print("[yellow]No PDFs found in data/raw.[/yellow]")
        return

    for pdf in pdfs:
        inspect_pdf(pdf)


if __name__ == "__main__":
    main()