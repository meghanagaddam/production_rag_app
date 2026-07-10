from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from rich import print

from production_rag_app.config import (
    CHUNKS_FILE,
    RAW_DATA_DIR,
    create_data_directories,
)
from production_rag_app.models import DocumentChunk


class DoclingIngestionService:
    def __init__(
        self,
        converter: DocumentConverter | None = None,
        chunker: HybridChunker | None = None,
    ) -> None:
        self.converter = converter or DocumentConverter()
        self.chunker = chunker or HybridChunker()

    def ingest_directory(self, directory: Path) -> list[DocumentChunk]:
        pdf_paths = sorted(directory.rglob("*.pdf"))

        if not pdf_paths:
            print(f"[yellow]No PDFs found in {directory}.[/yellow]")
            return []

        all_chunks: list[DocumentChunk] = []

        for pdf_path in pdf_paths:
            try:
                chunks = self.ingest_pdf(pdf_path)
                all_chunks.extend(chunks)

                print(
                    f"[green]Processed[/green] {pdf_path.name}: "
                    f"{len(chunks)} chunks"
                )
            except Exception as exc:
                print(
                    f"[bold red]Failed to process {pdf_path.name}:[/bold red] "
                    f"{exc}"
                )

        return all_chunks

    def ingest_pdf(self, path: Path) -> list[DocumentChunk]:
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a PDF file, received: {path}")

        document_id = self._create_document_id(path)

        conversion_result = self.converter.convert(path)
        docling_document = conversion_result.document

        docling_chunks = self.chunker.chunk(dl_doc=docling_document)

        chunks: list[DocumentChunk] = []

        for chunk_index, chunk in enumerate(docling_chunks):
            text = getattr(chunk, "text", "").strip()

            if not text:
                continue

            metadata = self._extract_chunk_metadata(chunk)

            chunks.append(
                DocumentChunk.from_source(
                    text=text,
                    source_path=path,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    page_numbers=metadata.pop("page_numbers", []),
                    headings=metadata.pop("headings", []),
                    metadata=metadata,
                )
            )

        return chunks

    @staticmethod
    def _create_document_id(path: Path) -> str:
        hasher = hashlib.sha256()

        with path.open("rb") as file:
            while block := file.read(8192):
                hasher.update(block)

        return hasher.hexdigest()

    @staticmethod
    def _extract_chunk_metadata(chunk: Any) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "chunking_strategy": "docling_hybrid",
        }

        chunk_meta = getattr(chunk, "meta", None)

        if chunk_meta is None:
            return metadata

        headings = getattr(chunk_meta, "headings", None)
        if headings:
            metadata["headings"] = [
                str(heading)
                for heading in headings
                if heading is not None
            ]

        captions = getattr(chunk_meta, "captions", None)
        if captions:
            metadata["captions"] = [
                str(caption)
                for caption in captions
                if caption is not None
            ]

        page_numbers: set[int] = set()

        doc_items = getattr(chunk_meta, "doc_items", None) or []

        for item in doc_items:
            provenance = getattr(item, "prov", None) or []

            for prov_item in provenance:
                page_number = getattr(prov_item, "page_no", None)

                if page_number is not None:
                    page_numbers.add(int(page_number))

        if page_numbers:
            metadata["page_numbers"] = sorted(page_numbers)

        return metadata


def write_chunks_to_jsonl(
    chunks: Iterable[DocumentChunk],
    output_path: Path,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(chunk.model_dump_json() + "\n")
            count += 1

    return count


def main() -> None:
    create_data_directories()

    ingestion_service = DoclingIngestionService()

    print(f"[bold cyan]Reading PDFs from:[/bold cyan] {RAW_DATA_DIR}")

    chunks = ingestion_service.ingest_directory(RAW_DATA_DIR)

    if not chunks:
        print("[yellow]No chunks were created.[/yellow]")
        return

    written_count = write_chunks_to_jsonl(
        chunks=chunks,
        output_path=CHUNKS_FILE,
    )

    print()
    print(f"[bold green]Ingestion completed.[/bold green]")
    print(f"Documents directory: {RAW_DATA_DIR}")
    print(f"Chunks created: {written_count}")
    print(f"Output: {CHUNKS_FILE}")

    print()
    print("[bold cyan]Sample chunk:[/bold cyan]")
    print(json.dumps(chunks[0].model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()