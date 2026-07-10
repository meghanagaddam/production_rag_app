from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from production_rag_app.cross_encoder_reranker import (
    CrossEncoderReranker,
)
from production_rag_app.embeddings import EmbeddingService
from production_rag_app.generation_models import RAGResponse
from production_rag_app.ollama_llm import OllamaLLM
from production_rag_app.prompt_builder import RAGPromptBuilder
from production_rag_app.qdrant_store import QdrantVectorStore
from production_rag_app.rag_service import RAGService
from production_rag_app.retrieval_pipeline import RetrievalPipeline
from production_rag_app.retriever import SemanticRetriever
from production_rag_app.threshold_relevance_gate import (
    ThresholdRelevanceGate,
)


console = Console()


def build_rag_service() -> RAGService:
    embedding_service = EmbeddingService()
    vector_store = QdrantVectorStore()

    retriever = SemanticRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    reranker = CrossEncoderReranker()

    retrieval_pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    relevance_gate = ThresholdRelevanceGate()

    llm = OllamaLLM()
    prompt_builder = RAGPromptBuilder()

    return RAGService(
        retrieval_pipeline=retrieval_pipeline,
        relevance_gate=relevance_gate,
        llm=llm,
        prompt_builder=prompt_builder,
    )


def display_answer(response: RAGResponse) -> None:
    title = (
        "[bold yellow]Unable to Answer[/bold yellow]"
        if response.abstained
        else "[bold cyan]Grounded Answer[/bold cyan]"
    )

    border_style = (
        "yellow"
        if response.abstained
        else "cyan"
    )

    console.print(
        Panel(
            response.answer,
            title=title,
            border_style=border_style,
            expand=False,
        )
    )

    if response.relevance_reason:
        console.print(
            f"[dim]Relevance decision: "
            f"{response.relevance_reason}[/dim]"
        )


def display_sources(response: RAGResponse) -> None:
    if not response.sources:
        return

    table = Table(
        title="Retrieved Sources",
        show_lines=True,
    )

    table.add_column("Label", style="bold cyan")
    table.add_column("Source")
    table.add_column("Pages")
    table.add_column("Section")
    table.add_column("Vector Score")
    table.add_column("Reranker Score")

    for index, source in enumerate(
        response.sources,
        start=1,
    ):
        pages = (
            ", ".join(
                str(page)
                for page in source.page_numbers
            )
            if source.page_numbers
            else "Unknown"
        )

        headings = (
            " > ".join(source.headings)
            if source.headings
            else "Unknown"
        )

        reranker_score = (
            f"{source.reranker_score:.4f}"
            if source.reranker_score is not None
            else "N/A"
        )

        table.add_row(
            f"S{index}",
            source.source_file,
            pages,
            headings,
            f"{source.retrieval_score:.4f}",
            reranker_score,
        )

    console.print(table)


def display_metrics(response: RAGResponse) -> None:
    metrics = response.metrics

    table = Table(
        title="Generation Metrics",
        show_header=False,
    )

    table.add_column("Metric", style="cyan")
    table.add_column("Value")

    table.add_row("Model", metrics.model)

    table.add_row(
        "Total duration",
        _format_seconds(metrics.total_duration_seconds),
    )

    table.add_row(
        "Input tokens",
        _format_integer(metrics.input_tokens),
    )

    table.add_row(
        "Output tokens",
        _format_integer(metrics.output_tokens),
    )

    table.add_row(
        "Output tokens/second",
        _format_float(metrics.output_tokens_per_second),
    )

    console.print(table)


def _format_seconds(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.2f} seconds"


def _format_integer(value: int | None) -> str:
    if value is None:
        return "N/A"

    return str(value)


def _format_float(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.2f}"


def main() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Production RAG Assistant[/bold cyan]\n"
            "Answers are generated from retrieved documents.\n"
            "Type [bold]exit[/bold] or [bold]quit[/bold] to stop.",
            border_style="cyan",
        )
    )

    console.print(
        "\n[yellow]Loading embedding model, reranker, "
        "vector store and Ollama model...[/yellow]"
    )

    rag_service = build_rag_service()

    console.print("[green]RAG service ready.[/green]\n")

    candidate_count = IntPrompt.ask(
        "Initial retrieval candidate count",
        default=20,
    )

    final_context_count = IntPrompt.ask(
        "Final context count",
        default=5,
    )

    if final_context_count > candidate_count:
        console.print(
            "[red]Final context count cannot exceed "
            "candidate count.[/red]"
        )
        return

    while True:
        query = Prompt.ask(
            "\n[bold cyan]Question[/bold cyan]"
        ).strip()

        if query.lower() in {"exit", "quit"}:
            console.print("[yellow]Goodbye.[/yellow]")
            break

        if not query:
            console.print(
                "[red]Please enter a non-empty question.[/red]"
            )
            continue

        try:
            response = rag_service.answer(
                query=query,
                candidate_count=candidate_count,
                final_context_count=final_context_count,
            )

            console.print()
            display_answer(response)
            console.print()
            display_sources(response)
            console.print()
            display_metrics(response)

        except Exception as exc:
            console.print(
                f"[bold red]RAG request failed:[/bold red] {exc}"
            )


if __name__ == "__main__":
    main()