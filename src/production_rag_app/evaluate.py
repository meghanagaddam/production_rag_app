from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from rich import print

from production_rag_app.config import (
    RAG_EVALUATION_FILE,
    RAG_EVALUATION_RESULTS_FILE,
)
from production_rag_app.evaluation_models import (
    EvaluationCase,
    EvaluationResult,
    EvaluationSummary,
)
from production_rag_app.evaluation_store import (
    load_evaluation_cases,
)
from production_rag_app.generation_models import RAGResponse
from production_rag_app.query import build_rag_service
from production_rag_app.rag_service import RAGService


def evaluate_case(
    *,
    case: EvaluationCase,
    rag_service: RAGService,
) -> EvaluationResult:
    response = rag_service.answer(case.question)

    retrieved_source_files = [
        source.source_file
        for source in response.sources
    ]

    source_hit_at_k = _source_hit_at_k(
        expected_sources=case.expected_source_files,
        retrieved_sources=retrieved_source_files,
    )

    reciprocal_rank = _reciprocal_rank(
        expected_sources=case.expected_source_files,
        retrieved_sources=retrieved_source_files,
    )

    answer_decision_correct = (
        case.should_answer != response.abstained
    )

    keyword_match = _answer_contains_keyword(
        case=case,
        response=response,
    )

    return EvaluationResult(
        question_id=case.question_id,
        question=case.question,
        should_answer=case.should_answer,
        abstained=response.abstained,
        answer_decision_correct=answer_decision_correct,
        expected_source_files=case.expected_source_files,
        retrieved_source_files=retrieved_source_files,
        source_hit_at_k=source_hit_at_k,
        reciprocal_rank=reciprocal_rank,
        best_retrieval_score=_best_retrieval_score(response),
        best_reranker_score=_best_reranker_score(response),
        answer_contains_expected_keyword=keyword_match,
        answer=response.answer,
        relevance_reason=response.relevance_reason,
    )


def summarize_results(
    results: list[EvaluationResult],
) -> EvaluationSummary:
    if not results:
        raise ValueError("Cannot summarize empty results.")

    answerable = [
        result
        for result in results
        if result.should_answer
    ]

    unanswerable = [
        result
        for result in results
        if not result.should_answer
    ]

    keyword_results = [
        result.answer_contains_expected_keyword
        for result in answerable
        if result.answer_contains_expected_keyword is not None
    ]

    source_hit_values = [
        result.source_hit_at_k
        for result in answerable
        if result.source_hit_at_k is not None
    ]

    return EvaluationSummary(
        total_cases=len(results),
        answer_decision_accuracy=_mean_boolean(
            result.answer_decision_correct
            for result in results
        ),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        answerable_recall=_mean_boolean(
            not result.abstained
            for result in answerable
        ),
        abstention_accuracy=_mean_boolean(
            result.abstained
            for result in unanswerable
        ),
        source_hit_rate_at_k=(
            _mean_boolean(source_hit_values)
            if source_hit_values
            else 0.0
        ),
        mean_reciprocal_rank=_mean_float(
            result.reciprocal_rank
            for result in answerable
        ),
        keyword_match_rate=(
            _mean_boolean(keyword_results)
            if keyword_results
            else None
        ),
    )


def write_results(
    *,
    results: Iterable[EvaluationResult],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(result.model_dump_json() + "\n")


def _source_hit_at_k(
    *,
    expected_sources: list[str],
    retrieved_sources: list[str],
) -> bool | None:
    if not expected_sources:
        return None

    expected = set(expected_sources)

    return any(
        source in expected
        for source in retrieved_sources
    )


def _reciprocal_rank(
    *,
    expected_sources: list[str],
    retrieved_sources: list[str],
) -> float:
    if not expected_sources:
        return 0.0

    expected = set(expected_sources)

    for rank, source in enumerate(
        retrieved_sources,
        start=1,
    ):
        if source in expected:
            return 1.0 / rank

    return 0.0


def _answer_contains_keyword(
    *,
    case: EvaluationCase,
    response: RAGResponse,
) -> bool | None:
    if not case.should_answer:
        return None

    if not case.relevant_keywords:
        return None

    normalized_answer = response.answer.lower()

    return any(
        keyword.lower() in normalized_answer
        for keyword in case.relevant_keywords
    )


def _best_retrieval_score(
    response: RAGResponse,
) -> float | None:
    if not response.sources:
        return None

    return max(
        source.retrieval_score
        for source in response.sources
    )


def _best_reranker_score(
    response: RAGResponse,
) -> float | None:
    scores = [
        source.reranker_score
        for source in response.sources
        if source.reranker_score is not None
    ]

    if not scores:
        return None

    return max(scores)


def _mean_boolean(values: Iterable[bool]) -> float:
    materialized = list(values)

    if not materialized:
        return 0.0

    return sum(materialized) / len(materialized)


def _mean_float(values: Iterable[float]) -> float:
    materialized = list(values)

    if not materialized:
        return 0.0

    return sum(materialized) / len(materialized)


def main() -> None:
    print(
        f"[bold cyan]Loading evaluation cases:[/bold cyan] "
        f"{RAG_EVALUATION_FILE}"
    )

    cases = load_evaluation_cases(
        RAG_EVALUATION_FILE
    )

    print(f"Cases loaded: {len(cases)}")
    print("[yellow]Loading RAG service...[/yellow]")

    rag_service = build_rag_service()

    results: list[EvaluationResult] = []

    for index, case in enumerate(cases, start=1):
        print(
            f"\n[cyan]Evaluating {index}/{len(cases)}:[/cyan] "
            f"{case.question_id}"
        )

        result = evaluate_case(
            case=case,
            rag_service=rag_service,
        )

        results.append(result)

        status = (
            "[green]PASS[/green]"
            if result.answer_decision_correct
            else "[red]FAIL[/red]"
        )

        source_hit = (
            "N/A"
            if result.source_hit_at_k is None
            else str(result.source_hit_at_k)
        )

        print(
            f"{status} | "
            f"abstained={result.abstained} | "
            f"source_hit={source_hit} | "
            f"reranker={result.best_reranker_score}"
        )

    write_results(
        results=results,
        path=RAG_EVALUATION_RESULTS_FILE,
    )

    summary = summarize_results(results)

    print("\n[bold green]Evaluation completed[/bold green]")
    print(summary.model_dump_json(indent=2))
    print(
        f"\nDetailed results: "
        f"{RAG_EVALUATION_RESULTS_FILE}"
    )


if __name__ == "__main__":
    main()