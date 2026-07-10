from __future__ import annotations

from pydantic import BaseModel, Field


class EvaluationCase(BaseModel):
    question_id: str
    question: str

    should_answer: bool

    expected_source_files: list[str] = Field(
        default_factory=list
    )

    relevant_keywords: list[str] = Field(
        default_factory=list
    )


class EvaluationResult(BaseModel):
    question_id: str
    question: str

    should_answer: bool
    abstained: bool

    answer_decision_correct: bool

    expected_source_files: list[str]
    retrieved_source_files: list[str]

    source_hit_at_k: bool | None = None
    reciprocal_rank: float

    best_retrieval_score: float | None = None
    best_reranker_score: float | None = None

    answer_contains_expected_keyword: bool | None = None

    answer: str
    relevance_reason: str | None = None


class EvaluationSummary(BaseModel):
    total_cases: int

    answer_decision_accuracy: float

    answerable_cases: int
    unanswerable_cases: int

    answerable_recall: float
    abstention_accuracy: float

    source_hit_rate_at_k: float
    mean_reciprocal_rank: float

    keyword_match_rate: float | None = None