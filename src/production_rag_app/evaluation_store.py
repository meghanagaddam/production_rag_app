from __future__ import annotations

import json
from pathlib import Path

from production_rag_app.evaluation_models import EvaluationCase


def load_evaluation_cases(
    path: Path,
) -> list[EvaluationCase]:
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {path}"
        )

    cases: list[EvaluationCase] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            cleaned_line = line.strip()

            if not cleaned_line:
                continue

            try:
                raw_case = json.loads(cleaned_line)
                case = EvaluationCase.model_validate(raw_case)
                cases.append(case)

            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid evaluation case at line "
                    f"{line_number}: {exc}"
                ) from exc

    return cases