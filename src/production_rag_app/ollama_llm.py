from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ollama import Client

from production_rag_app.config import (
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    OLLAMA_HOST,
)
from production_rag_app.generation_models import (
    GenerationMetrics,
    LLMResponse,
)
from production_rag_app.llm import ChatMessage, LLM


NANOSECONDS_PER_SECOND = 1_000_000_000


class OllamaLLM(LLM):
    def __init__(
        self,
        *,
        model_name: str = LLM_MODEL_NAME,
        host: str = OLLAMA_HOST,
        temperature: float = LLM_TEMPERATURE,
        max_output_tokens: int = LLM_MAX_OUTPUT_TOKENS,
        client: Client | None = None,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

        self.client = client or Client(host=host)

    def generate(
        self,
        messages: Sequence[ChatMessage],
    ) -> LLMResponse:
        if not messages:
            raise ValueError("At least one chat message is required.")

        response = self.client.chat(
            model=self.model_name,
            messages=list(messages),
            stream=False,
            think=False,
            options={
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens,
            },
        )

        content = response.message.content.strip()

        if not content:
            raise RuntimeError(
                f"Model {self.model_name} returned an empty response."
            )

        metrics = self._extract_metrics(response)

        return LLMResponse(
            content=content,
            metrics=metrics,
        )

    def _extract_metrics(
        self,
        response: Any,
    ) -> GenerationMetrics:
        total_duration = self._optional_int(
            getattr(response, "total_duration", None)
        )
        load_duration = self._optional_int(
            getattr(response, "load_duration", None)
        )
        prompt_eval_duration = self._optional_int(
            getattr(response, "prompt_eval_duration", None)
        )
        eval_duration = self._optional_int(
            getattr(response, "eval_duration", None)
        )

        input_tokens = self._optional_int(
            getattr(response, "prompt_eval_count", None)
        )
        output_tokens = self._optional_int(
            getattr(response, "eval_count", None)
        )

        tokens_per_second: float | None = None

        if (
            output_tokens is not None
            and eval_duration is not None
            and eval_duration > 0
        ):
            tokens_per_second = (
                output_tokens
                / self._nanoseconds_to_seconds(eval_duration)
            )

        return GenerationMetrics(
            model=self.model_name,
            total_duration_seconds=self._convert_duration(
                total_duration
            ),
            load_duration_seconds=self._convert_duration(
                load_duration
            ),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            prompt_eval_duration_seconds=self._convert_duration(
                prompt_eval_duration
            ),
            generation_duration_seconds=self._convert_duration(
                eval_duration
            ),
            output_tokens_per_second=tokens_per_second,
        )

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if value is None:
            return None

        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _nanoseconds_to_seconds(value: int) -> float:
        return value / NANOSECONDS_PER_SECOND

    @classmethod
    def _convert_duration(
        cls,
        value: int | None,
    ) -> float | None:
        if value is None:
            return None

        return cls._nanoseconds_to_seconds(value)