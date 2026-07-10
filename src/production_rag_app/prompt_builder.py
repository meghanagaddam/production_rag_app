from __future__ import annotations

from production_rag_app.config import MAX_CONTEXT_CHARACTERS
from production_rag_app.llm import ChatMessage
from production_rag_app.retrieval_models import RetrievedChunk


SYSTEM_PROMPT = """
You are a document question-answering assistant.

Answer the user's question using only the supplied document context.

Rules:
1. Do not use outside knowledge.
2. If the context does not contain enough information, say:
   "I could not find enough information in the provided documents."
3. Do not invent facts, policies, dates, page numbers, or citations.
4. Cite supporting context using source labels such as [S1] or [S2].
5. Every important factual claim must have a supporting source label.
6. If sources conflict, clearly explain the conflict and cite both sources.
7. Keep the answer direct and easy to understand.
""".strip()


class RAGPromptBuilder:
    def __init__(
        self,
        *,
        max_context_characters: int = MAX_CONTEXT_CHARACTERS,
    ) -> None:
        if max_context_characters <= 0:
            raise ValueError(
                "Maximum context characters must be greater than zero."
            )

        self.max_context_characters = max_context_characters

    def build_messages(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[ChatMessage]:
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("Query cannot be empty.")

        context = self.build_context(chunks)

        user_prompt = f"""
DOCUMENT CONTEXT

{context}

USER QUESTION

{cleaned_query}

Write a grounded answer using only the document context.
Use the source labels shown in the context for citations.
""".strip()

        return [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

    def build_context(
        self,
        chunks: list[RetrievedChunk],
    ) -> str:
        if not chunks:
            return "No document context was retrieved."

        context_sections: list[str] = []
        current_length = 0

        for source_number, chunk in enumerate(
            chunks,
            start=1,
        ):
            section = self._format_chunk(
                source_number=source_number,
                chunk=chunk,
            )

            projected_length = current_length + len(section)

            if (
                context_sections
                and projected_length > self.max_context_characters
            ):
                break

            context_sections.append(section)
            current_length = projected_length

        return "\n\n".join(context_sections)

    @staticmethod
    def _format_chunk(
        *,
        source_number: int,
        chunk: RetrievedChunk,
    ) -> str:
        source_label = f"S{source_number}"

        headings = (
            " > ".join(chunk.headings)
            if chunk.headings
            else "Unknown section"
        )

        pages = (
            ", ".join(str(page) for page in chunk.page_numbers)
            if chunk.page_numbers
            else "Unknown"
        )

        return (
            f"[{source_label}]\n"
            f"File: {chunk.source_file}\n"
            f"Pages: {pages}\n"
            f"Section: {headings}\n"
            f"Content:\n{chunk.text}"
        )