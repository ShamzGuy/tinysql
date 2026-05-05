"""Prompt construction for tinysql.

A single source of truth for how we render `(schema, question)` pairs into
chat messages. Keeping this here means training data prep, inference, and
eval all use byte-identical prompts.
"""

from __future__ import annotations

from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You are tinysql, a precise text-to-SQL assistant. "
    "Given a database schema (as CREATE TABLE statements) and a natural-language "
    "question, output a single valid SQL query that answers the question. "
    "Output ONLY the SQL — no commentary, no markdown fences, no trailing semicolon."
)


@dataclass(frozen=True)
class Example:
    """One training/eval example."""

    schema: str
    question: str
    sql: str = ""


def user_message(schema: str, question: str) -> str:
    """Render the user-turn content shown to the model."""
    schema = schema.strip()
    question = question.strip()
    return f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"


def to_chat_messages(example: Example, *, include_answer: bool) -> list[dict[str, str]]:
    """Convert an :class:`Example` to the chat-format MLX-LM expects.

    ``include_answer=True`` is used for training data; ``False`` for inference
    (the model generates the assistant turn).
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message(example.schema, example.question)},
    ]
    if include_answer:
        if not example.sql:
            raise ValueError("include_answer=True requires example.sql to be set")
        messages.append({"role": "assistant", "content": example.sql.strip().rstrip(";")})
    return messages


def to_chat_record(example: Example) -> dict[str, list[dict[str, str]]]:
    """Build the JSONL record consumed by ``mlx_lm.lora`` in chat mode."""
    return {"messages": to_chat_messages(example, include_answer=True)}
