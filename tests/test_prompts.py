"""Tests for prompt construction."""

from __future__ import annotations

import pytest

from tinysql.prompts import (
    SYSTEM_PROMPT,
    Example,
    to_chat_messages,
    to_chat_record,
    user_message,
)


def test_user_message_renders_schema_and_question() -> None:
    msg = user_message("CREATE TABLE t (x INT);", "How many rows?")
    assert "Schema:\nCREATE TABLE t (x INT);" in msg
    assert "Question: How many rows?" in msg
    assert msg.endswith("SQL:")


def test_user_message_strips_input_whitespace() -> None:
    msg = user_message("  CREATE TABLE t (x INT);  ", "  Q?  ")
    assert "Schema:\nCREATE TABLE t (x INT);" in msg
    assert "Question: Q?" in msg


def test_to_chat_messages_includes_answer_for_training() -> None:
    ex = Example(schema="CREATE TABLE t (x INT);", question="How many?", sql="SELECT COUNT(*) FROM t;")
    messages = to_chat_messages(ex, include_answer=True)
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[2]["content"] == "SELECT COUNT(*) FROM t"


def test_to_chat_messages_excludes_answer_for_inference() -> None:
    ex = Example(schema="CREATE TABLE t (x INT);", question="How many?")
    messages = to_chat_messages(ex, include_answer=False)
    assert [m["role"] for m in messages] == ["system", "user"]


def test_to_chat_messages_requires_answer_when_requested() -> None:
    ex = Example(schema="CREATE TABLE t (x INT);", question="How many?")
    with pytest.raises(ValueError):
        to_chat_messages(ex, include_answer=True)


def test_to_chat_record_shape_is_mlx_lm_compatible() -> None:
    ex = Example(schema="CREATE TABLE t (x INT);", question="How many?", sql="SELECT 1;")
    record = to_chat_record(ex)
    assert set(record.keys()) == {"messages"}
    assert isinstance(record["messages"], list)
    assert all("role" in m and "content" in m for m in record["messages"])
