"""Tests for the evaluation harness.

The judge_with_ollama function is exercised against a fake httpx transport
so we never touch a real Ollama server.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from tinysql.eval import (
    EvalReport,
    _parse_judge_score,
    _split_user_message,
    evaluate,
    exact_match,
    judge_with_ollama,
    load_test_split,
    normalized_match,
    write_report,
)
from tinysql.prompts import Example, to_chat_record

# ---------------------------------------------------------------------------
# Metric tests
# ---------------------------------------------------------------------------


def test_exact_match_ignores_trailing_semicolon_and_whitespace() -> None:
    assert exact_match("SELECT 1", "SELECT 1;")
    assert exact_match("  SELECT 1;  ", "SELECT 1")
    assert not exact_match("SELECT 1", "SELECT 2")


def test_normalized_match_ignores_cosmetic_differences() -> None:
    assert normalized_match("SELECT  *  FROM   t", "SELECT * FROM t;")
    assert normalized_match("select a , b from t", "SELECT a, b FROM t")


def test_normalized_match_distinguishes_meaningfully_different_queries() -> None:
    assert not normalized_match("SELECT a FROM t", "SELECT b FROM t")


def test_normalized_match_returns_false_on_unparseable_prediction() -> None:
    assert not normalized_match("not sql at all !!!", "SELECT 1;")


# ---------------------------------------------------------------------------
# Judge parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ('{"score": 5, "reason": "identical"}', 5),
        ('{"score": "3", "reason": "ok"}', 3),
        ('{"score": 7}', None),
        ('{"reason": "no score"}', None),
        ("not json", None),
    ],
)
def test_parse_judge_score(payload: str, expected: int | None) -> None:
    assert _parse_judge_score(payload) == expected


def test_judge_with_ollama_calls_chat_endpoint() -> None:
    seen: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"message": {"content": '{"score": 4, "reason": "close"}'}},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        score = judge_with_ollama(
            "How many?",
            "SELECT COUNT(*) FROM t",
            "SELECT count(*) FROM t",
            client=client,
        )
    assert score == 4
    assert seen["url"].endswith("/api/chat")
    assert seen["body"]["model"] == "qwen2.5:14b"
    assert seen["body"]["messages"][0]["role"] == "system"
    assert seen["body"]["messages"][1]["role"] == "user"


def test_judge_with_ollama_returns_none_on_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        assert (
            judge_with_ollama(
                "q?", "SELECT 1", "SELECT 1", client=client
            )
            is None
        )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def test_evaluate_aggregates_metrics() -> None:
    examples = [
        ("CREATE TABLE t (x INT);", "Q1", "SELECT * FROM t"),
        ("CREATE TABLE t (x INT);", "Q2", "SELECT x FROM t"),
        ("CREATE TABLE t (x INT);", "Q3", "SELECT COUNT(*) FROM t"),
    ]
    predictions = {
        "Q1": "SELECT * FROM t;",  # exact (post-strip) + normalized
        "Q2": "select  x  from  t",  # normalized only
        "Q3": "SELECT 1 FROM t",  # neither
    }

    def predict(_schema: str, question: str) -> str:
        return predictions[question]

    report = evaluate(examples, predict, judge=False)
    assert report.n == 3
    assert report.exact_match == pytest.approx(1 / 3)
    assert report.normalized_match == pytest.approx(2 / 3)
    assert report.judge_mean is None
    assert report.judge_n == 0


def test_evaluate_records_per_example_results() -> None:
    examples = [("CREATE TABLE t (x INT);", "Q", "SELECT 1")]
    report = evaluate(examples, lambda _s, _q: "SELECT 1", judge=False)
    assert len(report.examples) == 1
    assert report.examples[0].pred == "SELECT 1"
    assert report.examples[0].exact is True


def test_split_user_message_inverse_of_user_message() -> None:
    schema = "CREATE TABLE t (x INT);"
    question = "How many rows are there?"
    record = to_chat_record(Example(schema=schema, question=question, sql="SELECT COUNT(*) FROM t"))
    user = next(m["content"] for m in record["messages"] if m["role"] == "user")
    rec_schema, rec_question = _split_user_message(user)
    assert rec_schema == schema
    assert rec_question == question


def test_load_test_split_reads_jsonl(tmp_path: Path) -> None:
    rec1 = to_chat_record(
        Example(schema="CREATE TABLE a (x INT);", question="Q1?", sql="SELECT 1")
    )
    rec2 = to_chat_record(
        Example(schema="CREATE TABLE b (y INT);", question="Q2?", sql="SELECT 2")
    )
    path = tmp_path / "test.jsonl"
    path.write_text(
        json.dumps(rec1, ensure_ascii=False) + "\n" + json.dumps(rec2, ensure_ascii=False) + "\n"
    )

    examples = load_test_split(path)
    assert len(examples) == 2
    assert examples[0] == ("CREATE TABLE a (x INT);", "Q1?", "SELECT 1")
    assert examples[1] == ("CREATE TABLE b (y INT);", "Q2?", "SELECT 2")


def test_load_test_split_respects_n(tmp_path: Path) -> None:
    rec = to_chat_record(Example(schema="t", question="Q?", sql="SELECT 1"))
    path = tmp_path / "test.jsonl"
    path.write_text((json.dumps(rec, ensure_ascii=False) + "\n") * 5)
    assert len(load_test_split(path, n=2)) == 2


def test_write_report_round_trip(tmp_path: Path) -> None:
    examples = [("CREATE TABLE t (x INT);", "Q?", "SELECT 1")]
    report = evaluate(examples, lambda _s, _q: "SELECT 1", judge=False)
    out = tmp_path / "eval.json"
    write_report(report, out)
    payload = json.loads(out.read_text())
    assert payload["summary"]["n"] == 1
    assert payload["summary"]["exact_match"] == 1.0
    assert isinstance(payload["examples"], list) and len(payload["examples"]) == 1


def test_eval_report_summary_excludes_examples() -> None:
    report = EvalReport(
        n=1, exact_match=1.0, normalized_match=1.0, judge_mean=None, judge_n=0
    )
    assert "examples" not in report.to_summary_dict()
