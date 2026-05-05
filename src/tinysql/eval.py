"""Three-mode evaluation harness for tinysql.

For each held-out example, the model is asked to generate a SQL query. We
score the prediction with three orthogonal metrics:

1. **Exact match** — string identity after trivial normalization.
2. **Normalized match** — both queries parsed by :mod:`sqlglot` into a
   canonical form and compared. Forgiving of cosmetic differences.
3. **LLM-as-judge** — a larger local model (default ``qwen2.5:14b`` via
   Ollama) is asked to rate semantic equivalence on a 1–5 scale. Skipped
   if Ollama is not reachable.

The harness is fully decoupled from MLX: pass any callable
``predict(schema, question) -> str`` to :func:`evaluate`, so the eval logic
can be exercised in unit tests without loading a model.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import sqlglot

PredictFn = Callable[[str, str], str]


# ---------------------------------------------------------------------------
# Metric implementations
# ---------------------------------------------------------------------------


def _strip(sql: str) -> str:
    return sql.strip().rstrip(";").strip()


def exact_match(pred: str, gold: str) -> bool:
    return _strip(pred) == _strip(gold)


def normalized_match(pred: str, gold: str, *, dialect: str = "sqlite") -> bool:
    """Compare two SQL strings after AST canonicalization via sqlglot.

    Returns False (rather than raising) when either query fails to parse —
    a parse failure on the prediction is treated as "not matching".
    """
    try:
        pred_ast = sqlglot.parse_one(_strip(pred), read=dialect)
        gold_ast = sqlglot.parse_one(_strip(gold), read=dialect)
    except sqlglot.errors.ParseError:
        return False
    if pred_ast is None or gold_ast is None:
        return False
    return pred_ast.sql(dialect=dialect, normalize=True) == gold_ast.sql(
        dialect=dialect, normalize=True
    )


# ---------------------------------------------------------------------------
# LLM-as-judge (Ollama)
# ---------------------------------------------------------------------------


JUDGE_SYSTEM = (
    "You are a strict but fair SQL grader. Given a natural-language question, "
    "a gold SQL answer, and a candidate SQL answer, rate how semantically "
    "equivalent the candidate is to the gold answer on a 1-5 scale, where:\n"
    "  5 = semantically identical (any DB would return identical results)\n"
    "  4 = nearly identical, trivial cosmetic differences only\n"
    "  3 = answers a closely related question but differs in a meaningful way\n"
    "  2 = partially correct but materially wrong\n"
    "  1 = unrelated, malformed, or completely wrong\n"
    'Reply ONLY with a JSON object: {"score": <int 1-5>, "reason": "<one sentence>"}.'
)


def judge_with_ollama(
    question: str,
    gold: str,
    pred: str,
    *,
    model: str = "qwen2.5:14b",
    base_url: str = "http://localhost:11434",
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> int | None:
    """Ask an Ollama-hosted model to rate the prediction. Returns 1–5 or None."""
    user = (
        f"Question:\n{question}\n\n"
        f"Gold SQL:\n{gold}\n\n"
        f"Candidate SQL:\n{pred}\n"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0},
    }

    owns_client = client is None
    client = client or httpx.Client(timeout=timeout)
    try:
        response = client.post(f"{base_url}/api/chat", json=payload)
        response.raise_for_status()
        body = response.json()
        content = body.get("message", {}).get("content", "")
        return _parse_judge_score(content)
    except (httpx.HTTPError, ValueError):
        return None
    finally:
        if owns_client:
            client.close()


def _parse_judge_score(content: str) -> int | None:
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        return None
    score = obj.get("score")
    if not isinstance(score, int):
        try:
            score = int(score)
        except (TypeError, ValueError):
            return None
    if 1 <= score <= 5:
        return score
    return None


# ---------------------------------------------------------------------------
# Eval driver
# ---------------------------------------------------------------------------


@dataclass
class PerExampleResult:
    schema: str
    question: str
    gold: str
    pred: str
    exact: bool
    normalized: bool
    judge: int | None = None


@dataclass
class EvalReport:
    n: int
    exact_match: float
    normalized_match: float
    judge_mean: float | None
    judge_n: int
    examples: list[PerExampleResult] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("examples")
        return d


def load_test_split(
    path: Path, *, n: int | None = None
) -> list[tuple[str, str, str]]:
    """Load test JSONL (chat format) and return ``[(schema, question, gold), ...]``.

    Schema and question are recovered by parsing the user-turn content,
    which we control via :func:`tinysql.prompts.user_message`.
    """
    examples: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record.get("messages", [])
            user = next(
                (m["content"] for m in messages if m.get("role") == "user"), None
            )
            assistant = next(
                (m["content"] for m in messages if m.get("role") == "assistant"),
                None,
            )
            if not user or not assistant:
                continue
            schema, question = _split_user_message(user)
            examples.append((schema, question, assistant))
            if n is not None and len(examples) >= n:
                break
    return examples


def _split_user_message(user: str) -> tuple[str, str]:
    """Inverse of :func:`tinysql.prompts.user_message`."""
    schema_marker = "Schema:\n"
    question_marker = "\n\nQuestion: "
    sql_marker = "\n\nSQL:"
    body = user[len(schema_marker) :] if user.startswith(schema_marker) else user
    qpos = body.find(question_marker)
    if qpos == -1:
        return body.strip(), ""
    schema = body[:qpos]
    rest = body[qpos + len(question_marker) :]
    spos = rest.find(sql_marker)
    question = rest if spos == -1 else rest[:spos]
    return schema.strip(), question.strip()


def evaluate(
    test_examples: list[tuple[str, str, str]],
    predict: PredictFn,
    *,
    judge: bool = False,
    judge_model: str = "qwen2.5:14b",
    ollama_base_url: str = "http://localhost:11434",
) -> EvalReport:
    """Score ``predict`` over ``test_examples``.

    ``predict`` is any callable taking ``(schema, question)`` and returning a
    SQL string. Decoupling the scoring loop from inference lets us unit-test
    the harness without loading a model.
    """
    results: list[PerExampleResult] = []
    judge_scores: list[int] = []

    judge_client: httpx.Client | None = None
    if judge:
        judge_client = httpx.Client(timeout=30.0)

    try:
        for schema, question, gold in test_examples:
            pred = predict(schema, question)
            ex = exact_match(pred, gold)
            nm = normalized_match(pred, gold)
            score: int | None = None
            if judge and judge_client is not None:
                score = judge_with_ollama(
                    question,
                    gold,
                    pred,
                    model=judge_model,
                    base_url=ollama_base_url,
                    client=judge_client,
                )
                if score is not None:
                    judge_scores.append(score)
            results.append(
                PerExampleResult(
                    schema=schema,
                    question=question,
                    gold=gold,
                    pred=pred,
                    exact=ex,
                    normalized=nm,
                    judge=score,
                )
            )
    finally:
        if judge_client is not None:
            judge_client.close()

    n = len(results)
    return EvalReport(
        n=n,
        exact_match=(sum(r.exact for r in results) / n) if n else 0.0,
        normalized_match=(sum(r.normalized for r in results) / n) if n else 0.0,
        judge_mean=(sum(judge_scores) / len(judge_scores)) if judge_scores else None,
        judge_n=len(judge_scores),
        examples=results,
    )


def write_report(report: EvalReport, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": report.to_summary_dict(),
        "examples": [asdict(r) for r in report.examples],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
