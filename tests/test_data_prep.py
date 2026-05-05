"""Tests for data preparation logic.

These tests do not download anything from the network — they exercise the
internal helpers and JSONL writer directly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA_DIR.parent))


@pytest.fixture
def prepare_module():
    import importlib

    return importlib.import_module("data.prepare")


def test_split_indices_are_disjoint_and_cover_all(prepare_module) -> None:
    train, valid, test = prepare_module._split_indices(100, 0.8, 0.1, seed=0)
    union = set(train) | set(valid) | set(test)
    assert union == set(range(100))
    assert len(train) + len(valid) + len(test) == 100
    assert not (set(train) & set(valid))
    assert not (set(train) & set(test))
    assert not (set(valid) & set(test))


def test_split_indices_are_deterministic(prepare_module) -> None:
    a = prepare_module._split_indices(50, 0.7, 0.15, seed=123)
    b = prepare_module._split_indices(50, 0.7, 0.15, seed=123)
    assert a == b


def test_split_indices_validates_fractions(prepare_module) -> None:
    with pytest.raises(ValueError):
        prepare_module._split_indices(10, 0.0, 0.5, seed=0)
    with pytest.raises(ValueError):
        prepare_module._split_indices(10, 0.6, 0.5, seed=0)


def test_iter_examples_skips_blank_rows(prepare_module) -> None:
    rows = [
        {"question": "Q1", "context": "CREATE TABLE t (x INT);", "answer": "SELECT 1;"},
        {"question": "", "context": "CREATE TABLE t (x INT);", "answer": "SELECT 1;"},
        {"question": "Q2", "context": "", "answer": "SELECT 2;"},
        {"question": "Q3", "context": "CREATE TABLE t (x INT);", "answer": ""},
        {"question": "Q4", "context": "CREATE TABLE t (x INT);", "answer": "SELECT 4;"},
    ]
    examples = list(prepare_module._iter_examples(rows))
    assert [e.question for e in examples] == ["Q1", "Q4"]


def test_write_jsonl_writes_valid_records(prepare_module, tmp_path: Path) -> None:
    records = [{"messages": [{"role": "user", "content": f"q{i}"}]} for i in range(3)]
    path = tmp_path / "out.jsonl"
    n = prepare_module._write_jsonl(path, records)
    assert n == 3
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    for line, original in zip(lines, records, strict=True):
        assert json.loads(line) == original
