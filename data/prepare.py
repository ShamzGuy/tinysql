"""Download and format the training corpus into MLX-LM chat JSONL.

Reads `b-mc2/sql-create-context` from the HuggingFace Hub (78,577 rows of
`(question, context, answer)`) and writes three JSONL files compatible with
``mlx_lm.lora`` in chat mode:

    data/processed/train.jsonl     (default 90%)
    data/processed/valid.jsonl     (default  5%)
    data/processed/test.jsonl      (default  5%)

Each line is a single JSON object of the form::

    {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}

Run with ``python -m data.prepare`` or ``make data``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable
from pathlib import Path

from tinysql.prompts import Example, to_chat_record

DATASET_NAME = "b-mc2/sql-create-context"
DEFAULT_OUT = Path("data/processed")


def _iter_examples(rows: Iterable[dict]) -> Iterable[Example]:
    for row in rows:
        schema = (row.get("context") or "").strip()
        question = (row.get("question") or "").strip()
        sql = (row.get("answer") or "").strip()
        if not (schema and question and sql):
            continue
        yield Example(schema=schema, question=question, sql=sql)


def _split_indices(
    n: int, train: float, valid: float, seed: int
) -> tuple[list[int], list[int], list[int]]:
    """Deterministic train/valid/test index split."""
    if not 0 < train < 1 or not 0 <= valid < 1 or train + valid >= 1:
        raise ValueError("train and valid must be in (0,1) with train+valid<1")
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_train = int(n * train)
    n_valid = int(n * valid)
    return (
        indices[:n_train],
        indices[n_train : n_train + n_valid],
        indices[n_train + n_valid :],
    )


def _write_jsonl(path: Path, records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False))
            f.write("\n")
            count += 1
    return count


def prepare(
    out_dir: Path = DEFAULT_OUT,
    *,
    train_frac: float = 0.90,
    valid_frac: float = 0.05,
    seed: int = 42,
    limit: int | None = None,
) -> dict[str, int]:
    """Download, format, and split the dataset.

    Returns a dict ``{"train": n, "valid": n, "test": n}``.
    """
    from datasets import load_dataset  # heavy import; defer

    ds = load_dataset(DATASET_NAME, split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    examples = list(_iter_examples(ds))
    train_idx, valid_idx, test_idx = _split_indices(
        len(examples), train_frac, valid_frac, seed
    )

    counts = {
        "train": _write_jsonl(
            out_dir / "train.jsonl", (to_chat_record(examples[i]) for i in train_idx)
        ),
        "valid": _write_jsonl(
            out_dir / "valid.jsonl", (to_chat_record(examples[i]) for i in valid_idx)
        ),
        "test": _write_jsonl(
            out_dir / "test.jsonl", (to_chat_record(examples[i]) for i in test_idx)
        ),
    }
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-frac", type=float, default=0.90)
    parser.add_argument("--valid-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of source rows (useful for smoke tests).",
    )
    args = parser.parse_args()

    counts = prepare(
        out_dir=args.out_dir,
        train_frac=args.train_frac,
        valid_frac=args.valid_frac,
        seed=args.seed,
        limit=args.limit,
    )

    total = sum(counts.values())
    print(f"Wrote {total:,} examples to {args.out_dir}/")
    for split, n in counts.items():
        print(f"  {split:5s} {n:>7,}")


if __name__ == "__main__":
    main()
