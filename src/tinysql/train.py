"""Thin wrapper around ``mlx_lm.lora`` for training tinysql.

We invoke the official MLX-LM CLI as a subprocess rather than its Python API
so the training loop stays pinned to the MLX team's tested code path.

Run with ``python -m tinysql.train`` (or ``make train``).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_CONFIG = Path("configs/lora.yaml")


def _ensure_data_present(data_dir: Path) -> None:
    required = ["train.jsonl", "valid.jsonl"]
    missing = [name for name in required if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required dataset files in {data_dir}: {missing}. "
            "Run `make data` (or `python -m data.prepare`) first."
        )


def _ensure_mlx_lm_available() -> None:
    if shutil.which("python") is None and shutil.which(sys.executable) is None:
        raise RuntimeError("Could not locate a Python interpreter to invoke mlx_lm.")
    try:
        import mlx_lm  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "mlx-lm is not installed. Install with `pip install -e '.[mlx]'` "
            "(Apple Silicon only)."
        ) from exc


def train(config_path: Path = DEFAULT_CONFIG, *, data_dir: Path | None = None) -> int:
    """Run LoRA training. Returns the subprocess exit code."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    if data_dir is not None:
        _ensure_data_present(data_dir)
    else:
        _ensure_data_present(Path("data/processed"))

    _ensure_mlx_lm_available()

    cmd = [sys.executable, "-m", "mlx_lm.lora", "-c", str(config_path)]
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    rc = train(args.config, data_dir=args.data_dir)
    sys.exit(rc)


if __name__ == "__main__":
    main()
