"""Inference: load a base model + LoRA adapter and generate SQL.

All MLX imports are lazy so the rest of the package (tests, eval logic,
prompt construction) keeps working on Linux CI runners where mlx-lm cannot
be installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .prompts import Example, to_chat_messages

DEFAULT_MODEL = "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit"
DEFAULT_ADAPTER: Path | None = Path("adapters/tinysql")


@dataclass
class Generator:
    """Lazy wrapper around an MLX-LM model + tokenizer.

    Construction is cheap; the underlying model is loaded on first call to
    :meth:`generate`.
    """

    model_id: str = DEFAULT_MODEL
    adapter_path: Path | None = DEFAULT_ADAPTER
    max_tokens: int = 256
    temperature: float = 0.0

    _model: Any = None
    _tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise ImportError(
                "mlx-lm is not installed. Install with `pip install -e '.[mlx]'`."
            ) from exc

        adapter = (
            str(self.adapter_path)
            if self.adapter_path and Path(self.adapter_path).exists()
            else None
        )
        self._model, self._tokenizer = load(self.model_id, adapter_path=adapter)

    def generate(self, schema: str, question: str) -> str:
        """Generate a SQL query for the given schema and question."""
        self._ensure_loaded()
        from mlx_lm import generate

        messages = to_chat_messages(
            Example(schema=schema, question=question), include_answer=False
        )
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        sampler_kwargs: dict[str, Any] = {"temp": self.temperature}
        text = generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=self.max_tokens,
            verbose=False,
            **sampler_kwargs,
        )
        return _postprocess(text)


def _postprocess(text: str) -> str:
    """Strip markdown fences, leading 'SQL:' labels, and trailing semicolons."""
    out = text.strip()
    if out.startswith("```"):
        out = out.strip("`")
        # Remove an optional leading language tag like 'sql\n'
        first_newline = out.find("\n")
        if first_newline != -1:
            first_line = out[:first_newline].strip().lower()
            if first_line in {"sql", "sqlite", "mysql", "postgres", "postgresql"}:
                out = out[first_newline + 1 :]
        out = out.strip("`").strip()
    for prefix in ("SQL:", "sql:"):
        if out.startswith(prefix):
            out = out[len(prefix) :].strip()
    return out.rstrip(";").strip()


@lru_cache(maxsize=4)
def _cached_generator(model_id: str, adapter_path: str | None) -> Generator:
    return Generator(
        model_id=model_id,
        adapter_path=Path(adapter_path) if adapter_path else None,
    )


def quick_query(
    schema: str,
    question: str,
    *,
    model_id: str = DEFAULT_MODEL,
    adapter_path: str | None = "adapters/tinysql",
) -> str:
    """One-shot convenience function used by the CLI and server."""
    gen = _cached_generator(model_id, adapter_path)
    return gen.generate(schema, question)
