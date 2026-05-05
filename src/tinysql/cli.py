"""`tinysql` command-line interface (typer)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table

from .eval import evaluate, load_test_split, write_report

app = typer.Typer(
    help="Fine-tune and serve a tiny Text-to-SQL model on Apple Silicon.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def query(
    schema: str = typer.Option(..., "--schema", "-s", help="CREATE TABLE statement(s)."),
    question: str = typer.Option(..., "--question", "-q", help="Natural-language question."),
    adapter: Path = typer.Option(
        Path("adapters/tinysql"), "--adapter", "-a", help="Path to LoRA adapter."
    ),
    model: str = typer.Option(
        "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit",
        "--model",
        "-m",
        help="Base model ID (HuggingFace).",
    ),
) -> None:
    """Generate a SQL query for a single (schema, question) pair."""
    from .infer import quick_query  # lazy: pulls in MLX

    sql = quick_query(
        schema=schema,
        question=question,
        model_id=model,
        adapter_path=str(adapter) if adapter.exists() else None,
    )
    console.print(Syntax(sql, "sql", theme="monokai", word_wrap=True))


@app.command()
def eval(
    test_file: Path = typer.Option(
        Path("data/processed/test.jsonl"), "--test-file", "-t"
    ),
    adapter: Path = typer.Option(Path("adapters/tinysql"), "--adapter", "-a"),
    model: str = typer.Option(
        "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit", "--model", "-m"
    ),
    n: int = typer.Option(500, "--n", help="Number of examples to score."),
    judge: bool = typer.Option(
        False, "--judge/--no-judge", help="Enable Ollama LLM-as-judge metric."
    ),
    judge_model: str = typer.Option("qwen2.5:14b", "--judge-model"),
    out: Path = typer.Option(Path("results/eval.json"), "--out", "-o"),
) -> None:
    """Run the three-mode evaluation harness against a held-out test split."""
    from .infer import quick_query  # lazy

    if not test_file.exists():
        raise typer.BadParameter(
            f"Test file {test_file} not found. Run `make data` first."
        )

    examples = load_test_split(test_file, n=n)
    console.print(f"Loaded [bold]{len(examples)}[/bold] examples from {test_file}")

    def predict(schema: str, question: str) -> str:
        return quick_query(
            schema=schema,
            question=question,
            model_id=model,
            adapter_path=str(adapter) if adapter.exists() else None,
        )

    report = evaluate(examples, predict, judge=judge, judge_model=judge_model)
    write_report(report, out)

    table = Table(title="tinysql eval", show_header=True, header_style="bold")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("examples", str(report.n))
    table.add_row("exact match", f"{report.exact_match:.1%}")
    table.add_row("normalized match", f"{report.normalized_match:.1%}")
    if report.judge_mean is not None:
        table.add_row(
            f"LLM-judge ({report.judge_n} scored)",
            f"{report.judge_mean:.2f} / 5",
        )
    else:
        table.add_row("LLM-judge", "skipped")
    console.print(table)
    console.print(f"\nFull report → [cyan]{out}[/cyan]")


@app.command()
def data(
    out_dir: Path = typer.Option(Path("data/processed"), "--out-dir", "-o"),
    limit: int = typer.Option(None, "--limit", "-l"),
) -> None:
    """Download and format the training corpus."""
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from data.prepare import prepare

    counts = prepare(out_dir=out_dir, limit=limit)
    console.print_json(json.dumps(counts))


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Launch the FastAPI inference server."""
    import uvicorn

    uvicorn.run("tinysql.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
