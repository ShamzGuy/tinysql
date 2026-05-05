# tinysql

> Fine-tune a 1.5B parameter LLM into a Text-to-SQL specialist on your laptop.
> Apple Silicon native via [MLX-LM](https://github.com/ml-explore/mlx-examples). End-to-end: data → LoRA SFT → eval → serve.

`tinysql` takes a pretrained code model (`Qwen2.5-Coder-1.5B-Instruct`) and teaches it to translate natural-language questions into SQL queries against an arbitrary schema. The whole pipeline — dataset prep, parameter-efficient fine-tuning (LoRA), three-mode evaluation, and a FastAPI / Streamlit serving layer — runs locally on a single M-series Mac in under an hour.

It exists as a portfolio piece: the goal is to demonstrate a complete, reproducible fine-tuning workflow without paid API keys, GPU rental, or hand-waving.

---

## Why this is interesting

| | |
|---|---|
| **Base model** | [`mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit) — 1.5B params, 4-bit quantized, fits comfortably on an 8GB Mac. |
| **Fine-tuning** | LoRA (rank 16) via MLX-LM. ~5M trainable parameters, ~30 min on an M2 Pro. |
| **Dataset** | [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) — 78,577 `(question, schema, sql)` triples curated from Spider + WikiSQL. |
| **Evaluation** | Three orthogonal metrics: exact match, normalized SQL match (via [`sqlglot`](https://github.com/tobymao/sqlglot) AST canonicalisation), and LLM-as-judge using a larger local Ollama model as the grader. |
| **Serving** | FastAPI `/sql` endpoint, a Streamlit playground, and a `tinysql` CLI. |
| **No API keys** | Everything — training, judging, serving — runs locally. |

---

## Results

Numbers below are reproducible by running `make eval` after `make train`. Replace these with your own after a training run.

| Model | Exact Match | Normalized Match | LLM-Judge (1–5) |
|---|---:|---:|---:|
| Qwen2.5-Coder-1.5B (base, 4-bit) | _TBD_ | _TBD_ | _TBD_ |
| **Qwen2.5-Coder-1.5B + tinysql LoRA** | **_TBD_** | **_TBD_** | **_TBD_** |

Eval is run on a held-out 500-example slice of `b-mc2/sql-create-context` with a fixed seed.

---

## Quickstart

> Requires macOS on Apple Silicon (M1 or newer) and Python 3.10+.

```bash
git clone https://github.com/ShamzGuy/tinysql.git
cd tinysql
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mlx,ui,dev]"
```

Prepare data, train, and evaluate:

```bash
make data       # download + format ~78k examples to data/processed/{train,valid,test}.jsonl
make train      # LoRA fine-tune for ~30 min on M2 Pro; adapter saved to adapters/tinysql/
make eval       # exact + normalized + (optional) LLM-judge eval; writes results/eval.json
```

Serve it:

```bash
make serve      # FastAPI on http://localhost:8000
make ui         # Streamlit playground on http://localhost:8501
```

Or use the CLI directly:

```bash
tinysql query \
  --schema "CREATE TABLE employees (id INT, name TEXT, salary INT, dept TEXT);" \
  --question "Who are the top 3 highest-paid employees in engineering?"
```

---

## Architecture

```
                 ┌──────────────────────┐
                 │  HuggingFace dataset │
                 │ b-mc2/sql-create-... │
                 └──────────┬───────────┘
                            │  data/prepare.py
                            ▼
              ┌──────────────────────────┐
              │ data/processed/*.jsonl    │  (chat format)
              └──────────┬───────────────┘
                            │  mlx_lm.lora --train
                            ▼
              ┌──────────────────────────┐
              │  adapters/tinysql/       │  (LoRA weights, ~20MB)
              └──────────┬───────────────┘
                            │  mlx_lm.fuse (optional)
                            ▼
   ┌──────────────────┐    │    ┌──────────────────┐
   │  FastAPI server  │◀───┴───▶│ Streamlit playgr.│
   └──────────────────┘         └──────────────────┘
```

---

## Project layout

```
tinysql/
├── data/
│   └── prepare.py             # HF dataset → MLX-LM chat JSONL
├── src/tinysql/
│   ├── prompts.py             # Chat templates and schema rendering
│   ├── train.py               # Wrapper around mlx_lm.lora
│   ├── infer.py               # Load adapter + generate SQL
│   ├── eval.py                # Three-mode eval harness
│   ├── server.py              # FastAPI app
│   └── cli.py                 # `tinysql` CLI (typer)
├── app/streamlit_app.py       # Interactive playground
├── configs/lora.yaml          # MLX-LM LoRA hyperparameters
├── tests/                     # Hardware-independent unit tests
├── scripts/                   # train.sh, eval.sh, serve.sh
└── Makefile                   # Common targets
```

---

## Training details

The default LoRA configuration is in [`configs/lora.yaml`](configs/lora.yaml):

| Hyperparameter | Value |
|---|---|
| Base model | `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` |
| LoRA rank | 16 |
| LoRA scale (α) | 20 |
| LoRA dropout | 0.0 |
| LoRA layers (last N) | 16 |
| Optimizer | AdamW (MLX default) |
| Learning rate | 1e-4 |
| Batch size | 4 |
| Max sequence length | 2048 |
| Iterations | 2000 |
| Gradient checkpointing | yes |
| Seed | 42 |

A full training run on an Apple M2 Pro (16 GB) takes about 30 minutes and writes the adapter to `adapters/tinysql/`.

---

## Evaluation details

Three orthogonal metrics, all computed on the same 500-example held-out slice:

1. **Exact match** — character-for-character identity (after stripping trailing semicolons and whitespace). Strict and conservative.
2. **Normalized match** — both queries are parsed with [`sqlglot`](https://github.com/tobymao/sqlglot), reformatted in a canonical dialect, and compared. Catches cosmetic differences like `SELECT *` vs `SELECT a, b` ordering, alias renames, etc.
3. **LLM-as-judge** — a larger model (default: `qwen2.5:14b` via Ollama) is shown the question, the gold SQL, and the predicted SQL, and asked to rate semantic equivalence on a 1–5 scale. Optional; skipped if Ollama is not running.

Run with:

```bash
tinysql eval --adapter adapters/tinysql --n 500
```

Spider-style execution accuracy (running both queries against the actual SQLite database and comparing result sets) is not included by default because it requires the [Spider databases](https://yale-lily.github.io/spider) (~95 MB, distributed via Google Drive). If you have them downloaded, point `--spider-db-dir` at the directory and execution accuracy will be computed alongside the other metrics.

---

## Hardware notes

| Hardware | Status |
|---|---|
| Apple Silicon (M1/M2/M3/M4) | **Primary target.** MLX-LM is the canonical fine-tuning toolchain on macOS. |
| Nvidia CUDA | Not directly supported. The same dataset and prompts work with `peft` + `transformers` + `trl` — see issue #1 if you want to contribute a CUDA training path. |
| CPU only / Intel Mac | Inference works (slowly) via `mlx`'s CPU backend; training is impractical. |

---

## Development

```bash
make install     # editable install with all extras
make lint        # ruff + mypy
make test        # pytest
make clean       # remove caches and artefacts
```

CI runs `ruff` and `pytest` on every push. Tests are fully hardware-independent — they don't import MLX, so they run on Linux GitHub Actions runners as well as locally.

---

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements

- [`mlx-lm`](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm) — the LoRA training pipeline that makes Apple Silicon a credible fine-tuning platform.
- [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) — clean, license-friendly Text-to-SQL data.
- [Qwen team](https://qwenlm.github.io/) — for releasing strong small base models.
- [`sqlglot`](https://github.com/tobymao/sqlglot) — for SQL AST canonicalisation used in the eval harness.
