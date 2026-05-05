"""Streamlit playground for tinysql.

Run with::

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="tinysql playground", page_icon=":small_blue_diamond:", layout="wide")
st.title("tinysql playground")
st.caption(
    "A 1.5B-parameter Text-to-SQL specialist, fine-tuned with LoRA on Apple Silicon."
)

DEFAULT_SCHEMA = """CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    department TEXT,
    salary INTEGER,
    hired_on DATE
);

CREATE TABLE departments (
    name TEXT PRIMARY KEY,
    head TEXT,
    budget INTEGER
);"""

DEFAULT_QUESTION = "Who are the top 3 highest-paid employees in the engineering department?"


with st.sidebar:
    st.header("Model")
    model_id = st.text_input(
        "Base model",
        value="mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit",
        help="HuggingFace ID of the base MLX model.",
    )
    adapter_path = st.text_input(
        "Adapter path",
        value="adapters/tinysql",
        help="Leave empty to run the base model with no LoRA.",
    )

col_schema, col_question = st.columns([3, 2])

with col_schema:
    st.subheader("Schema")
    schema = st.text_area("CREATE TABLE statements", value=DEFAULT_SCHEMA, height=300)

with col_question:
    st.subheader("Question")
    question = st.text_area("Natural-language question", value=DEFAULT_QUESTION, height=300)

run = st.button("Generate SQL", type="primary", use_container_width=True)

if run:
    with st.spinner("Generating..."):
        try:
            from tinysql.infer import quick_query
        except ImportError as exc:
            st.error(f"Could not import inference backend: {exc}")
            st.stop()
        try:
            sql = quick_query(
                schema=schema,
                question=question,
                model_id=model_id,
                adapter_path=adapter_path or None,
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Generation failed: {exc}")
            st.stop()

    st.subheader("Generated SQL")
    st.code(sql, language="sql")
