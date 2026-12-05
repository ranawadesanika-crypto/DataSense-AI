
import pandas as pd
import numpy as np
import ollama
import json

MODEL_NAME = "qwen2.5:1.5b"

SYSTEM_PROMPT = """
You are DataSense AI, a professional data analytics assistant.
Give accurate, concise and practical answers.
Use only the supplied dataset information.
Never invent values, calculations or relationships.
Clearly state when information is unavailable.
Prefer short answers with useful bullet points.
"""


def calculate_dataset_context(df):
    if df is None or df.empty:
        return "No dataset is currently loaded."

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    context = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "sample_records": df.head(3).replace(
            {np.nan: None}
        ).to_dict(orient="records")
    }

    if numeric_columns:
        context["numeric_summary"] = (
            df[numeric_columns]
            .describe()
            .round(2)
            .to_dict()
        )

    return json.dumps(
        context,
        default=str,
        ensure_ascii=False
    )


def ask_local_ai(prompt, max_tokens=250):
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": str(prompt)
                }
            ],
            options={
                "temperature": 0.2,
                "num_predict": max_tokens,
                "num_ctx": 2048
            },
            keep_alive="10m"
        )

        return response["message"]["content"].strip()

    except Exception as error:
        return (
            "Local AI could not generate a response.\n\n"
            "Check whether Ollama is running and the model "
            f"'{MODEL_NAME}' is installed.\n\n"
            f"Technical details: {error}"
        )


def generate_ai_insights(df):
    if df is None or df.empty:
        return "Please upload a dataset first."

    context = calculate_dataset_context(df)

    prompt = f"""
Analyze this dataset.

DATASET:
{context}

Provide a concise professional report:

1. Dataset overview
2. Important observations
3. Data quality issues
4. Numerical insights
5. Three practical recommendations
6. Suggested next analysis

Use actual supplied values wherever possible.
Do not invent correlations or business conclusions.
Keep the response concise and structured.
"""

    return ask_local_ai(prompt, max_tokens=400)


def answer_dataset_question(df, question):
    if df is None or df.empty:
        return "Please upload a dataset first."

    if not question or not str(question).strip():
        return "Please enter a question."

    context = calculate_dataset_context(df)

    prompt = f"""
DATASET:
{context}

QUESTION:
{question}

Answer directly using the available dataset information.

Include relevant values if available.
Explain briefly.
If the information is insufficient, say so.
Keep the answer within approximately 150 words.
"""

    return ask_local_ai(prompt, max_tokens=180)
