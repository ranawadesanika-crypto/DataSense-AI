
import json
import pandas as pd
import numpy as np
import streamlit as st

MODEL_NAME = "qwen2.5:1.5b"

SYSTEM_PROMPT = """
You are DataSense AI, a professional data analytics assistant.
Give accurate, clear and concise answers.
Use only the dataset information supplied in the prompt.
Never invent dataset values.
Explain insights in simple professional language.
"""


def get_ai_settings():
    try:
        return dict(st.secrets.get("ai", {}))
    except Exception:
        return {}


def ask_local_ai(prompt, max_tokens=250):
    settings = get_ai_settings()
    provider = str(settings.get("provider", "ollama")).lower()

    try:
        if provider == "huggingface":
            from huggingface_hub import InferenceClient

            token = settings.get("api_key", "")
            model = settings.get("model", "")

            if not token or not model:
                return (
                    "AI_UNAVAILABLE: Cloud AI configuration is incomplete. "
                    "Please check the AI settings."
                )

            client = InferenceClient(
                model=model,
                api_key=token,
                timeout=60
            )

            response = client.chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": str(prompt)}
                ],
                max_tokens=max_tokens,
                temperature=0.2
            )

            answer = response.choices[0].message.content
            return answer.strip() if answer else "AI returned an empty response."

        if provider == "ollama":
            import ollama

            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": str(prompt)}
                ],
                options={"temperature": 0.2},
                keep_alive="10m"
            )

            return response["message"]["content"].strip()

        return (
            f"AI_UNAVAILABLE: Unknown AI provider '{provider}'. "
            "Check the AI configuration."
        )

    except Exception as error:
        error_text = str(error)

        if "model_not_supported" in error_text or "not supported by any provider" in error_text:
            return (
                "AI_UNAVAILABLE: The configured Hugging Face model is not "
                "supported by your enabled inference providers. "
                "Dataset upload, storage and analytics remain available."
            )

        if "401" in error_text or "403" in error_text:
            return (
                "AI_UNAVAILABLE: Hugging Face authentication failed. "
                "Check your token in Streamlit Secrets."
            )

        if "402" in error_text or "credit" in error_text.lower():
            return (
                "AI_UNAVAILABLE: Cloud inference credits are unavailable. "
                "Other DataSense AI features remain available."
            )

        return f"AI_UNAVAILABLE: {type(error).__name__}: {error}"


def calculate_dataset_context(df):
    numeric_summary = {}
    numeric_df = df.select_dtypes(include=np.number)

    if not numeric_df.empty:
        numeric_summary = (
            numeric_df.describe()
            .replace({np.nan: None})
            .to_dict()
        )

    context = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(map(str, df.columns)),
        "dtypes": {
            str(column): str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "missing_values": {
            str(column): int(value)
            for column, value in df.isnull().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "sample_records": df.head(3).to_dict(orient="records"),
        "numeric_summary": numeric_summary
    }

    return json.dumps(context, default=str, indent=2)


def generate_ai_insights(df):
    context = calculate_dataset_context(df)

    prompt = f"""
Analyze this dataset and prepare a professional data analysis report.

Include:
1. Dataset overview
2. Important observations
3. Data quality issues
4. Numerical trends
5. Possible anomalies
6. Practical recommendations

Dataset information:
{context}

Do not invent information that is not present in the dataset.
"""

    return ask_local_ai(prompt, max_tokens=700)


def answer_dataset_question(df, question):
    context = calculate_dataset_context(df)

    prompt = f"""
Answer the user's question using the dataset information below.

Dataset information:
{context}

User question:
{question}

Give a clear and useful answer. Do not invent values.
"""

    return ask_local_ai(prompt, max_tokens=400)
