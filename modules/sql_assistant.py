
import re
import sqlite3
import pandas as pd
import ollama
import sqlglot

from sqlglot import exp

MODEL_NAME = "qwen2.5:1.5b"


def generate_sql(question, df):
    if df is None or df.empty:
        return ""

    columns = list(df.columns)

    prompt = f"""
You are an expert SQLite SQL assistant.

Table name: data
Available columns: {columns}

User question:
{question}

Rules:
- Generate only one SQLite SELECT query.
- Use only the table named data.
- Use only the available columns.
- Never generate INSERT, UPDATE, DELETE, DROP or ALTER.
- Do not use markdown or explanations.
- Return only the SQL query.
"""

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={
                "temperature": 0.1,
                "num_predict": 400
            }
        )

        query = response["message"]["content"].strip()

        query = re.sub(
            r"^```(?:sql)?\s*|\s*```$",
            "",
            query,
            flags=re.IGNORECASE
        ).strip()

        return query

    except Exception as error:
        return f"AI_ERROR: {error}"


def validate_sql(query, allowed_columns):
    if not query or not isinstance(query, str):
        return False, "SQL query is empty."

    if query.startswith("AI_ERROR:"):
        return False, query.replace("AI_ERROR:", "").strip()

    try:
        statements = sqlglot.parse(query, read="sqlite")

        if len(statements) != 1 or statements[0] is None:
            return False, "Only one SQL statement is allowed."

        parsed = statements[0]

        if not isinstance(parsed, exp.Query):
            return False, "Only SELECT queries are allowed."

        for table in parsed.find_all(exp.Table):
            if table.name.lower() != "data":
                return False, "Only the uploaded data table can be queried."

        allowed = {str(col).lower() for col in allowed_columns}

        for column in parsed.find_all(exp.Column):
            name = column.name.lower()

            if name == "*":
                continue

            if name not in allowed:
                return False, f"Unknown column: {column.name}"

        return True, "Query validated successfully."

    except Exception as error:
        return False, f"Invalid SQL syntax: {error}"


def execute_sql(query, df, max_rows=500):
    if df is None or df.empty:
        return None, "No dataset is loaded."

    valid, message = validate_sql(query, df.columns)

    if not valid:
        return None, message

    connection = None

    try:
        connection = sqlite3.connect(":memory:")

        df.to_sql(
            "data",
            connection,
            index=False,
            if_exists="replace"
        )

        result = pd.read_sql_query(
            query,
            connection
        )

        if len(result) > max_rows:
            result = result.head(max_rows)

        return result, None

    except Exception as error:
        return None, f"SQL execution failed: {error}"

    finally:
        if connection is not None:
            connection.close()


def run_sql_assistant(question, df):
    if df is None or df.empty:
        return "", None, "Please upload a dataset first."

    if not question or not str(question).strip():
        return "", None, "Please enter a question."

    query = generate_sql(question, df)

    if not query:
        return "", None, "AI could not generate a SQL query."

    if query.startswith("AI_ERROR:"):
        return query, None, query.replace("AI_ERROR:", "").strip()

    result, error = execute_sql(query, df)

    return query, result, error
