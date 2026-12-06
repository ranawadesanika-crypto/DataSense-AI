
import sqlite3
import pandas as pd
import sqlglot
from sqlglot import exp

from modules import ai_engine


def generate_sql(question, df):
    columns = [str(column) for column in df.columns]

    prompt = f"""
You are a SQL assistant.

Generate exactly one SQLite SELECT query for the table named data.

Available columns:
{columns}

User question:
{question}

Rules:
- Use only the available columns.
- Use only the table named data.
- Generate only SELECT queries.
- Do not use INSERT, UPDATE, DELETE, DROP, ALTER or CREATE.
- Return only SQL. Do not explain it.
"""

    response = ai_engine.ask_local_ai(prompt, max_tokens=400)

    if response.startswith("AI_ERROR:"):
        raise RuntimeError(response)

    query = response.strip()
    query = query.replace("```sql", "").replace("```", "").strip()

    return query.rstrip(";")


def validate_sql(query, allowed_columns):
    try:
        statements = sqlglot.parse(query, read="sqlite")

        if len(statements) != 1 or statements[0] is None:
            return False, "Only one SQL statement is allowed."

        parsed = statements[0]

        if not isinstance(parsed, exp.Query):
            return False, "Only SELECT queries are allowed."

        for table in parsed.find_all(exp.Table):
            if table.name.lower() != "data":
                return False, "Only the data table is allowed."

        allowed = {str(column).lower() for column in allowed_columns}

        for column in parsed.find_all(exp.Column):
            if column.name == "*":
                continue

            if column.name.lower() not in allowed:
                return False, f"Unknown column: {column.name}"

        return True, "Valid SQL query."

    except Exception as error:
        return False, f"SQL validation error: {error}"


def execute_sql(query, df):
    connection = sqlite3.connect(":memory:")

    try:
        df.to_sql("data", connection, index=False, if_exists="replace")

        connection.execute("PRAGMA query_only = ON")

        result = pd.read_sql_query(query, connection)

        return result.head(500)

    finally:
        connection.close()


def run_sql_assistant(question, df):
    try:
        query = generate_sql(question, df)

        is_valid, message = validate_sql(query, df.columns)

        if not is_valid:
            return query, None, message

        result = execute_sql(query, df)

        return query, result, None

    except Exception as error:
        return "", None, str(error)
