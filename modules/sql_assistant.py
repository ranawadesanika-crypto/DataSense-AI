
import re
import sqlite3
import pandas as pd
import sqlglot
from sqlglot import exp

from modules import ai_engine


def _find_column(question, columns):
    text = question.lower()

    for column in sorted(columns, key=lambda x: len(str(x)), reverse=True):
        name = str(column)
        if name.lower() in text:
            return name

    return None


def _quote_column(column):
    return '"' + str(column).replace('"', '""') + '"'


def _fallback_sql(question, df):
    """Generate basic SQL without requiring a cloud AI service."""

    q = question.lower().strip()
    columns = list(df.columns)

    if not columns:
        raise ValueError("The uploaded dataset has no columns.")

    # Count records
    if any(x in q for x in ["how many rows", "number of rows",
                            "count rows", "total records",
                            "how many records", "count records"]):
        return "SELECT COUNT(*) AS total_records FROM data"

    # Count columns
    if "how many columns" in q or "number of columns" in q:
        return "SELECT COUNT(*) AS total_columns FROM (SELECT * FROM data LIMIT 1)"

    # Show column names
    if any(x in q for x in ["list columns", "column names",
                            "show columns", "what are the columns"]):
        names = ", ".join(str(c) for c in columns)
        raise ValueError("Available columns: " + names)

    # Missing values
    if "missing" in q or "null values" in q:
        column = _find_column(q, columns)

        if column:
            c = _quote_column(column)
            return (
                f"SELECT COUNT(*) AS missing_values "
                f"FROM data WHERE {c} IS NULL"
            )

        raise ValueError(
            "Please mention a column name to check missing values."
        )

    # Duplicate rows
    if "duplicate" in q:
        return (
            "SELECT COUNT(*) AS duplicate_rows FROM "
            "(SELECT * FROM data GROUP BY "
            + ", ".join(_quote_column(c) for c in columns)
            + " HAVING COUNT(*) > 1)"
        )

    # Find a requested column
    column = _find_column(q, columns)

    if not column:
        raise ValueError(
            "I couldn't identify the requested column. "
            "Please include an exact column name."
        )

    c = _quote_column(column)

    # Average
    if any(x in q for x in ["average", "mean"]):
        return f"SELECT AVG({c}) AS average_value FROM data"

    # Sum
    if "sum" in q or "total" in q:
        return f"SELECT SUM({c}) AS total_value FROM data"

    # Minimum
    if any(x in q for x in ["minimum", "minimum value", "lowest", "smallest"]):
        return f"SELECT MIN({c}) AS minimum_value FROM data"

    # Maximum
    if any(x in q for x in ["maximum", "maximum value", "highest", "largest"]):
        return f"SELECT MAX({c}) AS maximum_value FROM data"

    # Sort descending
    if any(x in q for x in ["highest", "top", "descending",
                            "largest", "maximum"]):
        match = re.search(r"\btop\s+(\d+)\b", q)
        limit = int(match.group(1)) if match else 10
        limit = min(max(limit, 1), 500)

        return (
            f"SELECT * FROM data ORDER BY {c} DESC LIMIT {limit}"
        )

    # Sort ascending
    if any(x in q for x in ["lowest", "bottom", "ascending",
                            "smallest"]):
        match = re.search(r"\bbottom\s+(\d+)\b", q)
        limit = int(match.group(1)) if match else 10
        limit = min(max(limit, 1), 500)

        return (
            f"SELECT * FROM data ORDER BY {c} ASC LIMIT {limit}"
        )

    # Show data
    match = re.search(r"\b(?:first|top|show)\s+(\d+)\b", q)
    limit = int(match.group(1)) if match else 10
    limit = min(max(limit, 1), 500)

    return f"SELECT * FROM data LIMIT {limit}"


def generate_sql(question, df):
    prompt = f"""
You are a SQLite SQL assistant.

Generate exactly one SELECT query for the table data.

Available columns:
{[str(c) for c in df.columns]}

User question:
{question}

Use only available columns and table data.
Return SQL only, without Markdown or explanation.
"""

    response = ai_engine.ask_local_ai(prompt, max_tokens=400)

    if response.startswith(("AI_ERROR:", "AI_UNAVAILABLE:")):
        return _fallback_sql(question, df)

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

        allowed = {str(c).lower() for c in allowed_columns}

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
