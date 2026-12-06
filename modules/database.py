
import streamlit as st
import pymysql
import pandas as pd
import json
import math
import certifi
from datetime import date, datetime


def get_connection():
    """Connect to local MySQL or cloud TiDB."""

    if "mysql" not in st.secrets:
        raise RuntimeError("MySQL credentials are missing in Streamlit Secrets.")

    config = st.secrets["mysql"]

    required = ["host", "user", "password", "database"]
    missing = [key for key in required if not config.get(key)]

    if missing:
        raise RuntimeError(
            f"Missing MySQL settings: {', '.join(missing)}"
        )

    is_cloud = bool(config.get("cloud", False))

    options = {
        "host": config["host"],
        "user": config["user"],
        "password": config["password"],
        "database": config["database"],
        "port": int(config.get("port", 4000 if is_cloud else 3306)),
        "charset": "utf8mb4",
        "connect_timeout": 15,
        "read_timeout": 30,
        "write_timeout": 30,
        "autocommit": False
    }

    if is_cloud:
        options["ssl"] = {
            "ca": certifi.where()
        }

    return pymysql.connect(**options)


def serialize_value(value):
    """Convert pandas and NumPy values into JSON-safe values."""

    if value is None:
        return None

    if pd.isna(value):
        return None

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def save_dataset_info(name, rows, columns):
    """Save dataset metadata and return its ID."""

    if not str(name).strip():
        raise ValueError("Dataset name cannot be empty.")

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO dataset_history
                (dataset_name, total_rows, total_columns)
                VALUES (%s, %s, %s)
                """,
                (str(name).strip(), int(rows), int(columns))
            )

            dataset_id = cursor.lastrowid

        connection.commit()
        return dataset_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def save_dataset_records(dataset_id, dataframe):
    """Save dataset records in batches."""

    if dataframe is None:
        raise ValueError("No dataset supplied.")

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if dataframe.empty:
        return 0

    connection = get_connection()

    try:
        records = []

        for row in dataframe.to_dict(orient="records"):
            serialized = json.dumps(
                {
                    str(key): serialize_value(value)
                    for key, value in row.items()
                },
                ensure_ascii=False,
                allow_nan=False
            )

            records.append((int(dataset_id), serialized))

        batch_size = 500

        with connection.cursor() as cursor:
            for start in range(0, len(records), batch_size):
                batch = records[start:start + batch_size]

                cursor.executemany(
                    """
                    INSERT INTO dataset_records
                    (dataset_id, row_data)
                    VALUES (%s, %s)
                    """,
                    batch
                )

        connection.commit()
        return len(records)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def get_dataset_history():
    """Retrieve saved dataset history."""

    connection = get_connection()

    try:
        query = """
            SELECT
                dataset_id,
                dataset_name,
                total_rows,
                total_columns,
                upload_date
            FROM dataset_history
            ORDER BY upload_date DESC
        """

        with connection.cursor() as cursor:
            cursor.execute(query)
            records = cursor.fetchall()

            columns = [
                description[0]
                for description in cursor.description
            ]

        return pd.DataFrame(records, columns=columns)

    finally:
        connection.close()


def get_dataset_records(dataset_id):
    """Retrieve records belonging to a saved dataset."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT row_data
                FROM dataset_records
                WHERE dataset_id = %s
                ORDER BY record_id
                """,
                (int(dataset_id),)
            )

            records = cursor.fetchall()

        data = [
            json.loads(record[0])
            for record in records
        ]

        return pd.DataFrame(data)

    finally:
        connection.close()


def get_dataset_details(dataset_id):
    """Retrieve metadata for a particular dataset."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    dataset_id,
                    dataset_name,
                    total_rows,
                    total_columns,
                    upload_date
                FROM dataset_history
                WHERE dataset_id = %s
                """,
                (int(dataset_id),)
            )

            record = cursor.fetchone()

            if record is None:
                return None

            columns = [
                description[0]
                for description in cursor.description
            ]

        return dict(zip(columns, record))

    finally:
        connection.close()
