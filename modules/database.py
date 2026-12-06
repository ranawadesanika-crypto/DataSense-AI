
import streamlit as st
import pymysql
import pandas as pd
import json
import math
import certifi

from datetime import date, datetime


def get_connection():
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
        options["ssl"] = {"ca": certifi.where()}

    return pymysql.connect(**options)


def serialize_value(value):
    if value is None:
        return None

    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()

    if isinstance(value, (np_integer_types())):
        return int(value)

    if isinstance(value, (np_float_types())):
        return None if math.isnan(float(value)) else float(value)

    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        return value.item()

    return value


def np_integer_types():
    import numpy as np
    return (np.integer,)


def np_float_types():
    import numpy as np
    return (np.floating,)


def save_dataset_info(dataset_name, total_rows, total_columns):
    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            query = """
                INSERT INTO dataset_history
                (dataset_name, total_rows, total_columns)
                VALUES (%s, %s, %s)
            """

            cursor.execute(
                query,
                (str(dataset_name), int(total_rows), int(total_columns))
            )

            dataset_id = cursor.lastrowid

        connection.commit()
        return dataset_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def save_dataset_records(dataset_id, df):
    connection = get_connection()

    try:
        records = []

        for _, row in df.iterrows():
            row_data = {
                str(column): serialize_value(value)
                for column, value in row.items()
            }

            records.append(
                (int(dataset_id), json.dumps(row_data, default=str))
            )

        with connection.cursor() as cursor:
            query = """
                INSERT INTO dataset_records
                (dataset_id, row_data)
                VALUES (%s, %s)
            """

            batch_size = 500

            for start in range(0, len(records), batch_size):
                cursor.executemany(
                    query,
                    records[start:start + batch_size]
                )

        connection.commit()
        return len(records)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def get_dataset_history():
    connection = get_connection()

    try:
        query = """
            SELECT dataset_id, dataset_name, total_rows,
                   total_columns, upload_date
            FROM dataset_history
            ORDER BY upload_date DESC
        """

        return pd.read_sql(query, connection)

    finally:
        connection.close()


def get_dataset_records(dataset_id):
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

            rows = cursor.fetchall()

        records = [json.loads(row[0]) for row in rows]

        return pd.DataFrame(records)

    finally:
        connection.close()


def get_dataset_details(dataset_id):
    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT dataset_id, dataset_name, total_rows,
                       total_columns, upload_date
                FROM dataset_history
                WHERE dataset_id = %s
                """,
                (int(dataset_id),)
            )

            result = cursor.fetchone()

        return result

    finally:
        connection.close()
