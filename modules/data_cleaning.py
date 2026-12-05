
import pandas as pd
import numpy as np
import re


def get_cleaning_summary(df):
    if df is None or df.empty:
        return {
            "total_rows": 0,
            "total_columns": 0,
            "missing_values": 0,
            "duplicate_rows": 0,
            "complete_rows": 0
        }

    return {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "complete_rows": int(df.notnull().all(axis=1).sum()),
        "missing_by_column": df.isnull().sum().to_dict()
    }


def handle_missing_values(df, strategy="mean"):
    if df is None:
        return None

    result = df.copy()
    strategy = str(strategy).lower()

    if strategy in ["drop", "drop rows"]:
        return result.dropna().reset_index(drop=True)

    for column in result.columns:
        if result[column].isnull().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(result[column]):
            if strategy == "mean":
                fill_value = result[column].mean()
            elif strategy == "median":
                fill_value = result[column].median()
            elif strategy == "mode":
                modes = result[column].mode()
                fill_value = modes.iloc[0] if not modes.empty else 0
            elif strategy in ["zero", "fill zero"]:
                fill_value = 0
            else:
                fill_value = result[column].median()

        else:
            modes = result[column].mode()
            fill_value = (
                modes.iloc[0] if not modes.empty else "Unknown"
            )

        result[column] = result[column].fillna(fill_value)

    return result


def remove_duplicates(df):
    if df is None:
        return None

    return df.drop_duplicates().reset_index(drop=True)


def standardize_column_names(df):
    if df is None:
        return None

    result = df.copy()
    new_columns = []

    for column in result.columns:
        name = str(column).strip().lower()
        name = re.sub(r"[^a-z0-9]+", "_", name)
        name = name.strip("_")

        if not name:
            name = "column"

        new_columns.append(name)

    # Ensure column names remain unique.
    counts = {}
    unique_columns = []

    for name in new_columns:
        counts[name] = counts.get(name, 0) + 1

        if counts[name] > 1:
            unique_columns.append(f"{name}_{counts[name]}")
        else:
            unique_columns.append(name)

    result.columns = unique_columns
    return result


def convert_numeric_columns(df):
    if df is None:
        return None

    result = df.copy()

    for column in result.columns:
        if result[column].dtype == "object":
            converted = pd.to_numeric(
                result[column].astype(str).str.replace(",", "", regex=False),
                errors="coerce"
            )

            original_valid = result[column].notna().sum()
            converted_valid = converted.notna().sum()

            if original_valid > 0 and converted_valid / original_valid >= 0.8:
                result[column] = converted

    return result


def clean_dataset(df, strategy="mean"):
    if df is None:
        return None

    result = df.copy()

    result = standardize_column_names(result)
    result = convert_numeric_columns(result)
    result = remove_duplicates(result)
    result = handle_missing_values(result, strategy)

    return result.reset_index(drop=True)


def compare_cleaning_results(original, cleaned):
    if original is None or cleaned is None:
        return {
            "error": "Both original and cleaned datasets are required."
        }

    before = get_cleaning_summary(original)
    after = get_cleaning_summary(cleaned)

    return {
        "before": before,
        "after": after,
        "rows_removed": before["total_rows"] - after["total_rows"],
        "duplicates_removed": (
            before["duplicate_rows"] - after["duplicate_rows"]
        ),
        "missing_values_resolved": (
            before["missing_values"] - after["missing_values"]
        ),
        "columns_before": before["total_columns"],
        "columns_after": after["total_columns"]
    }
