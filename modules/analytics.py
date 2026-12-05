
import pandas as pd
import numpy as np


def get_basic_statistics(df):
    if df is None or df.empty:
        return {}

    numeric = df.select_dtypes(include=np.number)

    if numeric.empty:
        return {
            "Total Records": len(df),
            "Total Columns": len(df.columns),
            "Numeric Columns": 0,
            "Categorical Columns": len(df.select_dtypes(
                exclude=np.number
            ).columns)
        }

    return {
        "Total Records": len(df),
        "Total Columns": len(df.columns),
        "Numeric Columns": len(numeric.columns),
        "Categorical Columns": len(df.select_dtypes(
            exclude=np.number
        ).columns),
        "Mean": numeric.mean().round(2).to_dict(),
        "Median": numeric.median().round(2).to_dict(),
        "Standard Deviation": numeric.std().round(2).to_dict(),
        "Minimum": numeric.min().to_dict(),
        "Maximum": numeric.max().to_dict()
    }


def get_data_quality(df):
    if df is None or df.empty:
        return {
            "score": 0,
            "missing_values": 0,
            "duplicate_rows": 0,
            "total_cells": 0,
            "complete_cells": 0
        }

    total_cells = int(df.size)
    missing = int(df.isnull().sum().sum())
    duplicates = int(df.duplicated().sum())

    missing_score = (
        100 * (total_cells - missing) / total_cells
        if total_cells else 0
    )

    duplicate_score = (
        100 * (len(df) - duplicates) / len(df)
        if len(df) else 0
    )

    score = round((missing_score + duplicate_score) / 2, 2)

    return {
        "score": score,
        "missing_values": missing,
        "duplicate_rows": duplicates,
        "total_cells": total_cells,
        "complete_cells": total_cells - missing,
        "missing_percentage": round(
            missing / total_cells * 100, 2
        ) if total_cells else 0,
        "duplicate_percentage": round(
            duplicates / len(df) * 100, 2
        ) if len(df) else 0
    }


def get_column_profile(df):
    if df is None or df.empty:
        return pd.DataFrame()

    profiles = []

    for column in df.columns:
        series = df[column]

        profiles.append({
            "Column": column,
            "Data Type": str(series.dtype),
            "Non-Null Count": int(series.notna().sum()),
            "Missing Values": int(series.isna().sum()),
            "Unique Values": int(series.nunique()),
            "Missing Percentage": round(
                series.isna().mean() * 100, 2
            )
        })

    return pd.DataFrame(profiles)


def get_numeric_analysis(df):
    if df is None or df.empty:
        return pd.DataFrame()

    numeric = df.select_dtypes(include=np.number)

    if numeric.empty:
        return pd.DataFrame()

    return numeric.describe().T.round(3).reset_index(
        names="Column"
    )


def get_category_analysis(df):
    if df is None or df.empty:
        return {}

    categorical = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    results = {}

    for column in categorical.columns:
        counts = (
            categorical[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(15)
        )

        results[column] = counts.to_dict()

    return results


def get_correlation_analysis(df):
    if df is None or df.empty:
        return pd.DataFrame()

    numeric = df.select_dtypes(include=np.number)

    if numeric.shape[1] < 2:
        return pd.DataFrame()

    return numeric.corr().round(3)


def get_missing_value_summary(df):
    if df is None or df.empty:
        return pd.DataFrame()

    summary = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2),
        "Available Values": df.notnull().sum().values
    })

    return summary.sort_values(
        "Missing Percentage",
        ascending=False
    ).reset_index(drop=True)


def generate_basic_insights(df):
    if df is None or df.empty:
        return ["Please upload a dataset to generate insights."]

    insights = []

    rows, columns = df.shape
    insights.append(
        f"The dataset contains {rows:,} records and {columns} columns."
    )

    missing = int(df.isnull().sum().sum())

    if missing:
        insights.append(
            f"There are {missing:,} missing values across the dataset."
        )
    else:
        insights.append("There are no missing values in the dataset.")

    duplicates = int(df.duplicated().sum())

    if duplicates:
        insights.append(
            f"{duplicates:,} duplicate records were detected."
        )
    else:
        insights.append("No duplicate records were detected.")

    numeric = df.select_dtypes(include=np.number)

    for column in numeric.columns[:5]:
        series = numeric[column].dropna()

        if series.empty:
            continue

        insights.append(
            f"{column}: average = {series.mean():.2f}, "
            f"minimum = {series.min():.2f}, "
            f"maximum = {series.max():.2f}."
        )

    categorical = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    for column in categorical.columns[:3]:
        counts = df[column].dropna().astype(str).value_counts()

        if not counts.empty:
            insights.append(
                f"{column}: most frequent category is "
                f"'{counts.index[0]}' ({counts.iloc[0]} records)."
            )

    return insights
