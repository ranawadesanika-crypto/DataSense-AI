
import io
import json
import pandas as pd
import numpy as np
from datetime import datetime


def _validate_dataframe(df):
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Please provide a valid DataFrame.")

    if df.empty:
        raise ValueError("The dataset is empty.")


def _clean_for_json(df):
    return df.replace({
        np.nan: None,
        np.inf: None,
        -np.inf: None
    })


def export_csv(df):
    _validate_dataframe(df)
    return df.to_csv(index=False).encode("utf-8-sig")


def export_excel(df):
    _validate_dataframe(df)

    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(
            writer,
            sheet_name="Dataset",
            index=False
        )

        summary = pd.DataFrame({
            "Metric": [
                "Total Records",
                "Total Columns",
                "Missing Values",
                "Duplicate Rows",
                "Generated At"
            ],
            "Value": [
                len(df),
                len(df.columns),
                int(df.isnull().sum().sum()),
                int(df.duplicated().sum()),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ]
        })

        summary.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        profile = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        profile.to_excel(
            writer,
            sheet_name="Column Profile",
            index=False
        )

    output.seek(0)
    return output.getvalue()


def export_json(df):
    _validate_dataframe(df)

    data = _clean_for_json(df)

    return json.dumps(
        data.to_dict(orient="records"),
        indent=4,
        default=str,
        ensure_ascii=False
    ).encode("utf-8")


def export_txt(df):
    _validate_dataframe(df)

    report = [
        "DATASENSE AI - DATASET EXPORT",
        "=" * 50,
        f"Generated: {datetime.now()}",
        f"Records: {len(df)}",
        f"Columns: {len(df.columns)}",
        f"Missing Values: {int(df.isnull().sum().sum())}",
        f"Duplicate Rows: {int(df.duplicated().sum())}",
        "",
        "COLUMN DETAILS",
        "-" * 50
    ]

    for column in df.columns:
        report.append(
            f"{column}: {df[column].dtype} | "
            f"Missing: {df[column].isnull().sum()} | "
            f"Unique: {df[column].nunique()}"
        )

    report.extend([
        "",
        "DATA PREVIEW",
        "-" * 50,
        df.head(20).to_string(index=False)
    ])

    return "\n".join(report).encode("utf-8")


def export_analysis(df):
    _validate_dataframe(df)

    numeric = df.select_dtypes(include=np.number)

    analysis = {
        "platform": "DataSense AI",
        "generated_at": datetime.now().isoformat(),
        "dataset_overview": {
            "records": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum())
        },
        "column_profile": {
            str(column): {
                "data_type": str(df[column].dtype),
                "missing_values": int(df[column].isnull().sum()),
                "unique_values": int(df[column].nunique())
            }
            for column in df.columns
        },
        "numeric_summary": (
            numeric.describe().replace(
                [np.inf, -np.inf], np.nan
            ).round(3).to_dict()
            if not numeric.empty else {}
        )
    }

    return json.dumps(
        analysis,
        indent=4,
        default=str,
        ensure_ascii=False
    ).encode("utf-8")
