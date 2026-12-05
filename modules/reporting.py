
import io
import pandas as pd
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


def create_csv_report(df):
    if df is None:
        raise ValueError("No dataset available.")

    return df.to_csv(index=False).encode("utf-8-sig")


def create_excel_report(df):
    if df is None:
        raise ValueError("No dataset available.")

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
                "Duplicate Rows"
            ],
            "Value": [
                len(df),
                len(df.columns),
                int(df.isnull().sum().sum()),
                int(df.duplicated().sum())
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


def create_text_report(df):
    if df is None:
        raise ValueError("No dataset available.")

    lines = [
        "DATASENSE AI - DATA ANALYSIS REPORT",
        "=" * 55,
        f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}",
        "",
        "DATASET OVERVIEW",
        "-" * 55,
        f"Total Records: {len(df)}",
        f"Total Columns: {len(df.columns)}",
        f"Missing Values: {int(df.isnull().sum().sum())}",
        f"Duplicate Rows: {int(df.duplicated().sum())}",
        "",
        "COLUMN INFORMATION",
        "-" * 55
    ]

    for column in df.columns:
        lines.append(
            f"{column} | Type: {df[column].dtype} | "
            f"Missing: {df[column].isnull().sum()} | "
            f"Unique: {df[column].nunique()}"
        )

    numeric = df.select_dtypes(include="number")

    if not numeric.empty:
        lines.extend([
            "",
            "NUMERICAL SUMMARY",
            "-" * 55,
            numeric.describe().round(2).to_string()
        ])

    lines.extend([
        "",
        "SAMPLE RECORDS",
        "-" * 55,
        df.head(10).to_string(index=False),
        "",
        "Generated using DataSense AI"
    ])

    return "\n".join(lines).encode("utf-8")


def create_pdf_report(df):
    if df is None or df.empty:
        raise ValueError("No dataset available.")

    output = io.BytesIO()

    page_size = landscape(A4) if len(df.columns) > 5 else A4

    document = SimpleDocTemplate(
        output,
        pagesize=page_size,
        rightMargin=35,
        leftMargin=35,
        topMargin=35,
        bottomMargin=35
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#17365D"),
        alignment=TA_CENTER,
        fontSize=21,
        spaceAfter=12
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#087F8C"),
        fontSize=13,
        spaceBefore=14,
        spaceAfter=8
    )

    story = []

    story.append(Paragraph("DataSense AI", title_style))
    story.append(
        Paragraph("Professional Dataset Analysis Report",
                  styles["Heading2"])
    )

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}",
        styles["Normal"]
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph("1. Dataset Overview", heading_style))

    summary_data = [
        ["Metric", "Value"],
        ["Total Records", str(len(df))],
        ["Total Columns", str(len(df.columns))],
        ["Missing Values", str(int(df.isnull().sum().sum()))],
        ["Duplicate Rows", str(int(df.duplicated().sum()))]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[180, 150]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE3EA")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F3F7FA")]),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(summary_table)

    story.append(Paragraph("2. Column Profile", heading_style))

    profile_data = [
        ["Column", "Data Type", "Missing", "Unique"]
    ]

    for column in df.columns:
        profile_data.append([
            str(column)[:30],
            str(df[column].dtype),
            str(int(df[column].isnull().sum())),
            str(int(df[column].nunique()))
        ])

    profile_table = Table(
        profile_data,
        repeatRows=1
    )

    profile_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#087F8C")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE3EA")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F3F7FA")])
    ]))

    story.append(profile_table)

    numeric = df.select_dtypes(include="number")

    if not numeric.empty:
        story.append(Paragraph("3. Numerical Summary", heading_style))

        numeric_summary = numeric.describe().round(2)

        numeric_data = [
            ["Statistic"] + [str(c)[:18] for c in numeric.columns[:6]]
        ]

        for index, row in numeric_summary.iterrows():
            numeric_data.append([
                str(index)
            ] + [
                str(value) for value in row.iloc[:6].values
            ])

        numeric_table = Table(
            numeric_data,
            repeatRows=1
        )

        numeric_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 5)
        ]))

        story.append(numeric_table)

    story.append(Paragraph("4. Sample Records", heading_style))

    sample = df.head(8).copy()
    sample = sample.fillna("Missing").astype(str)

    sample_data = [
        [str(column)[:18] for column in sample.columns]
    ]

    for _, row in sample.iterrows():
        sample_data.append([
            str(value)[:25] for value in row.values
        ])

    sample_table = Table(
        sample_data,
        repeatRows=1
    )

    sample_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#087F8C")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("PADDING", (0, 0), (-1, -1), 4)
    ]))

    story.append(sample_table)

    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "Generated by DataSense AI | Data Analytics Platform",
        styles["Italic"]
    ))

    document.build(story)

    output.seek(0)
    return output.getvalue()
