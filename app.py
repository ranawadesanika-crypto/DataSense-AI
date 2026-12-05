import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import inspect
import json
import re
import html
import hashlib
from datetime import datetime
from io import BytesIO

from modules import (
    analytics,
    ml_engine,
    ai_engine,
    sql_assistant,
    database,
    data_cleaning,
    reporting,
    visualization,
    export_engine,
)

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="DataSense AI 2.0",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# PREMIUM SAAS THEME
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ds-ink:#172B4D; --ds-muted:#718096; --ds-teal:#087E8B; --ds-teal-dark:#066773; --ds-line:#E5EAF1; --ds-canvas:#F6F8FB; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:var(--ds-canvas); color:var(--ds-ink); }
[data-testid="stHeader"] { background:rgba(246,248,251,.92); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#14263F 0%,#1B3552 100%); border-right:1px solid #263F5D; }
[data-testid="stSidebar"] * { color:#F4F7FB; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 10px; border-radius:9px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:rgba(255,255,255,.09); }
[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] { background:rgba(40,190,183,.18); border:1px solid rgba(105,220,211,.22); }
.main .block-container { padding:2.1rem 2.7rem 3.5rem; max-width:1580px; }
h1,h2,h3,h4 { color:var(--ds-ink)!important; font-family:'Manrope','DM Sans',sans-serif!important; font-weight:750!important; letter-spacing:-.025em; }
h1 { font-size:2.05rem!important; }
p,li { line-height:1.65; }
.metric-card,.section-card { background:#fff; border:1px solid var(--ds-line); border-radius:16px; padding:21px; box-shadow:0 5px 18px rgba(23,43,77,.045); }
.metric-label { font-size:12px; color:var(--ds-muted); font-weight:700; letter-spacing:.035em; text-transform:uppercase; }
.metric-value { font-size:29px; color:var(--ds-ink); font-weight:800; margin-top:8px; }
.page-eyebrow { color:var(--ds-teal); font-size:11px; font-weight:800; letter-spacing:1.5px; text-transform:uppercase; margin-bottom:7px; }
.page-subtitle { color:var(--ds-muted); font-size:14px; margin-top:-5px; }
div.stButton > button, div[data-testid="stDownloadButton"] button { background:var(--ds-teal); color:white; border:1px solid var(--ds-teal); border-radius:10px; font-weight:700; min-height:42px; transition:all .15s ease; }
div.stButton > button:hover, div[data-testid="stDownloadButton"] button:hover { background:var(--ds-teal-dark); border-color:var(--ds-teal-dark); color:white; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--ds-line); border-radius:14px; padding:16px 18px; box-shadow:0 3px 12px rgba(23,43,77,.035); }
[data-testid="stMetricLabel"] { color:var(--ds-muted); font-weight:650; }
[data-testid="stTabs"] button { font-weight:650; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--ds-line); border-radius:12px; overflow:hidden; }
input,textarea,[data-baseweb="select"] > div { border-radius:9px!important; }
hr { border-color:var(--ds-line); }

/* Executive dashboard refinements */
.dashboard-hero{background:linear-gradient(118deg,#142B46 0%,#155B68 58%,#087E8B 100%);border-radius:20px;padding:28px 30px;color:#fff;margin:8px 0 22px;box-shadow:0 14px 34px rgba(20,43,70,.14)}
.dashboard-hero h2{color:#fff!important;font-size:27px!important;margin:7px 0}
.dashboard-hero p{color:#E4F1F4;margin:0}
.dashboard-tag{color:#A8E5DE;font-size:10px;font-weight:800;letter-spacing:1.7px}
.dashboard-kpi{background:#fff;border:1px solid #E4EAF1;border-radius:15px;padding:17px 18px;min-height:108px;box-shadow:0 5px 18px rgba(23,43,77,.045)}
.dashboard-kpi-label{color:#718096;font-size:11px;font-weight:800;letter-spacing:.055em;text-transform:uppercase}
.dashboard-kpi-value{color:#172B4D;font-size:25px;font-weight:800;margin-top:10px;overflow-wrap:anywhere}
.dashboard-section-head{margin:24px 0 12px;color:#172B4D;font-size:18px;font-weight:800}
.dashboard-note{background:#F0F7F8;border-left:4px solid #087E8B;border-radius:9px;padding:13px 16px;color:#35546A}

footer,#MainMenu { visibility:hidden; }
@media(max-width:900px) { .main .block-container { padding:1.2rem 1rem 2rem; } h1 { font-size:1.65rem!important; } }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# SESSION STATE
# ==========================================================

DEFAULTS = {
    "dataset": None,
    "dataset_name": "",
    "ai_insights": None,
    "ai_answer": None,
    "ml_results": None,
    "anomaly_results": None,
    "cleaned_preview": None,
    "cleaning_comparison": None,
    "sql_query": None,
    "sql_result": None,
    "loaded_upload_signature": None,
    "ai_dashboard_spec": None,
    "ai_dashboard_signature": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# COMMON HELPERS
# ==========================================================

def get_dataset():
    df = st.session_state.get("dataset")
    return df if isinstance(df, pd.DataFrame) else None


def show_page_header(eyebrow, title, subtitle):
    st.markdown(
        f'<div class="page-eyebrow">{eyebrow}</div>',
        unsafe_allow_html=True
    )
    st.title(title)
    st.markdown(
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )
    st.write("")


def show_no_dataset():
    st.info(
        "No active dataset is loaded. Open **My Data** from the sidebar "
        "to upload a CSV or Excel file."
    )


def safe_display(value):
    """Display different result types without assuming one specific type."""

    if value is None:
        st.info("No result was returned.")
        return

    if isinstance(value, pd.DataFrame):
        if value.empty:
            st.info("The result contains no records.")
        else:
            st.dataframe(value, use_container_width=True, hide_index=True)
        return

    if isinstance(value, pd.Series):
        st.dataframe(
            value.to_frame(),
            use_container_width=True
        )
        return

    if isinstance(value, dict):
        for key, item in value.items():
            st.markdown(f"**{str(key).replace('_', ' ').title()}**")
            safe_display(item)
        return

    if isinstance(value, (list, tuple)):
        for item in value:
            safe_display(item)
        return

    if isinstance(value, bytes):
        st.info(f"Binary result received ({len(value):,} bytes).")
        return

    st.write(value)


def call_compatible(func, values):
    """Pass only parameters supported by the selected module function."""

    signature = inspect.signature(func)
    parameters = signature.parameters

    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in parameters.values()
    )

    if accepts_kwargs:
        return func(**values)

    kwargs = {
        name: values[name]
        for name, parameter in parameters.items()
        if name in values
        and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY
        )
    }

    return func(**kwargs)


def show_metrics(df):
    rows, columns = df.shape
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())

    try:
        quality = analytics.get_data_quality(df)

        if isinstance(quality, dict):
            quality = quality.get(
                "quality_score",
                quality.get("score", None)
            )

        quality = float(quality)

        if not np.isfinite(quality):
            raise ValueError("Invalid quality score")

    except Exception:
        quality = max(
            0,
            100 - (missing / max(df.size, 1) * 100)
        )

    cards = [
        ("Total Records", f"{rows:,}"),
        ("Total Columns", f"{columns:,}"),
        ("Missing Values", f"{missing:,}"),
        ("Data Quality", f"{quality:.1f}%"),
    ]

    cols = st.columns(4)

    for col, (label, value) in zip(cols, cards):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)


def load_dataset(uploaded):
    """Read an uploaded file once and keep it in Streamlit session state."""
    try:
        signature = (
            uploaded.name,
            uploaded.size,
            getattr(uploaded, "file_id", None),
        )

        with st.spinner("Processing your dataset..."):
            uploaded.seek(0)
            if uploaded.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)

        if df.empty:
            st.error("The uploaded dataset is empty.")
            return

        if len(df.columns) > 200 or len(df) > 100000:
            st.error("Dataset exceeds the application size limit.")
            return

        if not df.columns.is_unique:
            st.error("Duplicate column names detected.")
            return

        st.session_state.dataset = df
        st.session_state.dataset_name = uploaded.name
        st.session_state.loaded_upload_signature = signature

        # Clear previous analysis results for the new dataset.
        for key in [
            "ai_insights",
            "ai_answer",
            "ml_results",
            "anomaly_results",
            "cleaned_preview",
            "cleaning_comparison",
            "sql_query",
            "sql_result",
        ]:
            st.session_state[key] = None

        st.success(f"{uploaded.name} uploaded successfully.")
        st.rerun()

    except Exception as e:
        st.error(f"Unable to read the uploaded file: {e}")


def download_button(label, data, filename, mime):
    """Create downloads while safely handling common output formats."""

    if data is None:
        st.warning(f"{label} is currently unavailable.")
        return

    if isinstance(data, str):
        data = data.encode("utf-8")

    if isinstance(data, BytesIO):
        data = data.getvalue()

    if not isinstance(data, bytes):
        st.warning(f"{label} returned an unsupported format.")
        return

    st.download_button(
        label,
        data=data,
        file_name=filename,
        mime=mime,
        use_container_width=True
    )


# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:15px 5px 25px 5px;">
        <div style="font-size:28px;font-weight:800;color:white;">
            ◈ DataSense AI
        </div>
        <div style="font-size:11px;color:#B9C8DB;">
            INTELLIGENT ANALYTICS PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size:10px;font-weight:800;letter-spacing:1.6px;color:#9FB4CA;margin:2px 8px 8px'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "My Data",
            "Data Preparation",
            "Analytics Studio",
            "AI & Machine Learning",
            "Executive Dashboard",
            "Reports",
        ],
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.divider()

    df_sidebar = get_dataset()

    if df_sidebar is not None:
        st.markdown("**ACTIVE DATASET**")
        st.caption(st.session_state.dataset_name)
        st.caption(
            f"{len(df_sidebar):,} records · "
            f"{len(df_sidebar.columns)} columns"
        )
    else:
        st.caption("No active dataset")

    st.divider()
    st.caption("DataSense AI · Version 2.0")


# ==========================================================
# 1. OVERVIEW
# ==========================================================

if page == "Overview":

    show_page_header(
        "WORKSPACE OVERVIEW",
        "Welcome to DataSense AI",
        "Your intelligent workspace for data preparation, analytics and AI."
    )

    df = get_dataset()

    if df is None:
        st.markdown("""
        <div class="section-card">
            <h3>Your analytics workspace is ready</h3>
            <p>Upload a dataset to begin exploring, preparing and analysing
            your data with AI-powered tools.</p>
            <p><b>Start here:</b> Open My Data from the sidebar.</p>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("What you can do")
        a, b, c = st.columns(3)

        with a:
            st.markdown(
                '<div class="section-card"><b>Data Preparation</b>'
                '<p>Profile and clean your data.</p></div>',
                unsafe_allow_html=True
            )

        with b:
            st.markdown(
                '<div class="section-card"><b>Analytics Studio</b>'
                '<p>Explore patterns and relationships.</p></div>',
                unsafe_allow_html=True
            )

        with c:
            st.markdown(
                '<div class="section-card"><b>AI & Machine Learning</b>'
                '<p>Generate insights and train models.</p></div>',
                unsafe_allow_html=True
            )

    else:
        st.caption(f"Active dataset: {st.session_state.dataset_name}")
        show_metrics(df)

        left, right = st.columns([1.5, 1])

        with left:
            st.subheader("Dataset preview")
            st.dataframe(
                df.head(8),
                use_container_width=True,
                hide_index=True
            )

        with right:
            st.subheader("Dataset composition")

            numeric_count = len(
                df.select_dtypes(include=np.number).columns
            )
            categorical_count = len(
                df.select_dtypes(
                    include=["object", "category", "bool"]
                ).columns
            )
            other_count = max(
                0,
                len(df.columns) - numeric_count - categorical_count
            )

            composition = pd.DataFrame({
                "Type": ["Numeric", "Categorical", "Other"],
                "Columns": [
                    numeric_count,
                    categorical_count,
                    other_count
                ]
            })

            fig = px.pie(
                composition,
                names="Type",
                values="Columns",
                hole=0.62
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Data quality snapshot")

        a, b, c = st.columns(3)

        a.metric("Missing cells", f"{df.isna().sum().sum():,}")
        b.metric("Duplicate rows", f"{df.duplicated().sum():,}")
        c.metric(
            "Numeric columns",
            len(df.select_dtypes(include=np.number).columns)
        )

        numeric = df.select_dtypes(include=np.number)

        if not numeric.empty:
            st.subheader("Numeric data distribution")

            selected = st.selectbox(
                "Select a column",
                numeric.columns,
                key="overview_distribution"
            )

            fig = px.histogram(
                df,
                x=selected,
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)


# ==========================================================
# 2. MY DATA
# ==========================================================

elif page == "My Data":

    show_page_header(
        "DATA MANAGEMENT",
        "My Data",
        "Upload, preview and store your datasets."
    )

    uploaded = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        key="main_dataset_upload"
    )

    if uploaded is None:
        st.session_state.loaded_upload_signature = None
    else:
        current_signature = (
            uploaded.name,
            uploaded.size,
            getattr(uploaded, "file_id", None),
        )
        if current_signature != st.session_state.loaded_upload_signature:
            load_dataset(uploaded)

    df = get_dataset()

    if df is None:
        show_no_dataset()

    else:
        show_metrics(df)

        st.subheader("Dataset preview")
        st.dataframe(
            df.head(100),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Column information")

        info = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(info, use_container_width=True, hide_index=True)

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            if st.button(
                "Save dataset to MySQL",
                use_container_width=True
            ):
                try:
                    dataset_id = database.save_dataset_info(
                        st.session_state.dataset_name,
                        len(df),
                        len(df.columns)
                    )

                    database.save_dataset_records(dataset_id, df)

                    st.success("Dataset saved successfully to MySQL.")

                except Exception as e:
                    st.error(f"Database save failed: {e}")

        with col2:
            download_button(
                "Download current CSV",
                df.to_csv(index=False).encode("utf-8"),
                "datasense_dataset.csv",
                "text/csv"
            )

        if st.button("Clear active dataset"):
            st.session_state.dataset = None
            st.session_state.dataset_name = ""
            st.rerun()


# ==========================================================
# 3. DATA PREPARATION
# ==========================================================

elif page == "Data Preparation":

    show_page_header(
        "DATA PREPARATION",
        "Prepare your data",
        "Profile data quality and clean your dataset."
    )

    df = get_dataset()

    if df is None:
        show_no_dataset()

    else:
        show_metrics(df)

        tab1, tab2, tab3 = st.tabs([
            "Data Profiling",
            "Data Cleaning",
            "Quality Summary"
        ])

        with tab1:
            st.subheader("Column profile")

            try:
                safe_display(analytics.get_column_profile(df))
            except Exception as e:
                st.error(f"Profiling error: {e}")

            st.subheader("Missing value summary")

            try:
                safe_display(
                    analytics.get_missing_value_summary(df)
                )
            except Exception as e:
                st.error(f"Missing-value analysis error: {e}")

        with tab2:
            st.subheader("Cleaning options")

            strategy = st.selectbox(
                "Missing value treatment",
                ["keep", "drop", "mean", "median", "mode"],
                key="cleaning_strategy"
            )

            remove_dupes = st.checkbox(
                "Remove duplicate rows",
                value=True
            )

            standardize = st.checkbox(
                "Standardize column names"
            )

            if st.button("Preview cleaning"):
                try:
                    cleaned = data_cleaning.clean_dataset(
                        df.copy(),
                        strategy=strategy
                    )

                    if remove_dupes:
                        cleaned = data_cleaning.remove_duplicates(cleaned)

                    if standardize:
                        cleaned = (
                            data_cleaning.standardize_column_names(cleaned)
                        )

                    if not isinstance(cleaned, pd.DataFrame):
                        raise TypeError(
                            "The cleaning module did not return a DataFrame."
                        )

                    st.session_state.cleaned_preview = cleaned

                    try:
                        st.session_state.cleaning_comparison = (
                            data_cleaning.compare_cleaning_results(
                                df, cleaned
                            )
                        )
                    except Exception:
                        st.session_state.cleaning_comparison = {
                            "Original rows": len(df),
                            "Cleaned rows": len(cleaned),
                            "Original columns": len(df.columns),
                            "Cleaned columns": len(cleaned.columns)
                        }

                    st.success("Cleaning preview generated.")

                except Exception as e:
                    st.error(f"Cleaning failed: {e}")

            cleaned = st.session_state.cleaned_preview

            if isinstance(cleaned, pd.DataFrame):
                st.subheader("Cleaned dataset preview")

                st.dataframe(
                    cleaned.head(50),
                    use_container_width=True
                )

                st.subheader("Before and after")
                safe_display(st.session_state.cleaning_comparison)

                if st.button("Apply cleaned dataset"):
                    st.session_state.dataset = cleaned
                    st.session_state.cleaned_preview = None
                    st.session_state.cleaning_comparison = None
                    st.success("Cleaned dataset is now active.")
                    st.rerun()

        with tab3:
            st.subheader("Quality summary")

            a, b = st.columns(2)
            a.metric("Missing cells", f"{df.isna().sum().sum():,}")
            b.metric("Duplicate rows", f"{df.duplicated().sum():,}")

            missing_data = (
                df.isna().sum()
                .rename("Missing Values")
                .reset_index()
            )
            missing_data.columns = ["Column", "Missing Values"]
            missing_data = missing_data[
                missing_data["Missing Values"] > 0
            ]

            if not missing_data.empty:
                fig = px.bar(
                    missing_data,
                    x="Column",
                    y="Missing Values",
                    template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("No missing values found.")


# ==========================================================
# 4. ANALYTICS STUDIO
# ==========================================================

elif page == "Analytics Studio":

    show_page_header(
        "DATA EXPLORATION",
        "Analytics Studio",
        "Choose a visualization, configure its columns and generate one chart at a time."
    )

    df = get_dataset()

    if df is None:
        show_no_dataset()

    else:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
        all_cols = df.columns.tolist()

        chart_options = [
            "Histogram", "Bar Chart", "Line Chart", "Pie Chart",
            "Scatter Plot", "Box Plot", "Correlation Heatmap",
            "Area Chart", "Violin Plot", "Treemap", "Funnel Chart",
            "Pair Plot"
        ]

        st.markdown("### Choose your chart")
        st.caption(
            "Select the visualization you want. Your chart will appear only "
            "after you click Generate Chart."
        )

        chart_type = st.selectbox(
            "Visualization type",
            chart_options,
            index=0,
            key="analytics_chart_type"
        )

        st.divider()
        st.markdown("### Configure chart")

        chart_fig = None
        can_generate = True

        if chart_type == "Histogram":
            if not numeric_cols:
                st.info("Histogram requires at least one numeric column.")
                can_generate = False
            else:
                c1, c2 = st.columns(2)
                with c1:
                    hist_column = st.selectbox(
                        "Numeric column", numeric_cols,
                        key="analytics_hist_column"
                    )
                with c2:
                    hist_bins = st.slider(
                        "Number of bins", 5, 60, 25,
                        key="analytics_hist_bins"
                    )

        elif chart_type == "Bar Chart":
            if not categorical_cols:
                st.info("Bar chart requires at least one categorical column.")
                can_generate = False
            else:
                c1, c2 = st.columns(2)
                with c1:
                    bar_x = st.selectbox(
                        "Category column", categorical_cols,
                        key="analytics_bar_x"
                    )
                with c2:
                    bar_y_options = ["Count of records"] + numeric_cols
                    bar_y = st.selectbox(
                        "Value column (optional)", bar_y_options,
                        key="analytics_bar_y"
                    )
                bar_agg = st.selectbox(
                    "Aggregation", ["Sum", "Mean", "Median"],
                    key="analytics_bar_agg",
                    disabled=(bar_y == "Count of records")
                )

        elif chart_type in ["Line Chart", "Area Chart"]:
            if not numeric_cols or not all_cols:
                st.info("This chart requires at least one numeric column.")
                can_generate = False
            else:
                c1, c2 = st.columns(2)
                with c1:
                    trend_x = st.selectbox(
                        "X-axis column", all_cols,
                        key="analytics_trend_x"
                    )
                with c2:
                    trend_y = st.selectbox(
                        "Y-axis (numeric)", numeric_cols,
                        key="analytics_trend_y"
                    )
                trend_color = st.selectbox(
                    "Color grouping (optional)", ["None"] + categorical_cols,
                    key="analytics_trend_color"
                )

        elif chart_type == "Pie Chart":
            if not categorical_cols:
                st.info("Pie chart requires at least one categorical column.")
                can_generate = False
            else:
                pie_column = st.selectbox(
                    "Category column", categorical_cols,
                    key="analytics_pie_column"
                )
                st.caption("The pie chart shows the record count for each category.")

        elif chart_type == "Scatter Plot":
            if len(numeric_cols) < 2:
                st.info("Scatter plot requires at least two numeric columns.")
                can_generate = False
            else:
                c1, c2 = st.columns(2)
                with c1:
                    scatter_x = st.selectbox(
                        "X-axis", numeric_cols,
                        key="analytics_scatter_x"
                    )
                with c2:
                    scatter_y_options = [c for c in numeric_cols if c != scatter_x]
                    scatter_y = st.selectbox(
                        "Y-axis", scatter_y_options,
                        key="analytics_scatter_y"
                    )
                scatter_color = st.selectbox(
                    "Color grouping (optional)", ["None"] + categorical_cols,
                    key="analytics_scatter_color"
                )

        elif chart_type in ["Box Plot", "Violin Plot"]:
            if not numeric_cols:
                st.info(f"{chart_type} requires at least one numeric column.")
                can_generate = False
            else:
                c1, c2 = st.columns(2)
                with c1:
                    distribution_y = st.selectbox(
                        "Numeric column", numeric_cols,
                        key="analytics_distribution_y"
                    )
                with c2:
                    distribution_x = st.selectbox(
                        "Group by (optional)", ["None"] + categorical_cols,
                        key="analytics_distribution_x"
                    )

        elif chart_type == "Correlation Heatmap":
            if len(numeric_cols) < 2:
                st.info("Correlation heatmap requires at least two numeric columns.")
                can_generate = False
            else:
                heatmap_columns = st.multiselect(
                    "Select numeric columns", numeric_cols,
                    default=numeric_cols[:min(8, len(numeric_cols))],
                    key="analytics_heatmap_columns"
                )
                if len(heatmap_columns) < 2:
                    st.warning("Select at least two numeric columns.")
                    can_generate = False

        elif chart_type == "Treemap":
            if not categorical_cols:
                st.info("Treemap requires at least one categorical column.")
                can_generate = False
            else:
                c1, c2 = st.columns(2)
                with c1:
                    tree_category = st.selectbox(
                        "Category / hierarchy column", categorical_cols,
                        key="analytics_tree_category"
                    )
                with c2:
                    tree_value = st.selectbox(
                        "Size by", ["Count of records"] + numeric_cols,
                        key="analytics_tree_value"
                    )

        elif chart_type == "Funnel Chart":
            if not categorical_cols:
                st.info("Funnel chart requires a categorical stage column.")
                can_generate = False
            else:
                funnel_stage = st.selectbox(
                    "Stage / category column", categorical_cols,
                    key="analytics_funnel_stage"
                )
                st.caption(
                    "Funnel stages are displayed by record count. Use a column "
                    "whose categories represent a meaningful sequence."
                )

        elif chart_type == "Pair Plot":
            if len(numeric_cols) < 2:
                st.info("Pair plot requires at least two numeric columns.")
                can_generate = False
            else:
                pair_columns = st.multiselect(
                    "Select numeric columns (2 to 5 recommended)",
                    numeric_cols,
                    default=numeric_cols[:min(4, len(numeric_cols))],
                    key="analytics_pair_columns"
                )
                if len(pair_columns) < 2:
                    st.warning("Select at least two numeric columns.")
                    can_generate = False

        if st.button(
            "Generate Chart",
            type="primary",
            disabled=not can_generate,
            use_container_width=True,
            key="generate_analytics_chart"
        ):
            try:
                with st.spinner(f"Generating {chart_type.lower()}..."):
                    if chart_type == "Histogram":
                        chart_fig = px.histogram(
                            df, x=hist_column, nbins=hist_bins, marginal="box",
                            template="plotly_white",
                            title=f"Distribution of {hist_column}"
                        )

                    elif chart_type == "Bar Chart":
                        if bar_y == "Count of records":
                            plot_data = (
                                df[bar_x].fillna("Missing").astype(str)
                                .value_counts().head(30)
                                .rename_axis(bar_x).reset_index(name="Record Count")
                            )
                            chart_fig = px.bar(
                                plot_data, x=bar_x, y="Record Count",
                                template="plotly_white",
                                title=f"Record count by {bar_x}"
                            )
                        else:
                            agg_map = {"Sum": "sum", "Mean": "mean", "Median": "median"}
                            plot_data = (
                                df.groupby(bar_x, dropna=False)[bar_y]
                                .agg(agg_map[bar_agg]).reset_index()
                                .sort_values(bar_y, ascending=False).head(30)
                            )
                            chart_fig = px.bar(
                                plot_data, x=bar_x, y=bar_y,
                                template="plotly_white",
                                title=f"{bar_agg} of {bar_y} by {bar_x}"
                            )

                    elif chart_type in ["Line Chart", "Area Chart"]:
                        plot_data = df[[trend_x, trend_y] + ([] if trend_color == "None" else [trend_color])].copy()
                        plot_data = plot_data.dropna(subset=[trend_x, trend_y])
                        plot_data = plot_data.sort_values(trend_x)
                        color_arg = None if trend_color == "None" else trend_color
                        if chart_type == "Line Chart":
                            chart_fig = px.line(
                                plot_data, x=trend_x, y=trend_y, color=color_arg,
                                markers=True, template="plotly_white",
                                title=f"{trend_y} across {trend_x}"
                            )
                        else:
                            chart_fig = px.area(
                                plot_data, x=trend_x, y=trend_y, color=color_arg,
                                template="plotly_white",
                                title=f"{trend_y} across {trend_x}"
                            )

                    elif chart_type == "Pie Chart":
                        plot_data = (
                            df[pie_column].fillna("Missing").astype(str)
                            .value_counts().head(15)
                            .rename_axis("Category").reset_index(name="Record Count")
                        )
                        chart_fig = px.pie(
                            plot_data, names="Category", values="Record Count",
                            hole=0.35, template="plotly_white",
                            title=f"Distribution of {pie_column}"
                        )

                    elif chart_type == "Scatter Plot":
                        color_arg = None if scatter_color == "None" else scatter_color
                        chart_fig = px.scatter(
                            df, x=scatter_x, y=scatter_y, color=color_arg,
                            opacity=0.75, template="plotly_white",
                            title=f"{scatter_y} vs {scatter_x}"
                        )

                    elif chart_type in ["Box Plot", "Violin Plot"]:
                        x_arg = None if distribution_x == "None" else distribution_x
                        if chart_type == "Box Plot":
                            chart_fig = px.box(
                                df, x=x_arg, y=distribution_y, points="outliers",
                                template="plotly_white",
                                title=f"Distribution of {distribution_y}"
                            )
                        else:
                            chart_fig = px.violin(
                                df, x=x_arg, y=distribution_y, box=True, points="outliers",
                                template="plotly_white",
                                title=f"Distribution of {distribution_y}"
                            )

                    elif chart_type == "Correlation Heatmap":
                        correlation = df[heatmap_columns].corr(numeric_only=True)
                        chart_fig = px.imshow(
                            correlation, text_auto=True, aspect="auto",
                            color_continuous_scale="Teal",
                            template="plotly_white",
                            title="Feature Correlation Heatmap"
                        )

                    elif chart_type == "Treemap":
                        if tree_value == "Count of records":
                            plot_data = (
                                df[tree_category].fillna("Missing").astype(str)
                                .value_counts().rename_axis(tree_category)
                                .reset_index(name="Record Count")
                            )
                            value_col = "Record Count"
                        else:
                            plot_data = (
                                df.groupby(tree_category, dropna=False)[tree_value]
                                .sum().reset_index()
                            )
                            value_col = tree_value
                        plot_data[tree_category] = plot_data[tree_category].astype(str)
                        chart_fig = px.treemap(
                            plot_data, path=[tree_category], values=value_col,
                            template="plotly_white",
                            title=f"{value_col} by {tree_category}"
                        )

                    elif chart_type == "Funnel Chart":
                        plot_data = (
                            df[funnel_stage].fillna("Missing").astype(str)
                            .value_counts().head(15)
                            .rename_axis("Stage").reset_index(name="Record Count")
                        )
                        chart_fig = px.funnel(
                            plot_data, x="Record Count", y="Stage",
                            template="plotly_white",
                            title=f"Record count by {funnel_stage}"
                        )

                    elif chart_type == "Pair Plot":
                        chart_fig = px.scatter_matrix(
                            df, dimensions=pair_columns,
                            template="plotly_white",
                            title="Pair Plot — Numeric Feature Relationships"
                        )
                        chart_fig.update_traces(diagonal_visible=False)

                    if chart_fig is None:
                        st.warning("The selected chart could not be generated.")
                    else:
                        chart_fig.update_layout(
                            height=520,
                            margin=dict(l=25, r=25, t=65, b=35),
                            title_x=0.02,
                            font=dict(family="Inter, sans-serif", color="#172B4D"),
                            paper_bgcolor="white",
                            plot_bgcolor="white"
                        )
                        st.session_state.analytics_generated_chart = chart_fig
                        st.session_state.analytics_generated_chart_name = chart_type
                        st.session_state.analytics_generated_chart_dataset = st.session_state.dataset_name

            except Exception as e:
                st.error(f"Chart generation failed: {e}")

        saved_chart = st.session_state.get("analytics_generated_chart")
        if saved_chart is not None:
            st.divider()
            st.markdown(
                f"### {st.session_state.get('analytics_generated_chart_name', 'Generated chart')}"
            )
            if st.session_state.get("analytics_generated_chart_dataset") != st.session_state.dataset_name:
                st.info("This chart was generated from the previously active dataset. Generate a new chart for the current dataset.")
            st.plotly_chart(
                saved_chart,
                use_container_width=True,
                key="analytics_generated_chart_display"
            )
            if st.button("Clear chart", key="clear_analytics_chart"):
                st.session_state.analytics_generated_chart = None
                st.session_state.analytics_generated_chart_name = None
                st.session_state.analytics_generated_chart_dataset = None
                st.rerun()

        st.divider()
        with st.expander("View numerical statistical summary"):
            if numeric_cols:
                st.dataframe(
                    df[numeric_cols].describe().T,
                    use_container_width=True
                )
            else:
                st.info("No numeric columns are available for statistical summary.")


# ==========================================================
# 5. AI & MACHINE LEARNING
# ==========================================================

elif page == "AI & Machine Learning":

    show_page_header(
        "INTELLIGENCE LAB",
        "AI & Machine Learning",
        "Local AI insights, predictive modelling and SQL assistance."
    )

    df = get_dataset()

    if df is None:
        show_no_dataset()

    else:
        tab1, tab2, tab3, tab4 = st.tabs([
            "AI Insights",
            "Machine Learning",
            "Anomaly Detection",
            "SQL Assistant"
        ])

        # --------------------------------------------------
        # AI INSIGHTS
        # --------------------------------------------------

        with tab1:
            st.subheader("AI-powered dataset insights")

            if st.button(
                "Generate AI Insights",
                key="generate_ai_button"
            ):
                try:
                    with st.spinner("Generating insights using local AI..."):
                        result = ai_engine.generate_ai_insights(df)

                    st.session_state.ai_insights = result
                    st.success("AI insights generated.")

                except Exception as e:
                    st.error(f"AI insight generation failed: {e}")

            if st.session_state.ai_insights is not None:
                st.markdown("### Generated insights")
                safe_display(st.session_state.ai_insights)

            st.divider()
            st.subheader("Ask questions about your dataset")

            question = st.text_input(
                "Enter your question",
                placeholder="Example: Which column has the highest average?",
                key="dataset_ai_question"
            )

            if st.button("Ask AI", key="ask_ai_button"):
                if question.strip():
                    try:
                        with st.spinner("Analysing your question..."):
                            answer = ai_engine.answer_dataset_question(
                                df, question
                            )

                        st.session_state.ai_answer = answer

                    except Exception as e:
                        st.error(f"AI question failed: {e}")
                else:
                    st.warning("Please enter a question.")

            if st.session_state.ai_answer is not None:
                st.markdown("### AI answer")
                safe_display(st.session_state.ai_answer)

            st.caption(
                "AI-generated interpretations can contain errors. "
                "Verify important findings against your dataset."
            )

        # --------------------------------------------------
        # MACHINE LEARNING
        # --------------------------------------------------

        with tab2:
            st.subheader("Supervised machine learning")

            if len(df.columns) < 2:
                st.warning(
                    "At least two columns are required for model training."
                )

            else:
                target = st.selectbox(
                    "Select target column",
                    df.columns.tolist(),
                    key="ml_target"
                )

                task = st.selectbox(
                    "Select problem type",
                    ["classification", "regression"],
                    key="ml_problem_type"
                )

                if st.button(
                    "Train Machine Learning Model",
                    key="train_model_button"
                ):
                    try:
                        with st.spinner("Training model..."):

                            result = call_compatible(
                                ml_engine.train_supervised_model,
                                {
                                    "df": df,
                                    "data": df,
                                    "target": target,
                                    "target_column": target,
                                    "target_col": target,
                                    "task": task,
                                    "task_type": task,
                                    "problem_type": task,
                                }
                            )

                        st.session_state.ml_results = result
                        st.success("Model training completed.")

                    except Exception as e:
                        st.error(f"Model training failed: {e}")

                if st.session_state.ml_results is not None:
                    st.subheader("Model results")
                    safe_display(st.session_state.ml_results)

        # --------------------------------------------------
        # ANOMALY DETECTION
        # --------------------------------------------------

        with tab3:
            st.subheader("Anomaly detection")

            st.write(
                "Identify unusual observations and patterns in your data."
            )

            if st.button(
                "Detect Anomalies",
                key="detect_anomalies_button"
            ):
                try:
                    with st.spinner("Detecting unusual patterns..."):
                        result = ml_engine.detect_anomalies(df)

                    st.session_state.anomaly_results = result
                    st.success("Anomaly detection completed.")

                except Exception as e:
                    st.error(f"Anomaly detection failed: {e}")

            if st.session_state.anomaly_results is not None:
                st.subheader("Detection results")
                safe_display(st.session_state.anomaly_results)

        # --------------------------------------------------
        # SQL ASSISTANT
        # --------------------------------------------------

        with tab4:
            st.subheader("AI SQL Assistant")

            sql_question = st.text_area(
                "Ask a question about your dataset",
                placeholder="Example: Show the top 10 records.",
                key="sql_natural_language"
            )

            if st.button(
                "Generate and Run SQL",
                key="run_sql_button"
            ):
                if sql_question.strip():
                    try:
                        with st.spinner("Generating and validating SQL..."):
                            result = sql_assistant.run_sql_assistant(
                                sql_question,
                                df
                            )

                        if isinstance(result, (tuple, list)):
                            query = result[0] if len(result) > 0 else None
                            query_result = (
                                result[1] if len(result) > 1 else None
                            )
                            error = result[2] if len(result) > 2 else None

                            st.session_state.sql_query = query
                            st.session_state.sql_result = query_result

                            if error:
                                st.error(str(error))

                        else:
                            st.session_state.sql_query = None
                            st.session_state.sql_result = result

                    except Exception as e:
                        st.error(f"SQL assistant failed: {e}")

                else:
                    st.warning("Please enter a question.")

            if st.session_state.sql_query:
                st.markdown("### Generated SQL")
                st.code(
                    str(st.session_state.sql_query),
                    language="sql"
                )

            if st.session_state.sql_result is not None:
                st.markdown("### Query results")
                safe_display(st.session_state.sql_result)

            st.caption(
                "Queries run on a temporary in-memory SQLite copy of the "
                "active dataset. Your MySQL database is not modified."
            )


# ==========================================================
# 6. REPORTS
# ==========================================================

elif page == "Reports":

    show_page_header(
        "REPORTING CENTRE",
        "Reports & Exports",
        "Download your data and review saved datasets."
    )

    df = get_dataset()

    tab1, tab2 = st.tabs([
        "Dataset Exports",
        "Database History"
    ])

    # ------------------------------------------------------
    # DATASET EXPORTS
    # ------------------------------------------------------

    with tab1:
        if df is None:
            show_no_dataset()

        else:
            st.subheader("Export active dataset")

            st.write(
                f"{len(df):,} records · {len(df.columns)} columns"
            )

            col1, col2 = st.columns(2)

            with col1:
                try:
                    csv_data = export_engine.export_csv(df)
                    download_button(
                        "Download CSV",
                        csv_data,
                        "datasense_dataset.csv",
                        "text/csv"
                    )
                except Exception as e:
                    st.error(f"CSV export failed: {e}")

                try:
                    excel_data = export_engine.export_excel(df)
                    download_button(
                        "Download Excel",
                        excel_data,
                        "datasense_dataset.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                except Exception as e:
                    st.error(f"Excel export failed: {e}")

                try:
                    json_data = export_engine.export_json(df)
                    download_button(
                        "Download JSON",
                        json_data,
                        "datasense_dataset.json",
                        "application/json"
                    )
                except Exception as e:
                    st.error(f"JSON export failed: {e}")

            with col2:
                try:
                    txt_data = export_engine.export_txt(df)
                    download_button(
                        "Download TXT",
                        txt_data,
                        "datasense_dataset.txt",
                        "text/plain"
                    )
                except Exception as e:
                    st.error(f"TXT export failed: {e}")

                try:
                    pdf_data = reporting.create_pdf_report(df)
                    download_button(
                        "Download PDF Report",
                        pdf_data,
                        "datasense_analysis_report.pdf",
                        "application/pdf"
                    )
                except Exception as e:
                    st.error(f"PDF report generation failed: {e}")

    # ------------------------------------------------------
    # DATABASE HISTORY
    # ------------------------------------------------------

    with tab2:
        st.subheader("Saved dataset history")

        try:
            history = database.get_dataset_history()

            if history is None:
                st.info("No saved dataset history found.")

            else:
                if not isinstance(history, pd.DataFrame):
                    history = pd.DataFrame(history)

                if history.empty:
                    st.info("No saved dataset history found.")

                else:
                    st.dataframe(
                        history,
                        use_container_width=True,
                        hide_index=True
                    )

                    if "dataset_id" in history.columns:
                        dataset_ids = history["dataset_id"].tolist()

                        selected_id = st.selectbox(
                            "Select a saved dataset",
                            dataset_ids,
                            key="saved_dataset_id"
                        )

                        if st.button(
                            "Load Selected Dataset",
                            key="restore_saved_dataset"
                        ):
                            try:
                                records = database.get_dataset_records(
                                    selected_id
                                )

                                if records is None:
                                    st.warning(
                                        "No records found for this dataset."
                                    )

                                else:
                                    if isinstance(records, pd.DataFrame):
                                        restored = records.copy()
                                    else:
                                        restored = pd.DataFrame(records)

                                    if restored.empty:
                                        st.warning(
                                            "The selected dataset is empty."
                                        )
                                    else:
                                        st.session_state.dataset = restored
                                        st.session_state.dataset_name = (
                                            f"Restored Dataset {selected_id}"
                                        )

                                        st.success(
                                            "Saved dataset loaded successfully."
                                        )
                                        st.rerun()

                            except Exception as e:
                                st.error(
                                    f"Unable to restore dataset: {e}"
                                )

                    else:
                        st.warning(
                            "The history result does not contain dataset_id."
                        )

        except Exception as e:
            st.error(f"Database history error: {e}")



# ==========================================================
# 7. AI-GENERATED EXECUTIVE DASHBOARD
# ==========================================================

elif page == "Executive Dashboard":

    show_page_header(
        "GENERATIVE BUSINESS INTELLIGENCE",
        "AI Auto Dashboard",
        "Upload a dataset and let local AI design a tailored executive dashboard automatically."
    )

    df = get_dataset()

    if df is None or df.empty:
        show_no_dataset()
    else:
        try:
            _dataset_content_hash = pd.util.hash_pandas_object(df, index=True).values.tobytes()
        except Exception:
            _dataset_content_hash = df.to_csv(index=True).encode("utf-8", errors="replace")
        _dataset_meta = repr((
            str(st.session_state.get("dataset_name") or "dataset"),
            len(df), tuple(map(str, df.columns)), tuple(map(str, df.dtypes))
        )).encode("utf-8")
        dataset_signature = hashlib.sha256(_dataset_meta + _dataset_content_hash).hexdigest()

        def _build_dashboard_spec(frame):
            numeric = frame.select_dtypes(include=np.number).columns.tolist()
            categorical = [
                c for c in frame.columns
                if c not in numeric and frame[c].nunique(dropna=True) <= 50
            ]
            date_cols = []
            for c in frame.columns:
                if c in numeric:
                    continue
                try:
                    parsed = pd.to_datetime(frame[c], errors="coerce")
                    if parsed.notna().mean() >= 0.75:
                        date_cols.append(c)
                except Exception:
                    pass
            profile = {
                "rows": int(len(frame)),
                "columns": [{
                    "name": str(c),
                    "dtype": str(frame[c].dtype),
                    "unique": int(frame[c].nunique(dropna=True)),
                    "missing": int(frame[c].isna().sum()),
                    "sample_values": [str(v)[:60] for v in frame[c].dropna().head(3).tolist()]
                } for c in frame.columns[:35]],
                "numeric_columns": [str(c) for c in numeric[:20]],
                "categorical_columns": [str(c) for c in categorical[:20]],
                "date_columns": [str(c) for c in date_cols[:10]],
            }
            prompt = f'''You are an expert business intelligence dashboard designer. Design a concise, attractive executive dashboard for this dataset. Return ONLY valid JSON, no markdown fences.
Dataset profile: {json.dumps(profile, default=str)}
Required JSON schema:
{{"dashboard_title":"short meaningful title","subtitle":"one sentence","executive_summary":"2-3 concise sentences grounded only in available columns","kpis":[{{"column":"exact column name or __rows__","aggregation":"mean|sum|median|count|nunique|max|min","label":"short KPI label"}}],"charts":[{{"type":"histogram|bar|box|scatter|line|pie","x":"exact column name","y":"exact numeric column name or empty string","color":"exact categorical column name or empty string","title":"chart title","reason":"one sentence why this chart matters"}}],"recommendations":["specific data-grounded recommendation"]}}
Rules: select 3-5 KPIs and 2-4 charts; only use exact existing column names; do not invent data or claim causation; prefer meaningful charts for this dataset; use histogram for a useful numeric distribution, bar/pie for categorical composition, scatter for relationships between two numeric columns, line only when a date/time column exists; do not repeat the same chart idea; max 3 recommendations.'''
            raw = ai_engine.ask_local_ai(prompt, max_tokens=650)
            raw_text = raw if isinstance(raw, str) else str(raw)
            match = re.search(r'\{.*\}', raw_text, flags=re.S)
            if not match:
                raise ValueError("Local AI did not return a readable dashboard specification. Please try again.")
            spec = json.loads(match.group(0))
            # Validate and constrain AI choices against the real dataframe.
            valid_cols = set(map(str, frame.columns))
            clean_kpis = []
            for item in spec.get("kpis", [])[:5]:
                if not isinstance(item, dict):
                    continue
                col = str(item.get("column", ""))
                agg = str(item.get("aggregation", "mean")).lower()
                if col == "__rows__" or col in valid_cols:
                    if agg not in {"mean", "sum", "median", "count", "nunique", "max", "min"}:
                        agg = "mean"
                    clean_kpis.append({"column": col, "aggregation": agg, "label": str(item.get("label") or col)[:40]})
            clean_charts = []
            for item in spec.get("charts", [])[:4]:
                if not isinstance(item, dict):
                    continue
                typ = str(item.get("type", "")).lower()
                x, y, color = str(item.get("x", "")), str(item.get("y", "")), str(item.get("color", ""))
                if typ not in {"histogram", "bar", "box", "scatter", "line", "pie"} or x not in valid_cols:
                    continue
                if y and y not in valid_cols:
                    y = ""
                if color and color not in valid_cols:
                    color = ""
                if typ in {"scatter", "line"} and (not y or x == y):
                    continue
                if typ in {"bar", "pie"} and x not in categorical and typ == "pie":
                    continue
                clean_charts.append({"type": typ, "x": x, "y": y, "color": color,
                                     "title": str(item.get("title") or f"{typ.title()} of {x}")[:80],
                                     "reason": str(item.get("reason") or "Selected by AI based on the dataset structure.")[:180]})
            if not clean_kpis:
                clean_kpis = [{"column": "__rows__", "aggregation": "count", "label": "Total records"}]
                if numeric:
                    clean_kpis.extend([{"column": c, "aggregation": "mean", "label": f"Average {c}"} for c in numeric[:3]])
            if not clean_charts:
                if numeric:
                    clean_charts.append({"type": "histogram", "x": str(numeric[0]), "y": "", "color": "", "title": f"Distribution of {numeric[0]}", "reason": "Shows the spread of a key numerical measure."})
                elif categorical:
                    clean_charts.append({"type": "bar", "x": str(categorical[0]), "y": "", "color": "", "title": f"Records by {categorical[0]}", "reason": "Shows the most common categories."})
            spec["kpis"] = clean_kpis
            spec["charts"] = clean_charts
            spec["recommendations"] = [str(x)[:220] for x in spec.get("recommendations", [])[:3]]
            return spec

        # Automatically generate the dashboard on first visit and whenever
        # the active dataset content changes.
        if st.session_state.get("ai_dashboard_signature") != dataset_signature:
            st.session_state.ai_dashboard_spec = None
            with st.spinner("Local AI is analysing your dataset and designing the executive dashboard..."):
                try:
                    st.session_state.ai_dashboard_spec = _build_dashboard_spec(df)
                    st.session_state.ai_dashboard_mode = "AI-generated"
                    st.session_state.ai_dashboard_error = None
                except Exception as ai_error:
                    # Reliable fallback: dashboard remains available if Ollama is offline.
                    fallback_numeric = df.select_dtypes(include=np.number).columns.tolist()
                    fallback_categorical = [
                        c for c in df.columns
                        if c not in fallback_numeric and df[c].nunique(dropna=True) <= 50
                    ]
                    fallback_kpis = [
                        {"column": "__rows__", "aggregation": "count", "label": "Total records"}
                    ]
                    if fallback_numeric:
                        fallback_kpis.append({
                            "column": str(fallback_numeric[0]),
                            "aggregation": "mean",
                            "label": f"Average {fallback_numeric[0]}"
                        })
                        fallback_kpis.append({
                            "column": str(fallback_numeric[0]),
                            "aggregation": "max",
                            "label": f"Highest {fallback_numeric[0]}"
                        })
                    if fallback_categorical:
                        fallback_kpis.append({
                            "column": str(fallback_categorical[0]),
                            "aggregation": "nunique",
                            "label": f"Unique {fallback_categorical[0]}"
                        })
                    fallback_charts = []
                    if fallback_numeric:
                        fallback_charts.append({
                            "type": "histogram", "x": str(fallback_numeric[0]),
                            "y": "", "color": "",
                            "title": f"Distribution of {fallback_numeric[0]}",
                            "reason": "Shows the spread and concentration of this numeric field."
                        })
                    if fallback_categorical:
                        fallback_charts.append({
                            "type": "bar", "x": str(fallback_categorical[0]),
                            "y": "", "color": "",
                            "title": f"Records by {fallback_categorical[0]}",
                            "reason": "Highlights the most frequent categories."
                        })
                    st.session_state.ai_dashboard_spec = {
                        "dashboard_title": "Dataset Executive Overview",
                        "subtitle": "An automatic overview based on the active dataset.",
                        "executive_summary": (
                            f"This dataset contains {len(df):,} records and {len(df.columns)} columns. "
                            "The dashboard highlights available numeric and categorical fields."
                        ),
                        "kpis": fallback_kpis[:5],
                        "charts": fallback_charts[:4],
                        "recommendations": [
                            "Review missing values before relying on the dataset for important decisions.",
                            "Validate notable patterns against the underlying records."
                        ]
                    }
                    st.session_state.ai_dashboard_mode = "Automatic fallback"
                    st.session_state.ai_dashboard_error = str(ai_error)
                st.session_state.ai_dashboard_signature = dataset_signature

        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("### Your dataset, interpreted by AI")
        st.write("Your dashboard is generated automatically from the active dataset. You can regenerate the AI layout whenever you want.")
        generate_col, status_col = st.columns([1, 2])
        with generate_col:
            generate_dashboard = st.button("↻ Regenerate with AI", type="primary", use_container_width=True, key="generate_ai_dashboard")
        with status_col:
            if st.session_state.get("ai_dashboard_spec") is not None:
                st.success("AI dashboard is ready for the active dataset.")
            else:
                st.caption("AI selects the KPIs, chart types and narrative; Python calculates the actual metric values.")
        st.markdown("</div>", unsafe_allow_html=True)

        if generate_dashboard:
            try:
                with st.spinner("Local AI is analysing your dataset and designing the dashboard..."):
                    st.session_state.ai_dashboard_spec = _build_dashboard_spec(df)
                    st.session_state.ai_dashboard_signature = dataset_signature
                st.success("Your AI-generated dashboard is ready.")
            except Exception as e:
                st.error(f"AI dashboard generation failed: {e}")

        spec = st.session_state.get("ai_dashboard_spec")
        if spec:
            st.markdown(
                f"<div class='dashboard-hero'><div class='dashboard-tag'>DATASENSE AI · EXECUTIVE INTELLIGENCE</div>"
                f"<h2>{html.escape(str(spec.get('dashboard_title') or 'Executive Overview'))}</h2>"
                f"<p>{html.escape(str(spec.get('subtitle') or 'Automatically designed for your dataset.'))}</p></div>",
                unsafe_allow_html=True
            )
            st.caption(
                f"Dataset: {st.session_state.get('dataset_name') or 'Active dataset'} · "
                f"{len(df):,} records · {len(df.columns)} columns"
            )
            if st.session_state.get("ai_dashboard_mode") == "Automatic fallback":
                st.info("The dashboard was created from your dataset structure because the local AI response was unavailable. Metrics and charts are still calculated from your data.")
                if st.session_state.get("ai_dashboard_error"):
                    with st.expander("AI generation detail"):
                        st.caption(str(st.session_state["ai_dashboard_error"])[:500])
            else:
                st.success("AI dashboard generated for this dataset.")
            st.markdown("<div class='dashboard-section-head'>Executive summary</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='dashboard-note'>{html.escape(str(spec.get('executive_summary') or 'AI has selected the most relevant metrics and visualisations for this dataset.'))}</div>",
                unsafe_allow_html=True
            )
            st.markdown("<div class='dashboard-section-head'>Key performance indicators</div>", unsafe_allow_html=True)

            # KPI calculations are always performed by pandas, never generated by the LLM.
            kpis = spec.get("kpis", [])
            kpi_cols = st.columns(min(max(len(kpis), 1), 5))
            for i, item in enumerate(kpis):
                col_name, agg = item["column"], item["aggregation"]
                if col_name == "__rows__":
                    value = len(df)
                else:
                    series = df[col_name]
                    if agg in {"mean", "sum", "median", "max", "min"}:
                        series = pd.to_numeric(series, errors="coerce").dropna()
                    try:
                        value = {
                            "mean": lambda: series.mean(), "sum": lambda: series.sum(),
                            "median": lambda: series.median(), "count": lambda: series.count(),
                            "nunique": lambda: series.nunique(), "max": lambda: series.max(),
                            "min": lambda: series.min()
                        }[agg]()
                    except Exception:
                        value = series.count()
                if isinstance(value, (float, np.floating)):
                    display_value = f"{value:,.2f}" if np.isfinite(value) else "—"
                else:
                    display_value = f"{value:,}" if isinstance(value, (int, np.integer)) else str(value)
                kpi_cols[i % len(kpi_cols)].markdown(
                    f"<div class='dashboard-kpi'><div class='dashboard-kpi-label'>{html.escape(str(item['label']))}</div>"
                    f"<div class='dashboard-kpi-value'>{html.escape(display_value)}</div></div>",
                    unsafe_allow_html=True
                )

            st.divider()
            st.markdown("#### AI-selected visual analysis")
            chart_specs = spec.get("charts", [])
            for idx in range(0, len(chart_specs), 2):
                pair = st.columns(2)
                for offset, chart_spec in enumerate(chart_specs[idx:idx+2]):
                    with pair[offset]:
                        typ, x, y, color = chart_spec["type"], chart_spec["x"], chart_spec["y"], chart_spec["color"]
                        try:
                            if typ == "histogram":
                                fig = px.histogram(df, x=x, color=color or None, nbins=20, title=chart_spec["title"])
                            elif typ == "bar":
                                if y:
                                    plot_df = df.groupby(x, dropna=False)[y].mean(numeric_only=True).reset_index()
                                    fig = px.bar(plot_df, x=x, y=y, title=chart_spec["title"], color=color or None)
                                else:
                                    counts = df[x].fillna("Missing").astype(str).value_counts().head(15).rename_axis(x).reset_index(name="Records")
                                    fig = px.bar(counts, x=x, y="Records", title=chart_spec["title"])
                            elif typ == "box":
                                fig = px.box(df, x=x if x in categorical else None, y=x if x in numeric else (y or None), color=color or None, title=chart_spec["title"])
                            elif typ == "scatter":
                                fig = px.scatter(df, x=x, y=y, color=color or None, title=chart_spec["title"], trendline=None)
                            elif typ == "line":
                                plot_df = df[[x, y]].copy()
                                plot_df[x] = pd.to_datetime(plot_df[x], errors="coerce") if x not in numeric else plot_df[x]
                                plot_df = plot_df.dropna().sort_values(x)
                                fig = px.line(plot_df, x=x, y=y, title=chart_spec["title"])
                            else:  # pie
                                counts = df[x].fillna("Missing").astype(str).value_counts().head(10).rename_axis(x).reset_index(name="Records")
                                fig = px.pie(counts, names=x, values="Records", hole=0.48, title=chart_spec["title"])
                            fig.update_layout(template="plotly_white", height=360, margin=dict(l=15, r=15, t=55, b=20), font=dict(family="Inter, sans-serif", color="#172B4D"))
                            st.plotly_chart(fig, use_container_width=True, key=f"ai_auto_chart_{idx+offset}")
                            st.caption(chart_spec.get("reason", "AI-selected visualisation."))
                        except Exception as chart_error:
                            st.info(f"This AI-selected chart could not be rendered for the current data: {chart_error}")

            recommendations = spec.get("recommendations", [])
            if recommendations:
                st.divider()
                st.markdown("#### AI recommendations")
                for rec in recommendations:
                    st.markdown(f"- {rec}")

            st.divider()
            st.markdown("#### Download your generated dashboard")
            try:
                import plotly.io as pio
                plot_html = []
                for idx, chart_spec in enumerate(chart_specs):
                    typ, x, y, color = chart_spec["type"], chart_spec["x"], chart_spec["y"], chart_spec["color"]
                    try:
                        if typ == "histogram":
                            fig = px.histogram(df, x=x, color=color or None, nbins=20, title=chart_spec["title"])
                        elif typ == "scatter":
                            fig = px.scatter(df, x=x, y=y, color=color or None, title=chart_spec["title"])
                        elif typ == "line":
                            temp = df[[x, y]].dropna().sort_values(x)
                            fig = px.line(temp, x=x, y=y, title=chart_spec["title"])
                        elif typ == "box":
                            fig = px.box(df, x=x if x in categorical else None, y=x if x in numeric else (y or None), color=color or None, title=chart_spec["title"])
                        elif typ == "pie":
                            temp = df[x].fillna("Missing").astype(str).value_counts().head(10).rename_axis(x).reset_index(name="Records")
                            fig = px.pie(temp, names=x, values="Records", title=chart_spec["title"], hole=0.45)
                        else:
                            temp = df[x].fillna("Missing").astype(str).value_counts().head(15).rename_axis(x).reset_index(name="Records")
                            fig = px.bar(temp, x=x, y="Records", title=chart_spec["title"])
                        fig.update_layout(template="plotly_white", height=380)
                        plot_html.append(pio.to_html(fig, full_html=False, include_plotlyjs="cdn" if idx == 0 else False))
                    except Exception:
                        continue
                safe_title = html.escape(str(spec.get("dashboard_title") or "AI Dashboard"))
                safe_summary = html.escape(str(spec.get("executive_summary") or ""))
                kpi_html_parts = []
                for item in kpis:
                    export_col, export_agg = item["column"], item["aggregation"]
                    if export_col == "__rows__":
                        export_value = len(df)
                    else:
                        export_series = df[export_col]
                        if export_agg in {"mean", "sum", "median", "max", "min"}:
                            export_series = pd.to_numeric(export_series, errors="coerce").dropna()
                        export_functions = {
                            "mean": lambda: export_series.mean(),
                            "sum": lambda: export_series.sum(),
                            "median": lambda: export_series.median(),
                            "count": lambda: export_series.count(),
                            "nunique": lambda: export_series.nunique(),
                            "max": lambda: export_series.max(),
                            "min": lambda: export_series.min()
                        }
                        try:
                            export_value = export_functions[export_agg]()
                        except Exception:
                            export_value = export_series.count()
                    if isinstance(export_value, (float, np.floating)):
                        export_display = f"{export_value:,.2f}" if np.isfinite(export_value) else "—"
                    elif isinstance(export_value, (int, np.integer)):
                        export_display = f"{export_value:,}"
                    else:
                        export_display = str(export_value)
                    kpi_html_parts.append(
                        f"<div class='kpi'><span>{html.escape(str(item['label']))}</span>"
                        f"<strong>{html.escape(export_display)}</strong></div>"
                    )
                kpi_html = "".join(kpi_html_parts)
                dashboard_html = f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{safe_title}</title><style>body{{margin:0;background:#f4f7fb;color:#172b4d;font:15px Arial,sans-serif}}main{{max-width:1250px;margin:35px auto;padding:0 22px}}.panel{{background:white;border:1px solid #e4eaf1;border-radius:16px;padding:24px;margin:18px 0;box-shadow:0 5px 20px #172b4d0a}}h1{{margin-bottom:8px}}.muted{{color:#718096}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}}.kpi{{background:#f5f8fb;border-radius:12px;padding:17px}}.kpi span{{display:block;color:#718096;font-size:12px}}.kpi strong{{display:block;font-size:25px;margin-top:8px}}li{{margin:9px 0}}</style></head><body><main><div class="panel"><div class="muted">DATASENSE AI · AI-GENERATED REPORT</div><h1>{safe_title}</h1><p class="muted">{html.escape(str(st.session_state.get('dataset_name') or 'Uploaded dataset'))} · {len(df):,} records · {len(df.columns)} columns</p><h3>Executive summary</h3><p>{safe_summary}</p><div class="kpis">{kpi_html}</div></div>{''.join(plot_html)}<div class="panel"><h2>AI recommendations</h2><ul>{''.join([f'<li>{html.escape(x)}</li>' for x in recommendations])}</ul></div></main></body></html>'''
                st.download_button("Download interactive AI dashboard (HTML)", dashboard_html.encode("utf-8"), "datasense_ai_dashboard.html", "text/html", use_container_width=True)
            except Exception as e:
                st.warning(f"HTML dashboard export could not be prepared: {e}")

            try:
                from reportlab.lib import colors
                from reportlab.lib.pagesizes import A4
                from reportlab.lib.styles import getSampleStyleSheet
                from reportlab.lib.units import mm
                from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
                pdf_buffer = BytesIO()
                doc = SimpleDocTemplate(pdf_buffer, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm, topMargin=15*mm, bottomMargin=15*mm)
                styles = getSampleStyleSheet()
                story = [Paragraph(html.escape(str(spec.get("dashboard_title") or "AI Executive Dashboard")), styles["Title"]),
                         Paragraph(html.escape(str(st.session_state.get("dataset_name") or "Uploaded dataset")), styles["Normal"]),
                         Spacer(1, 7*mm), Paragraph("Executive summary", styles["Heading2"]),
                         Paragraph(html.escape(str(spec.get("executive_summary") or "")), styles["BodyText"]), Spacer(1, 5*mm)]
                kpi_rows = [["Metric", "Value"]]
                for item in kpis:
                    col_name, agg = item["column"], item["aggregation"]
                    if col_name == "__rows__": val = len(df)
                    else:
                        ser = df[col_name]
                        if agg in {"mean", "sum", "median", "max", "min"}: ser = pd.to_numeric(ser, errors="coerce")
                        val = getattr(ser, agg)() if agg in {"mean", "sum", "median", "count", "nunique", "max", "min"} else ser.count()
                    kpi_rows.append([item["label"], f"{val:,.2f}" if isinstance(val, (float, np.floating)) else str(val)])
                table = Table(kpi_rows, colWidths=[75*mm, 75*mm])
                table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#172B4D")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#D8E1EA")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F3F7FA")]),("PADDING",(0,0),(-1,-1),8)]))
                story += [table, Spacer(1, 6*mm), Paragraph("AI recommendations", styles["Heading2"])]
                story += [Paragraph("• " + html.escape(x), styles["BodyText"]) for x in recommendations]
                doc.build(story)
                st.download_button("Download AI executive summary (PDF)", pdf_buffer.getvalue(), "datasense_ai_executive_summary.pdf", "application/pdf", use_container_width=True)
            except Exception as e:
                st.warning(f"PDF export could not be prepared: {e}")

            try:
                excel_data = export_engine.export_excel(df)
                st.download_button("Download supporting dataset (Excel)", excel_data, "datasense_ai_dashboard_data.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
            except Exception as e:
                st.warning(f"Excel export unavailable: {e}")
        else:
            st.info("Click **Generate AI Dashboard** to let your local AI model design the executive view for this dataset.")


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#8290A5;
    font-size:12px;
    padding:10px;
">
    DataSense AI · Intelligent Analytics Platform · Version 2.0
    <br>
    Python · MySQL · Machine Learning · Local Generative AI
</div>
""", unsafe_allow_html=True)