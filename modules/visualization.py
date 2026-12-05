
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


BACKGROUND = "#FFFFFF"
TEXT_COLOR = "#25334A"
GRID_COLOR = "#E9EEF5"

PALETTE = [
    "#16A6A1",
    "#4169E1",
    "#8B5CF6",
    "#F59E0B",
    "#E76F51",
    "#64748B"
]


def apply_theme(fig, title=None, height=390):
    fig.update_layout(
        title=dict(
            text=title or "",
            font=dict(size=17, color=TEXT_COLOR)
        ),
        height=height,
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font=dict(
            family="Arial",
            size=12,
            color=TEXT_COLOR
        ),
        margin=dict(l=35, r=25, t=65, b=40),
        colorway=PALETTE,
        legend=dict(
            bgcolor="rgba(255,255,255,0)",
            borderwidth=0
        ),
        hoverlabel=dict(
            bgcolor="#172B4D",
            font_color="#FFFFFF"
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=GRID_COLOR
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        zeroline=False
    )

    return fig


def create_histogram(df, column, bins=30):
    if column not in df.columns:
        return None

    values = pd.to_numeric(df[column], errors="coerce").dropna()

    if values.empty:
        return None

    fig = px.histogram(
        x=values,
        nbins=bins,
        color_discrete_sequence=[PALETTE[0]],
        labels={"x": column, "count": "Frequency"}
    )

    return apply_theme(
        fig,
        f"Distribution of {column}"
    )


def create_bar_chart(df, x, y, title=None):
    if x not in df.columns or y not in df.columns:
        return None

    data = df[[x, y]].dropna()

    if data.empty:
        return None

    fig = px.bar(
        data,
        x=x,
        y=y,
        color_discrete_sequence=[PALETTE[0]],
        text_auto=".2s"
    )

    fig.update_traces(
        marker_line_width=0,
        textposition="outside"
    )

    return apply_theme(
        fig,
        title or f"{y} by {x}"
    )


def create_scatter_plot(df, x, y, color=None):
    if x not in df.columns or y not in df.columns:
        return None

    if color not in df.columns if color else False:
        color = None

    data = df.copy()

    data[x] = pd.to_numeric(data[x], errors="coerce")
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=[x, y])

    if data.empty:
        return None

    fig = px.scatter(
        data,
        x=x,
        y=y,
        color=color,
        color_discrete_sequence=PALETTE,
        opacity=0.8
    )

    fig.update_traces(marker=dict(size=9))

    return apply_theme(
        fig,
        f"{y} vs {x}"
    )


def create_box_plot(df, column, category=None):
    if column not in df.columns:
        return None

    if category and category not in df.columns:
        category = None

    data = df.copy()
    data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=[column])

    if data.empty:
        return None

    fig = px.box(
        data,
        x=category,
        y=column,
        color=category,
        color_discrete_sequence=PALETTE,
        points="outliers"
    )

    return apply_theme(
        fig,
        f"Distribution and outliers: {column}"
    )


def create_correlation_heatmap(df):
    numeric = df.select_dtypes(include=np.number)

    if numeric.shape[1] < 2:
        return None

    correlation = numeric.corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=correlation.columns,
            y=correlation.columns,
            colorscale=[
                [0, "#E76F51"],
                [0.5, "#FFFFFF"],
                [1, "#16A6A1"]
            ],
            zmin=-1,
            zmax=1,
            text=np.round(correlation.values, 2),
            texttemplate="%{text}",
            hovertemplate=(
                "%{x} vs %{y}<br>"
                "Correlation: %{z:.2f}<extra></extra>"
            )
        )
    )

    return apply_theme(
        fig,
        "Correlation Analysis",
        height=480
    )


def create_pie_chart(df, column):
    if column not in df.columns:
        return None

    counts = (
        df[column]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .head(10)
    )

    if counts.empty:
        return None

    fig = px.pie(
        names=counts.index,
        values=counts.values,
        hole=0.48,
        color_discrete_sequence=PALETTE
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    return apply_theme(
        fig,
        f"Category Distribution: {column}"
    )


def create_line_chart(df, x, y):
    if x not in df.columns or y not in df.columns:
        return None

    data = df[[x, y]].dropna().copy()

    if data.empty:
        return None

    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=[y]).sort_values(x)

    if data.empty:
        return None

    fig = px.line(
        data,
        x=x,
        y=y,
        markers=True,
        color_discrete_sequence=[PALETTE[0]]
    )

    fig.update_traces(line=dict(width=3))

    return apply_theme(
        fig,
        f"{y} Trend"
    )
