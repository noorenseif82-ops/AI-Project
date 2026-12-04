"""
Visualizations for TechBridge.

Two families of charts:

* **Catalog charts (Matplotlib / Seaborn)** — exploratory analysis of the CS course catalog:
  courses by difficulty level and top course providers. Each ``plot_*`` function returns a
  ``matplotlib.figure.Figure`` (never calls ``plt.show()``) so it works in Streamlit,
  notebooks and scripts.
* **Profile "My Progress" charts (Plotly)** — interactive charts built from a user's live
  activity. The ``progress_*`` functions turn database rows into tidy DataFrames (easy to
  test); the ``*_figure`` functions turn those into Plotly figures. Plotly is imported only
  when a figure is built, so the rest of the project does not depend on it.

Colours: calm academic tones. Interaction types keep the same colour everywhere
(ratings = slate blue, comments = warm amber, bookmarks = sage green; validated for
colour-blind separation), and single-series charts take the accent colour of the user's
active mode (Consumer = slate blue, Producer = deep green).
"""

from __future__ import annotations

import logging
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless-safe; Streamlit renders figures itself

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

logger = logging.getLogger("src.eda_visualizer")

LEVEL_ORDER = ["Beginner", "Intermediate", "Advanced", "Mixed"]

# Calm academic palette shared by both chart families.
INK = "#1E293B"          # deep charcoal text
MUTED = "#64748B"        # secondary text
GRID = "#E2E8F0"         # light dividers
CONSUMER_ACCENT = "#3B6E8C"
PRODUCER_ACCENT = "#2D6A4F"

# Light/dark steps for the catalog charts (backgrounds are transparent in both).
MPL_THEMES = {
    "light": {"bar": CONSUMER_ACCENT, "text": INK, "muted": MUTED, "grid": GRID,
              "export_background": "#FFFFFF"},
    "dark": {"bar": "#6A9CBB", "text": "#F1F5F9", "muted": "#A3B1C2", "grid": "#334155",
             "export_background": "#0F172A"},
}
TRANSPARENT = "none"   # figures blend into the app's own background


def _mpl_theme(dark: bool) -> dict[str, str]:
    return MPL_THEMES["dark" if dark else "light"]


# =============================================================================
# Catalog charts (Matplotlib / Seaborn)
# =============================================================================

def _new_figure(width: float, height: float) -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(TRANSPARENT)
    return fig, ax


def _style_axes(ax: plt.Axes, value_axis: str, theme: dict[str, str]) -> None:
    """Shared, recessive axis style (grid on the value axis only)."""
    ax.set_facecolor(TRANSPARENT)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], labelsize=9, length=0)
    ax.grid(axis=value_axis, color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(theme["muted"])
    ax.yaxis.label.set_color(theme["muted"])


def _empty_figure(message: str, dark: bool = False) -> Figure:
    """A placeholder figure used when there is nothing to plot."""
    theme = _mpl_theme(dark)
    fig, ax = _new_figure(7, 3)
    ax.set_facecolor(TRANSPARENT)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", color=theme["muted"], fontsize=11)
    return fig


def get_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers for the app (course, provider and skill counts, average rating)."""
    skills = {s.strip().lower() for cell in df.get("skills", []) for s in str(cell).split(",") if s.strip()}
    rating = pd.to_numeric(df.get("rating", pd.Series(dtype=float)), errors="coerce")
    return {
        "total_courses": int(len(df)),
        "providers": int(df["provider"].nunique()) if "provider" in df else 0,
        "unique_skills": len(skills),
        "avg_rating": round(float(rating.mean()), 2) if rating.notna().any() else None,
    }


def plot_level_distribution(df: pd.DataFrame, dark: bool = False) -> Figure:
    """Bar chart: number of CS courses per difficulty level (fixed level order)."""
    if df.empty or "level" not in df:
        return _empty_figure("No courses to display", dark)
    theme = _mpl_theme(dark)
    counts = df["level"].value_counts().reindex(LEVEL_ORDER, fill_value=0)
    fig, ax = _new_figure(7, 4)
    sns.barplot(saturation=1, x=counts.index, y=counts.values, color=theme["bar"], width=0.55, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v}", ha="center", va="bottom", fontsize=9, color=theme["text"], fontweight="bold")
    ax.set_title("CS courses by difficulty level", loc="left", fontsize=12, fontweight="bold",
                 color=theme["text"])
    ax.set_xlabel("")
    ax.set_ylabel("Number of courses")
    _style_axes(ax, "y", theme)
    fig.tight_layout()
    return fig


def plot_top_providers(df: pd.DataFrame, top_n: int = 10, dark: bool = False) -> Figure:
    """Horizontal bar chart: providers offering the most CS courses."""
    if df.empty or "provider" not in df:
        return _empty_figure("No providers to display", dark)
    theme = _mpl_theme(dark)
    counts = df["provider"].value_counts().head(top_n)
    fig, ax = _new_figure(7, 0.42 * len(counts) + 1.2)
    sns.barplot(saturation=1, x=counts.values, y=counts.index, color=theme["bar"], orient="h", ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {v}", va="center", fontsize=9, color=theme["text"])
    ax.set_title(f"Top {len(counts)} course providers", loc="left", fontsize=12, fontweight="bold",
                 color=theme["text"])
    ax.set_xlabel("Number of CS courses")
    ax.set_ylabel("")
    _style_axes(ax, "x", theme)
    fig.tight_layout()
    return fig


def figure_to_png(fig: Figure, dpi: int = 150) -> bytes:
    """Render a figure to transparent PNG bytes (cacheable in Streamlit) and free its memory."""
    import io

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return buffer.getvalue()


CATALOG_CHARTS = ("levels", "providers")


def catalog_figure(chart: str, df: pd.DataFrame, config: dict[str, Any], dark: bool = False) -> Figure:
    """One of the catalog charts by name: ``levels`` or ``providers``."""
    if chart == "levels":
        return plot_level_distribution(df, dark)
    if chart == "providers":
        return plot_top_providers(df, config.get("app", {}).get("top_providers_n", 10), dark)
    raise ValueError(f"Unknown chart {chart!r}; expected one of {CATALOG_CHARTS}")


def save_all_figures(df: pd.DataFrame, output_dir: str, top_n: int = 10, dark: bool = False) -> list[str]:
    """Render the catalog charts to PNG files in ``output_dir`` (handy for reports)."""
    from pathlib import Path

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures = {
        "level_distribution.png": plot_level_distribution(df, dark),
        "top_providers.png": plot_top_providers(df, top_n, dark),
    }
    paths = []
    for name, fig in figures.items():
        path = out / name
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_mpl_theme(dark)["export_background"])
        plt.close(fig)
        paths.append(str(path))
    logger.info("Saved %d catalog figures to %s", len(paths), out)
    return paths


# =============================================================================
# Profile "My Progress" — data preparation (pure pandas, tested)
# =============================================================================

INTERACTION_LABELS = {"rating": "Ratings", "comment": "Comments", "bookmark": "Bookmarks"}
INTERACTION_ORDER = ["Ratings", "Comments", "Bookmarks"]
# Validated categorical colours (colour-blind check: pass with legend + hover as secondary cues).
INTERACTION_COLORS = {"Ratings": "#2E6E9E", "Comments": "#C27A2C", "Bookmarks": "#2F8F6F"}
CONTENT_TYPE_ORDER = ["Course", "Summary", "Video", "Training"]
PUBLISHED_TYPE_ORDER = ["Summary", "Video", "Training"]
PUBLISHED_TYPE_LABELS = {"Summary": "Summaries", "Video": "Videos", "Training": "Training directory"}


def progress_interaction_counts(interactions: pd.DataFrame) -> pd.DataFrame:
    """Count of ratings, comments and bookmarks (all three rows, zeros included)."""
    counts = (interactions.get("interaction_type", pd.Series(dtype=str))
              .map(INTERACTION_LABELS).value_counts())
    return pd.DataFrame({"type": INTERACTION_ORDER,
                         "count": [int(counts.get(t, 0)) for t in INTERACTION_ORDER]})


def progress_content_breakdown(interactions: pd.DataFrame, by: str) -> pd.DataFrame:
    """Distinct resources the user engaged with, grouped by ``"type"`` or ``"level"``."""
    if by not in ("type", "level"):
        raise ValueError("by must be 'type' or 'level'")
    if interactions.empty:
        return pd.DataFrame(columns=["category", "count"])
    resources = interactions.drop_duplicates("resource_id")
    if by == "type":
        counts = resources["resource_type"].value_counts()
        order = [t for t in CONTENT_TYPE_ORDER if counts.get(t, 0) > 0]
        return pd.DataFrame({"category": order, "count": [int(counts[t]) for t in order]})
    counts = resources["level"].fillna("Mixed").replace("", "Mixed").value_counts()
    return pd.DataFrame({"category": LEVEL_ORDER,
                         "count": [int(counts.get(lvl, 0)) for lvl in LEVEL_ORDER]})


def progress_published_counts(resources: pd.DataFrame) -> pd.DataFrame:
    """Published items per content type (Summaries, Videos, Training directory), zeros included."""
    counts = resources.get("resource_type", pd.Series(dtype=str)).value_counts()
    return pd.DataFrame({"type": [PUBLISHED_TYPE_LABELS[t] for t in PUBLISHED_TYPE_ORDER],
                         "count": [int(counts.get(t, 0)) for t in PUBLISHED_TYPE_ORDER]})


def progress_engagement_breakdown(received: pd.DataFrame, by: str = "type", top_n: int = 10) -> pd.DataFrame:
    """Ratings / comments / bookmarks received, per content type (``by="type"``) or per item
    (``by="item"``, the ``top_n`` most engaged). Columns: ``category``, ``type``, ``count``."""
    if by not in ("type", "item"):
        raise ValueError("by must be 'type' or 'item'")
    if received.empty:
        return pd.DataFrame(columns=["category", "type", "count"])
    df = received.assign(type=received["interaction_type"].map(INTERACTION_LABELS))
    if by == "type":
        df = df.assign(category=df["resource_type"].map(PUBLISHED_TYPE_LABELS).fillna(df["resource_type"]))
    else:
        top_items = df["title"].value_counts().head(top_n).index
        df = df[df["title"].isin(top_items)].assign(category=lambda d: d["title"])
    return df.groupby(["category", "type"]).size().reset_index(name="count")


# =============================================================================
# Profile "My Progress" — interactive Plotly figures
# =============================================================================

def _go() -> Any:
    """Import Plotly lazily (only the profile charts need it)."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("The profile charts need Plotly: python -m pip install -r requirements.txt") from exc
    return go


def _count_axis(max_value: float, title: str, horizontal: bool) -> dict[str, Any]:
    """Axis settings for whole-number counts.

    * small counts step by 1, so tick labels never repeat (``0, 1, 1, 2``)
    * horizontal bars get extra room on the right, so value labels are never cut off
    """
    top = max(float(max_value), 1.0)
    axis: dict[str, Any] = dict(title_text=title, gridcolor=GRID, zeroline=False, tickformat="d",
                                color=MUTED, range=[0, top * (1.18 if horizontal else 1.12) + 0.4])
    if top <= 10:
        axis.update(tickmode="linear", tick0=0, dtick=1)
    return axis


def _apply_layout(fig: Any, height: int, legend: bool = False, bargap: float = 0.35) -> Any:
    """Calm, readable shared layout: transparent background, light grid, charcoal text."""
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=24, t=36 if legend else 12, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=GRID, font=dict(color=INK)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=dict(text="")),
        bargap=bargap,
    )
    return fig


def bar_figure(df: pd.DataFrame, category: str, value: str, order: list[str] | None = None,
               value_title: str = "Count", color: str = CONSUMER_ACCENT, height: int | None = None) -> Any:
    """Single-series horizontal bar chart with value labels and hover details."""
    go = _go()
    totals = df.groupby(category, sort=False)[value].sum()        # duplicate names are combined
    order = list(dict.fromkeys(order or totals.index.tolist()))
    values = [int(totals.get(c, 0)) for c in order]
    fig = go.Figure(go.Bar(
        x=values, y=order, orientation="h",
        marker=dict(color=color, line=dict(width=0)),
        text=values, textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False, title_text="", type="category")
    fig.update_xaxes(**_count_axis(max(values or [0]), value_title, horizontal=True))
    return _apply_layout(fig, height or max(150, 46 * len(order) + 70))


def stacked_bar_figure(df: pd.DataFrame, category: str, order: list[str] | None = None) -> Any:
    """Horizontal bars stacked by interaction type (Ratings / Comments / Bookmarks)."""
    go = _go()
    table = df.groupby([category, "type"])["count"].sum().unstack(fill_value=0)   # combine duplicates
    order = list(dict.fromkeys(order or table.sum(axis=1).sort_values(ascending=False).index.tolist()))
    table = table.reindex(index=order, columns=INTERACTION_ORDER, fill_value=0)
    fig = go.Figure()
    for kind in INTERACTION_ORDER:
        fig.add_trace(go.Bar(
            name=kind, x=table[kind].astype(int).tolist(), y=order, orientation="h",
            marker=dict(color=INTERACTION_COLORS[kind], line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate=f"%{{y}}<br>{kind}: %{{x}}<extra></extra>",
        ))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", showgrid=False, title_text="", type="category")
    fig.update_xaxes(**_count_axis(int(table.sum(axis=1).max()) if len(table) else 0,
                                   "Interactions", horizontal=True))
    return _apply_layout(fig, max(170, 50 * len(order) + 90), legend=True)  