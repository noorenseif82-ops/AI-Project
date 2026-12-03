"""
Exploratory Data Analysis for the CS-filtered course catalog.

Every ``plot_*`` function takes the processed DataFrame and returns a
``matplotlib.figure.Figure`` (it never calls ``plt.show()``), so the same
figures work in Streamlit (``st.pyplot(fig)``), notebooks and scripts.

Visual style: one hue per chart (identity is carried by the axis labels, not
color), a light recessive grid, and text in neutral inks.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless-safe; Streamlit renders figures itself

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.data_processor import match_keywords  # noqa: E402

PRIMARY = "#257de0"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
LEVEL_ORDER = ["Beginner", "Intermediate", "Advanced", "Mixed"]


def _style_axes(ax: plt.Axes, value_axis: str = "y") -> None:
    """Apply the shared, recessive axis style."""
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9, length=0)
    ax.grid(axis=value_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)


def _empty_figure(message: str) -> Figure:
    """A placeholder figure used when there is nothing to plot."""
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", color=TEXT_MUTED, fontsize=11)
    return fig


def get_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers for the dashboard (course, provider and skill counts, average rating)."""
    skills = {s.strip().lower() for cell in df.get("skills", []) for s in str(cell).split(",") if s.strip()}
    rating = pd.to_numeric(df.get("rating", pd.Series(dtype=float)), errors="coerce")
    return {
        "total_courses": int(len(df)),
        "providers": int(df["provider"].nunique()) if "provider" in df else 0,
        "unique_skills": len(skills),
        "avg_rating": round(float(rating.mean()), 2) if rating.notna().any() else None,
    }


def count_skills(df: pd.DataFrame, technical_keywords: list[str] | None = None) -> pd.Series:
    """Frequency of every individual skill tag across the dataset, most common first.

    Args:
        df: Processed courses.
        technical_keywords: If given, only tags matching one of these keywords are counted
            (Coursera also tags CS courses with soft skills such as "Leadership").
    """
    counter: Counter[str] = Counter()
    for cell in df.get("skills", pd.Series(dtype=str)).fillna(""):
        tags = {s.strip() for s in str(cell).split(",") if s.strip()}
        if technical_keywords:
            tags = {t for t in tags if match_keywords(t, technical_keywords)}
        counter.update(tags)
    return pd.Series(counter, dtype=int).sort_values(ascending=False)


def plot_level_distribution(df: pd.DataFrame) -> Figure:
    """Bar chart: number of CS courses per difficulty level (fixed level order)."""
    if df.empty or "level" not in df:
        return _empty_figure("No courses to display")
    counts = df["level"].value_counts().reindex(LEVEL_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=counts.index, y=counts.values, color=PRIMARY, width=0.55, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v}", ha="center", va="bottom", fontsize=9, color=TEXT, fontweight="bold")
    ax.set_title("CS courses by difficulty level", loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Number of courses")
    _style_axes(ax, "y")
    fig.tight_layout()
    return fig


def plot_top_skills(
    df: pd.DataFrame, top_n: int = 10, technical_keywords: list[str] | None = None
) -> Figure:
    """Horizontal bar chart: the ``top_n`` most frequent (technical) skill tags.

    Pass ``config["cs_filter"]["skill_keywords"]`` as ``technical_keywords`` to exclude soft skills.
    """
    skills = count_skills(df, technical_keywords).head(top_n)
    if skills.empty:
        return _empty_figure("No skill tags available")
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(skills) + 1.2))
    sns.barplot(x=skills.values, y=skills.index, color=PRIMARY, orient="h", ax=ax)
    for i, v in enumerate(skills.values):
        ax.text(v, i, f"  {v}", va="center", fontsize=9, color=TEXT)
    ax.set_title(f"Top {len(skills)} technical skills", loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("Courses teaching the skill")
    ax.set_ylabel("")
    _style_axes(ax, "x")
    fig.tight_layout()
    return fig


def plot_rating_distribution(df: pd.DataFrame) -> Figure:
    """Histogram of course ratings (courses without a rating are excluded and counted in the subtitle)."""
    ratings = pd.to_numeric(df.get("rating", pd.Series(dtype=float)), errors="coerce")
    valid = ratings.dropna()
    if valid.empty:
        return _empty_figure("No ratings available")
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = [x / 10 for x in range(int(valid.min() * 10) - 1, 52)]
    sns.histplot(valid, bins=bins, color=PRIMARY, edgecolor="white", linewidth=2, alpha=1, ax=ax)
    ax.axvline(valid.mean(), color=TEXT, linestyle="--", linewidth=1.2, label=f"Mean {valid.mean():.2f}")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    missing = int(ratings.isna().sum())
    ax.set_title("Distribution of course ratings", loc="left", fontsize=12, fontweight="bold")
    note = f" ({missing} unrated course(s) excluded)" if missing else ""
    ax.set_xlabel(f"Rating (out of 5){note}")
    ax.set_ylabel("Number of courses")
    _style_axes(ax, "y")
    fig.tight_layout()
    return fig


def plot_top_providers(df: pd.DataFrame, top_n: int = 10) -> Figure:
    """Horizontal bar chart: providers offering the most CS courses."""
    if df.empty or "provider" not in df:
        return _empty_figure("No providers to display")
    counts = df["provider"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(counts) + 1.2))
    sns.barplot(x=counts.values, y=counts.index, color=PRIMARY, orient="h", ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {v}", va="center", fontsize=9, color=TEXT)
    ax.set_title(f"Top {len(counts)} course providers", loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of CS courses")
    ax.set_ylabel("")
    _style_axes(ax, "x")
    fig.tight_layout()
    return fig


def plot_ratings_and_providers(df: pd.DataFrame, top_n: int = 10) -> Figure:
    """Two-panel figure combining the rating distribution and the top providers."""
    if df.empty:
        return _empty_figure("No courses to display")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.2]})
    valid = pd.to_numeric(df["rating"], errors="coerce").dropna()
    if not valid.empty:
        bins = [x / 10 for x in range(int(valid.min() * 10) - 1, 52)]
        sns.histplot(valid, bins=bins, color=PRIMARY, edgecolor="white", linewidth=2, alpha=1, ax=ax1)
        ax1.axvline(valid.mean(), color=TEXT, linestyle="--", linewidth=1.2, label=f"Mean {valid.mean():.2f}")
        ax1.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
        ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_title("Course ratings", loc="left", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Rating (out of 5)")
    ax1.set_ylabel("Number of courses")
    _style_axes(ax1, "y")

    counts = df["provider"].value_counts().head(top_n)
    sns.barplot(x=counts.values, y=counts.index, color=PRIMARY, orient="h", ax=ax2)
    ax2.set_title(f"Top {len(counts)} providers", loc="left", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Number of CS courses")
    ax2.set_ylabel("")
    _style_axes(ax2, "x")
    fig.tight_layout()
    return fig


def save_all_figures(
    df: pd.DataFrame, output_dir: str, top_n: int = 10, technical_keywords: list[str] | None = None
) -> list[str]:
    """Render every chart to PNG files in ``output_dir`` (handy for reports). Returns the file paths."""
    from pathlib import Path

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures = {
        "level_distribution.png": plot_level_distribution(df),
        "top_skills.png": plot_top_skills(df, top_n, technical_keywords),
        "rating_distribution.png": plot_rating_distribution(df),
        "top_providers.png": plot_top_providers(df, top_n),
    }
    paths = []
    for name, fig in figures.items():
        path = out / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))
    return paths


# =============================================================================
# Profile "My Progress" charts (interactive Vega-Lite specs)
# =============================================================================
# Each ``progress_*`` data function returns a tidy DataFrame (easy to test); each
# ``*_spec`` function turns one into a Vega-Lite dict for ``st.vega_lite_chart``.
# Hover tooltips come built in. Colors follow the entity, never its rank:
# ratings are always blue, comments orange, bookmarks aqua - in every chart.

INTERACTION_LABELS = {"rating": "Ratings", "comment": "Comments", "bookmark": "Bookmarks"}
INTERACTION_ORDER = ["Ratings", "Comments", "Bookmarks"]
CONTENT_TYPE_ORDER = ["Course", "Summary", "Video", "Training"]
PUBLISHED_TYPE_ORDER = ["Summary", "Video", "Training"]
PUBLISHED_TYPE_LABELS = {"Summary": "Summaries", "Video": "Videos", "Training": "Training directory"}

# Validated categorical slots 1-3 (blue, orange, aqua), stepped separately for each theme.
_THEMES = {
    "light": {"series": ["#257de0", "#f47230", "#00b894"], "surface": "#ffffff", "text": "#191919"},
    "dark": {"series": ["#338ced", "#e76624", "#00a888"], "surface": "#0e1117", "text": "#efefef"},
}


def _theme(dark: bool) -> dict[str, Any]:
    return _THEMES["dark" if dark else "light"]


def _to_date(series: pd.Series) -> pd.Series:
    """SQLite ``datetime('now')`` strings -> ``YYYY-MM-DD`` (UTC day)."""
    return pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")


# ---- data preparation ---------------------------------------------------------

def progress_interaction_counts(interactions: pd.DataFrame) -> pd.DataFrame:
    """Count of the user's ratings, comments and bookmarks (all three rows, zeros included)."""
    counts = (interactions.get("interaction_type", pd.Series(dtype=str))
              .map(INTERACTION_LABELS).value_counts())
    return pd.DataFrame({"type": INTERACTION_ORDER,
                         "count": [int(counts.get(t, 0)) for t in INTERACTION_ORDER]})


def progress_content_breakdown(interactions: pd.DataFrame, by: str, top_n: int = 8) -> pd.DataFrame:
    """Distinct resources the user engaged with, grouped by ``"type"``, ``"level"`` or ``"topic"``.

    ``topic`` splits each resource's comma-separated skills and keeps the ``top_n`` most common.
    """
    if interactions.empty:
        return pd.DataFrame(columns=["category", "count"])
    resources = interactions.drop_duplicates("resource_id")
    if by == "type":
        counts = resources["resource_type"].value_counts()
        order = [t for t in CONTENT_TYPE_ORDER if counts.get(t, 0) > 0]
        return pd.DataFrame({"category": order, "count": [int(counts[t]) for t in order]})
    if by == "level":
        counts = resources["level"].fillna("Mixed").replace("", "Mixed").value_counts()
        return pd.DataFrame({"category": LEVEL_ORDER,
                             "count": [int(counts.get(lvl, 0)) for lvl in LEVEL_ORDER]})
    if by == "topic":
        counter: Counter[str] = Counter()
        for cell in resources["skills"].fillna(""):
            counter.update({s.strip() for s in str(cell).split(",") if s.strip()})
        top = counter.most_common(top_n)
        return pd.DataFrame(top, columns=["category", "count"])
    raise ValueError("by must be 'type', 'level' or 'topic'")


def progress_activity_timeline(interactions: pd.DataFrame) -> pd.DataFrame:
    """Interactions per day and type: columns ``date``, ``type``, ``count``."""
    if interactions.empty:
        return pd.DataFrame(columns=["date", "type", "count"])
    df = pd.DataFrame({"date": _to_date(interactions["created_at"]),
                       "type": interactions["interaction_type"].map(INTERACTION_LABELS)}).dropna()
    return df.groupby(["date", "type"]).size().reset_index(name="count")


def progress_published_counts(resources: pd.DataFrame) -> pd.DataFrame:
    """A producer's published items per content type (Summaries, Videos, Training directory)."""
    counts = resources.get("resource_type", pd.Series(dtype=str)).value_counts()
    return pd.DataFrame({"type": [PUBLISHED_TYPE_LABELS[t] for t in PUBLISHED_TYPE_ORDER],
                         "count": [int(counts.get(t, 0)) for t in PUBLISHED_TYPE_ORDER]})


def progress_engagement_breakdown(received: pd.DataFrame, by: str = "type", top_n: int = 10) -> pd.DataFrame:
    """Ratings / comments / bookmarks received, per content type (``by="type"``) or per item
    (``by="item"``, the ``top_n`` most engaged). Columns: ``category``, ``type``, ``count``."""
    if received.empty:
        return pd.DataFrame(columns=["category", "type", "count"])
    df = received.assign(type=received["interaction_type"].map(INTERACTION_LABELS))
    if by == "type":
        df = df.assign(category=df["resource_type"].map(PUBLISHED_TYPE_LABELS).fillna(df["resource_type"]))
    elif by == "item":
        top_items = df["title"].value_counts().head(top_n).index
        df = df[df["title"].isin(top_items)].assign(category=lambda d: d["title"])
    else:
        raise ValueError("by must be 'type' or 'item'")
    return df.groupby(["category", "type"]).size().reset_index(name="count")


def progress_publishing_timeline(resources: pd.DataFrame) -> pd.DataFrame:
    """Items published per day: columns ``date``, ``count``."""
    if resources.empty:
        return pd.DataFrame(columns=["date", "count"])
    dates = _to_date(resources["created_at"]).dropna()
    return dates.value_counts().sort_index().rename_axis("date").reset_index(name="count")


# ---- Vega-Lite specs ------------------------------------------------------------

def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.to_dict(orient="records")


def bar_spec(df: pd.DataFrame, category: str, value: str, order: list[str] | None = None,
             value_title: str = "Count", dark: bool = False, height: int | None = None) -> dict[str, Any]:
    """Single-series horizontal bar chart with value labels and tooltips."""
    order = order or df[category].tolist()
    theme = _theme(dark)
    color = theme["series"][0]
    y = {"field": category, "type": "nominal", "sort": order, "title": None,
         "axis": {"labelLimit": 220}, "scale": {"paddingInner": 0.35}}
    x = {"field": value, "type": "quantitative", "title": value_title,
         "axis": {"tickMinStep": 1, "format": "d"}}
    return {
        "height": height or max(90, 34 * len(order)),
        "data": {"values": _records(df)},
        "encoding": {"y": y, "x": x},
        "layer": [
            {"mark": {"type": "bar", "color": color, "cornerRadiusEnd": 4},
             "encoding": {"tooltip": [{"field": category, "type": "nominal", "title": "Category"},
                                      {"field": value, "type": "quantitative", "title": value_title}]}},
            {"mark": {"type": "text", "align": "left", "dx": 4, "fontWeight": "bold", "color": theme["text"]},
             "encoding": {"text": {"field": value, "type": "quantitative"}}},
        ],
    }


def stacked_bar_spec(df: pd.DataFrame, category: str, order: list[str] | None = None,
                     dark: bool = False) -> dict[str, Any]:
    """Horizontal bars stacked by interaction type (Ratings / Comments / Bookmarks)."""
    theme = _theme(dark)
    order = order or (df.groupby(category)["count"].sum().sort_values(ascending=False).index.tolist())
    return {
        "height": max(90, 38 * len(order)),
        "data": {"values": _records(df)},
        "mark": {"type": "bar", "stroke": theme["surface"], "strokeWidth": 2},
        "encoding": {
            "y": {"field": category, "type": "nominal", "sort": order, "title": None,
                  "axis": {"labelLimit": 220}, "scale": {"paddingInner": 0.35}},
            "x": {"field": "count", "type": "quantitative", "aggregate": "sum", "title": "Interactions",
                  "axis": {"tickMinStep": 1, "format": "d"}},
            "color": {"field": "type", "type": "nominal", "title": None,
                      "scale": {"domain": INTERACTION_ORDER, "range": theme["series"]},
                      "legend": {"orient": "top"}},
            "order": {"field": "type", "sort": "ascending"},
            "tooltip": [{"field": category, "type": "nominal", "title": "Item"},
                        {"field": "type", "type": "nominal", "title": "Interaction"},
                        {"field": "count", "type": "quantitative", "aggregate": "sum", "title": "Count"}],
        },
    }


def timeline_spec(df: pd.DataFrame, stacked: bool = True, value_title: str = "Interactions",
                  dark: bool = False) -> dict[str, Any]:
    """Daily activity bars over time; stacked by interaction type when ``stacked`` is True."""
    theme = _theme(dark)
    x = {"field": "date", "type": "temporal", "timeUnit": "utcyearmonthdate", "title": None,
         "axis": {"format": "%b %d", "labelAngle": 0}}
    y = {"field": "count", "type": "quantitative", "aggregate": "sum", "title": value_title,
         "axis": {"tickMinStep": 1, "format": "d"}}
    tooltip = [{"field": "date", "type": "temporal", "timeUnit": "utcyearmonthdate",
                "title": "Day", "format": "%b %d, %Y"}]
    encoding: dict[str, Any] = {"x": x, "y": y}
    mark: dict[str, Any] = {"type": "bar", "cornerRadiusEnd": 4 if not stacked else 0}
    if stacked:
        encoding["color"] = {"field": "type", "type": "nominal", "title": None,
                             "scale": {"domain": INTERACTION_ORDER, "range": theme["series"]},
                             "legend": {"orient": "top"}}
        encoding["order"] = {"field": "type", "sort": "ascending"}
        tooltip.append({"field": "type", "type": "nominal", "title": "Interaction"})
        mark.update({"stroke": theme["surface"], "strokeWidth": 1})
    else:
        mark["color"] = theme["series"][0]
    tooltip.append({"field": "count", "type": "quantitative", "aggregate": "sum", "title": value_title})
    encoding["tooltip"] = tooltip
    return {"height": 240, "data": {"values": _records(df)}, "mark": mark, "encoding": encoding} 