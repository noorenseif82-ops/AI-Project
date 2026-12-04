"""
Data preprocessing, Computer Science filtering and database persistence for TechBridge.

Pipeline (``process_dataset`` / ``run_pipeline``)::

    Load -> Validate -> Clean -> Filter (CS only) -> Transform -> Export -> Summary

    1. Load      - read the raw Coursera CSV
    2. Validate  - ``validate_data``: non-empty file, required columns, config values,
                   rating range, missing values, duplicates, level values
    3. Clean     - rename columns, split "level, type and duration", parse review counts,
                   handle missing values and duplicates, normalize text
    4. Filter    - keep only Computer Science / IT courses (title-first keyword filter)
    5. Transform - engineer ``combined_features`` (title + skills + level) for the AI model
    6. Export    - write ``cleaned_courses.csv``
    7. Summary   - ``summarize_pipeline``: row counts and changes at every stage,
                   saved as ``pipeline_summary.json``
    ``run_pipeline`` then syncs the courses into the database.

The second half of this module is the database layer used by the Streamlit app:
schema creation, course sync, users (PBKDF2-hashed passwords), resources and
interactions (ratings, comments, bookmarks). It runs on a local SQLite file by
default, or on a shared PostgreSQL database when ``DATABASE_URL`` is set (used
for the hosted version so every visitor sees the same data).

Run directly to (re)build the processed dataset and database::

    python -m src.data_processor
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pandas as pd
import yaml

# Explicit name (not __name__) so logs stay under "src" even when run as ``python -m``.
logger = logging.getLogger("src.data_processor")

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str | int = "INFO",
    fmt: str = LOG_FORMAT,
    datefmt: str = LOG_DATEFMT,
    logger_names: tuple[str, ...] = ("src", "techbridge"),
) -> None:
    """Send log messages from this project to the terminal with timestamps.

    Calls ``logging.basicConfig`` for the root logger and also gives the project's own
    loggers (``src.*`` modules and the ``techbridge`` app logger) a dedicated handler, so
    messages appear even when another framework (e.g. Streamlit) has already configured
    logging. Safe to call repeatedly: Streamlit re-runs ``app.py`` on every interaction,
    and handlers are only added once.
    """
    level_value = logging.getLevelName(level.upper()) if isinstance(level, str) else level
    if not isinstance(level_value, int):
        level_value = logging.INFO
    logging.basicConfig(level=level_value, format=fmt, datefmt=datefmt)
    for name in logger_names:
        named = logging.getLogger(name)
        named.setLevel(level_value)
        if not any(getattr(h, "_techbridge_handler", False) for h in named.handlers):
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(fmt, datefmt))
            handler._techbridge_handler = True  # type: ignore[attr-defined]
            named.addHandler(handler)
        named.propagate = False          # avoid duplicate lines via the root logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Columns of the processed dataset, in export order.
PROCESSED_COLUMNS = [
    "course_id", "title", "provider", "skills", "level", "course_type", "duration",
    "rating", "num_reviews", "price", "url", "title_clean", "skills_clean",
    "combined_features",
]


# =============================================================================
# Configuration
# =============================================================================

def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``config.yaml`` and resolve every entry under ``paths`` to an absolute path.

    Relative paths are resolved against the folder containing the config file,
    so the app and tests work regardless of the current working directory.

    Args:
        config_path: Optional path to a YAML config. Defaults to the project's ``config.yaml``.

    Returns:
        The parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    hint = ""
    if path.with_name(path.name + ".txt").exists():
        hint = (f" Found '{path.name}.txt' next to it - your editor probably added '.txt'; "
                f"rename it to '{path.name}'.")
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}.{hint}")
    with path.open(encoding="utf-8-sig") as fh:          # utf-8-sig also accepts a Windows BOM
        config = yaml.safe_load(fh)
    if not config:
        raise ValueError(
            f"Configuration file is empty: {path} ({path.stat().st_size} bytes). "
            f"Paste the contents of config.yaml into it and save (Ctrl+S).{hint}"
        )
    if not isinstance(config, dict):
        raise ValueError(f"Configuration file {path} is not valid YAML key/value settings.")
    required = {"paths": ["raw_data_path", "processed_data_path", "db_path"],
                "cs_filter": ["title_keywords", "skill_keywords"], "model": []}
    for section, keys in required.items():
        if not isinstance(config.get(section), dict):
            raise ValueError(
                f"Configuration file {path} has no valid '{section}:' section. Check that the whole "
                "file was pasted and that indentation (2 spaces) was kept."
            )
        missing = [k for k in keys if k not in config[section]]
        if missing:
            raise ValueError(f"Configuration file {path}: '{section}' is missing {missing}.")
    base = path.resolve().parent
    for key, value in config.get("paths", {}).items():
        p = Path(value)
        config["paths"][key] = str(p if p.is_absolute() else (base / p).resolve())
    return config


# =============================================================================
# Loading & cleaning
# =============================================================================

def load_raw_data(raw_path: str | Path) -> pd.DataFrame:
    """Read the raw Coursera CSV (step 1: Load).

    An empty file is returned as an empty DataFrame; ``validate_data`` reports it.

    Raises:
        FileNotFoundError: If the file is missing.
    """
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Place the Coursera CSV there "
            "(see README) or update paths.raw_data_path in config.yaml."
        )
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()
    logger.info("Loaded %d raw rows x %d columns from %s", len(df), df.shape[1], path.name)
    return df


# =============================================================================
# Validation (step 2)
# =============================================================================

REQUIRED_COLUMNS = ("title", "url")
EXPECTED_COLUMNS = ("provider", "skills", "rating", "num_reviews", "price", "level_type_duration")


@dataclass
class ValidationCheck:
    """One validation result: ``status`` is ``"pass"``, ``"warn"`` or ``"fail"``."""
    name: str
    status: str
    detail: str


@dataclass
class ValidationReport:
    """Structured result of ``validate_data``. ``fail`` stops the pipeline; ``warn`` items are
    fixed by the Clean step (and counted in the pipeline summary)."""
    checks: list[ValidationCheck] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def add(self, name: str, status: str, detail: str) -> None:
        self.checks.append(ValidationCheck(name, status, detail))

    @property
    def passed(self) -> bool:
        return not any(c.status == "fail" for c in self.checks)

    @property
    def errors(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.status == "warn"]

    def counts(self) -> dict[str, int]:
        return {s: sum(c.status == s for c in self.checks) for s in ("pass", "warn", "fail")}

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(c) for c in self.checks], columns=["name", "status", "detail"])

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "counts": self.counts(),
                "checks": [asdict(c) for c in self.checks], "stats": self.stats}

    def raise_if_failed(self) -> None:
        """Stop the pipeline with a clear message when a blocking check failed."""
        if not self.passed:
            raise ValueError("Data validation failed: " + "; ".join(self.errors))


def _config_problems(config: dict[str, Any]) -> list[str]:
    """Return human-readable problems with config values used by the pipeline and model."""
    problems: list[str] = []
    pre = config.get("preprocessing", {}) or {}
    levels = pre.get("valid_levels")
    if not isinstance(levels, list) or not levels:
        problems.append("preprocessing.valid_levels must be a non-empty list")
    elif pre.get("default_level", "Mixed") not in levels:
        problems.append("preprocessing.default_level must be one of valid_levels")
    cs = config.get("cs_filter", {}) or {}
    for key in ("title_keywords", "skill_keywords"):
        if not isinstance(cs.get(key), list) or not cs.get(key):
            problems.append(f"cs_filter.{key} must be a non-empty list")
    tags = cs.get("min_cs_skill_tags")
    if not isinstance(tags, int) or tags < 1:
        problems.append("cs_filter.min_cs_skill_tags must be an integer >= 1")
    ratio = cs.get("min_cs_skill_ratio")
    if not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
        problems.append("cs_filter.min_cs_skill_ratio must be between 0 (exclusive) and 1")
    model = config.get("model", {}) or {}
    for key in ("top_n", "max_features"):
        value = model.get(key)
        if not isinstance(value, int) or value < 1:
            problems.append(f"model.{key} must be an integer >= 1")
    ngram = model.get("ngram_range", [1, 2])
    if (not isinstance(ngram, (list, tuple)) or len(ngram) != 2
            or not all(isinstance(n, int) for n in ngram) or not 1 <= ngram[0] <= ngram[1]):
        problems.append("model.ngram_range must be two integers [min, max] with 1 <= min <= max")
    sim = model.get("min_similarity", 0.01)
    if not isinstance(sim, (int, float)) or not 0 <= sim < 1:
        problems.append("model.min_similarity must be between 0 and 1")
    return problems


def validate_data(df: pd.DataFrame, config: dict[str, Any]) -> ValidationReport:
    """Step 2 (Validate): check the raw data and the configuration before cleaning.

    Blocking checks (``fail``): non-empty file, required columns, config values.
    Non-blocking checks (``warn``): ratings outside 0-5 or non-numeric, rows missing a
    title or URL, duplicates, unknown level values. These are fixed by ``clean_data``.
    The input DataFrame is not modified.
    """
    report = ValidationReport()
    data = df.rename(columns=config.get("columns", {}))
    report.stats.update({"rows": int(len(df)), "columns": int(df.shape[1]),
                         "column_names": [str(c) for c in df.columns]})

    # 1. Non-empty file
    if df.empty:
        report.add("Non-empty file", "fail", "The dataset has no rows.")
    else:
        report.add("Non-empty file", "pass", f"{len(df)} rows x {df.shape[1]} columns.")

    # 2. Required / expected columns
    missing_required = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    missing_expected = [c for c in EXPECTED_COLUMNS if c not in data.columns]
    if missing_required:
        report.add("Required columns", "fail", f"Missing required column(s): {missing_required}.")
    elif missing_expected:
        report.add("Required columns", "warn",
                   f"Required columns present; optional column(s) missing: {missing_expected}.")
    else:
        report.add("Required columns", "pass", "All required and expected columns are present.")

    # 3. Configuration values
    problems = _config_problems(config)
    report.add("Config values", "fail" if problems else "pass",
               "; ".join(problems) if problems else "All pipeline and model settings are valid.")

    if df.empty or missing_required:
        return report                                   # nothing more can be checked

    # 4. Rating range
    if "rating" in data.columns:
        raw_rating = data["rating"]
        numeric = pd.to_numeric(raw_rating, errors="coerce")
        non_numeric = int((raw_rating.notna() & numeric.isna()).sum())
        out_of_range = int(((numeric < 0) | (numeric > 5)).sum())
        report.stats.update({
            "rating_min": None if numeric.dropna().empty else float(numeric.min()),
            "rating_max": None if numeric.dropna().empty else float(numeric.max()),
            "ratings_missing": int(raw_rating.isna().sum()),
            "ratings_invalid": out_of_range + non_numeric,
        })
        if out_of_range or non_numeric:
            report.add("Rating range", "warn",
                       f"{out_of_range} rating(s) outside 0-5 and {non_numeric} non-numeric; "
                       "they will be set to empty during cleaning.")
        else:
            report.add("Rating range", "pass", "All ratings are numeric and within 0-5 "
                       f"({int(raw_rating.isna().sum())} missing).")

    # 5. Rows missing a title or URL
    blank = lambda s: s.isna() | (s.astype(str).str.strip() == "")  # noqa: E731
    unusable = int((blank(data["title"]) | blank(data["url"])).sum())
    report.stats["rows_missing_title_or_url"] = unusable
    report.add("Title and URL present", "warn" if unusable else "pass",
               f"{unusable} row(s) without a title or URL will be dropped." if unusable
               else "Every row has a title and a URL.")

    # 6. Duplicates
    exact = int(data.duplicated().sum())
    same_url = int(data["url"].dropna().duplicated().sum())
    report.stats.update({"duplicate_rows": exact, "duplicate_urls": same_url})
    report.add("Duplicates", "warn" if exact or same_url else "pass",
               f"{exact} exact duplicate row(s), {same_url} repeated URL(s); they will be removed."
               if exact or same_url else "No duplicate rows or URLs.")

    # 7. Level values
    if "level_type_duration" in data.columns:
        valid = {lvl.lower() for lvl in config["preprocessing"]["valid_levels"]}
        first = data["level_type_duration"].astype(str).str.split("·").str[0].str.strip().str.lower()
        unknown = int((~first.isin(valid)).sum())
        report.stats["unknown_levels"] = unknown
        report.add("Level values", "warn" if unknown else "pass",
                   f"{unknown} row(s) with an unrecognised level will use "
                   f"'{config['preprocessing'].get('default_level', 'Mixed')}'." if unknown
                   else "Every level is Beginner, Intermediate, Advanced or Mixed.")

    # 8. Missing values overview (informational)
    missing = {str(k): int(v) for k, v in data.isna().sum().items() if v}
    report.stats["missing_values"] = missing
    report.add("Missing values", "pass",
               ", ".join(f"{k}: {v}" for k, v in missing.items()) + " (handled during cleaning)."
               if missing else "No missing values.")
    return report


def normalize_text(text: Any) -> str:
    """Lowercase text and strip special characters, keeping letters of any script.

    Language tokens that would otherwise be destroyed by punctuation removal are
    protected first (``c++`` -> ``cplusplus``, ``c#`` -> ``csharp``, ``.net`` -> ``dotnet``).
    Missing values become an empty string.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).lower()
    s = s.replace("c++", " cplusplus ").replace("c#", " csharp ").replace(".net", " dotnet ")
    s = re.sub(r"[^\w\s]", " ", s)      # \w is unicode-aware: keeps é, 中, 한 ...
    s = re.sub(r"_", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_review_count(value: Any) -> int:
    """Convert strings such as ``"(35.5k reviews)"`` or ``"(29 reviews)"`` to integers."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    match = re.search(r"([\d.,]+)\s*([km]?)", str(value).lower())
    if not match:
        return 0
    number = float(match.group(1).replace(",", ""))
    multiplier = {"k": 1_000, "m": 1_000_000}.get(match.group(2), 1)
    return int(round(number * multiplier))


def split_level_type_duration(
    value: Any, valid_levels: list[str], default_level: str
) -> tuple[str, str, str]:
    """Split ``"Beginner · Course · 1-3 Months"`` into ``(level, type, duration)``."""
    parts = [p.strip() for p in str(value).split("·")] if isinstance(value, str) else []
    level_lookup = {lvl.lower(): lvl for lvl in valid_levels}
    level = default_level
    if parts and parts[0].lower() in level_lookup:
        level = level_lookup[parts[0].lower()]
    course_type = parts[1] if len(parts) > 1 else "Unknown"
    duration = parts[2] if len(parts) > 2 else "Unknown"
    return level, course_type, duration


def clean_data(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Standardize columns, handle missing values, remove duplicates and normalize text.

    Missing-value policy:
        * ``title`` or ``url`` missing -> row dropped (unusable for recommendation/linking)
        * ``skills`` missing -> empty string (title + level still describe the course)
        * ``price`` missing -> ``preprocessing.default_price``
        * ``rating`` missing -> left as NaN on purpose; inventing a rating would
          mislead students. The UI shows "N/A" and EDA charts drop NaNs.
        * ``num_reviews`` missing -> 0
    """
    pre = config.get("preprocessing", {})
    valid_levels = pre.get("valid_levels", ["Beginner", "Intermediate", "Advanced", "Mixed"])
    default_level = pre.get("default_level", "Mixed")

    out = df.rename(columns=config.get("columns", {})).copy()
    required = {"title", "url"}
    missing_cols = required - set(out.columns)
    if missing_cols:
        raise ValueError(f"Raw data is missing required columns: {sorted(missing_cols)}")
    for col in ["provider", "skills", "rating", "num_reviews", "price", "level_type_duration"]:
        if col not in out.columns:
            out[col] = np.nan

    stats: dict[str, int] = {"rows_in": int(len(out))}

    # Unusable rows.
    out["title"] = out["title"].astype("string").str.strip()
    out["url"] = out["url"].astype("string").str.strip()
    out = out.dropna(subset=["title", "url"])
    out = out[(out["title"] != "") & (out["url"] != "")]
    stats["dropped_missing_title_or_url"] = stats["rows_in"] - int(len(out))

    # Duplicates: exact rows, then same URL, then same title from the same provider.
    before = len(out)
    out = out.drop_duplicates()
    out = out.drop_duplicates(subset=["url"])
    out = out.drop_duplicates(subset=["title", "provider"])
    stats["duplicates_removed"] = before - int(len(out))
    logger.info("Removed %d duplicate rows", stats["duplicates_removed"])

    # Structured fields.
    parsed = out["level_type_duration"].apply(
        lambda v: split_level_type_duration(v, valid_levels, default_level)
    )
    out["level"] = parsed.str[0]
    out["course_type"] = parsed.str[1]
    out["duration"] = parsed.str[2]
    out["num_reviews"] = out["num_reviews"].apply(parse_review_count).astype(int)
    had_rating = out["rating"].notna()
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    out.loc[(out["rating"] < 0) | (out["rating"] > 5), "rating"] = np.nan
    stats["invalid_ratings_cleared"] = int((had_rating & out["rating"].isna()).sum())
    stats["missing_ratings_kept_empty"] = int(out["rating"].isna().sum())
    stats["missing_skills_filled"] = int(out["skills"].isna().sum())
    stats["missing_price_filled"] = int(out["price"].isna().sum())

    # Text fields.
    out["provider"] = out["provider"].fillna("Unknown").astype(str).str.strip()
    out["price"] = out["price"].fillna(pre.get("default_price", "Unknown")).astype(str)
    out["skills"] = (
        out["skills"].fillna("").astype(str)
        .apply(lambda s: ", ".join(t.strip() for t in s.split(",") if t.strip()))
    )
    out["title"] = out["title"].astype(str)
    out["url"] = out["url"].astype(str)
    out["title_clean"] = out["title"].apply(normalize_text)
    out["skills_clean"] = out["skills"].apply(normalize_text)

    result = out.drop(columns=["level_type_duration"]).reset_index(drop=True)
    stats["rows_out"] = int(len(result))
    result.attrs["cleaning_stats"] = stats       # read by summarize_pipeline
    return result


# =============================================================================
# Computer Science filter
# =============================================================================

@lru_cache(maxsize=256)
def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Whole-word, case-insensitive pattern. Apostrophes count as word characters,
    so ``ai`` does not match the French ``j'ai``."""
    return re.compile(r"(?<![\w'’])" + re.escape(keyword.lower()) + r"(?![\w'’])")


def match_keywords(text: str, keywords: list[str]) -> list[str]:
    """Return the keywords that appear as whole words in ``text``."""
    lowered = str(text).lower()
    return [kw for kw in keywords if _keyword_pattern(kw).search(lowered)]


def is_cs_course(title: str, skills: str, config: dict[str, Any]) -> bool:
    """Decide whether a course belongs to Computer Science / IT.

    Rule (a): the title contains a CS keyword.
    Rule (b): the skill tags are predominantly CS (see ``cs_filter`` in config.yaml).
    """
    cfg = config["cs_filter"]
    if match_keywords(title, cfg["title_keywords"]):
        return True
    tags = [t.strip() for t in str(skills).split(",") if t.strip()]
    if not tags:
        return False
    cs_tags = sum(1 for t in tags if match_keywords(t, cfg["skill_keywords"]))
    return cs_tags >= cfg["min_cs_skill_tags"] and cs_tags / len(tags) >= cfg["min_cs_skill_ratio"]


def filter_cs_courses(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Keep only Computer Science / IT courses."""
    mask = df.apply(lambda r: is_cs_course(r["title"], r["skills"], config), axis=1)
    kept = df[mask].reset_index(drop=True)
    logger.info("CS filter kept %d of %d courses", len(kept), len(df))
    if kept.empty:
        logger.warning("CS filter removed every course - check cs_filter in config.yaml")
    return kept


# =============================================================================
# Feature engineering & export
# =============================================================================

def build_combined_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ``combined_features`` = normalized title + skills + level, and a stable ``course_id``.

    The title is included twice so it weighs slightly more than the long, noisy
    skill-tag lists Coursera attaches to many courses.
    """
    out = df.copy()
    out["combined_features"] = (
        out["title_clean"] + " " + out["title_clean"] + " "
        + out["skills_clean"] + " " + out["level"].str.lower()
    ).str.replace(r"\s+", " ", regex=True).str.strip()
    out["course_id"] = np.arange(1, len(out) + 1)
    return out[PROCESSED_COLUMNS]


def export_processed(df: pd.DataFrame, processed_path: str | Path) -> Path:
    """Write the processed dataset to CSV, creating parent folders as needed."""
    path = Path(processed_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Exported %d processed rows to %s", len(df), path)
    return path


def load_processed_data(processed_path: str | Path) -> pd.DataFrame:
    """Load the processed CSV with safe dtypes (no NaN in text columns).

    Raises:
        FileNotFoundError: If the processed file has not been generated yet.
    """
    path = Path(processed_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. Run `python -m src.data_processor` first."
        )
    df = pd.read_csv(path)
    text_cols = ["title", "provider", "skills", "level", "course_type", "duration",
                 "price", "url", "title_clean", "skills_clean", "combined_features"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    return df


# =============================================================================
# Database layer (SQLite locally, PostgreSQL online)
# =============================================================================
# Every function below takes a ``db`` *target*:
#   * a file path            -> SQLite (default; data/techbridge.db)
#   * a ``postgresql://`` URL -> PostgreSQL (e.g. a free Neon database), so every
#                                user of the hosted app shares the same data.
# SQL is written once with ``?`` placeholders; the adapter converts them for
# PostgreSQL. Timestamps are produced in Python (UTC text) so both engines store
# them identically.

DB_URL_ENV = "DATABASE_URL"
_PG_DRIVER: Any = None          # psycopg2 module (imported lazily) or a test double
_PG_POOLS: dict[str, Any] = {}
_PG_LAST_USED: dict[int, float] = {}
_PG_IDLE_PING_SECONDS = 60      # re-check pooled connections idle longer than this


def is_postgres(db: str | Path) -> bool:
    """True when ``db`` is a PostgreSQL connection URL."""
    return str(db).startswith(("postgresql://", "postgres://"))


def resolve_db_target(config: dict[str, Any], database_url: str | None = None) -> str:
    """Pick the database: an explicit URL, else the ``DATABASE_URL`` environment
    variable, else the local SQLite file from ``config.yaml``."""
    import os

    url = (database_url or os.environ.get(DB_URL_ENV) or "").strip()
    return url if url else config["paths"]["db_path"]


def describe_db_target(db: str | Path) -> str:
    """Human-readable, password-free description of the database in use."""
    if not is_postgres(db):
        return f"Local SQLite file ({Path(db).name})"
    from urllib.parse import urlparse

    host = urlparse(str(db)).hostname or "server"
    return f"Shared PostgreSQL database ({host})"


def _pg_driver() -> Any:
    global _PG_DRIVER
    if _PG_DRIVER is None:
        try:
            import psycopg2
            import psycopg2.extras  # noqa: F401  (execute_batch)
            import psycopg2.pool  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "A PostgreSQL DATABASE_URL is set but the 'psycopg2-binary' package is not installed. "
                "Run: python -m pip install -r requirements.txt"
            ) from exc
        _PG_DRIVER = psycopg2
    return _PG_DRIVER


def _integrity_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [sqlite3.IntegrityError]
    if _PG_DRIVER is not None:
        errors.append(_PG_DRIVER.IntegrityError)
    return tuple(errors)


def _now() -> str:
    """Current UTC time as ``YYYY-MM-DD HH:MM:SS`` (same format SQLite's datetime('now') used)."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class _Cursor:
    """Uniform cursor: rows come back as plain dicts on both engines."""

    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def _columns(self) -> list[str]:
        return [d[0] for d in (self._cursor.description or [])]

    def fetchone(self) -> Optional[dict[str, Any]]:
        row = self._cursor.fetchone()
        return None if row is None else dict(zip(self._columns(), row))

    def fetchall(self) -> list[dict[str, Any]]:
        cols = self._columns()
        return [dict(zip(cols, row)) for row in self._cursor.fetchall()]


class DBConnection:
    """Thin wrapper giving SQLite and PostgreSQL connections the same small API."""

    def __init__(self, raw: Any, postgres: bool) -> None:
        self.raw = raw
        self.postgres = postgres

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.postgres else sql

    def execute(self, sql: str, params: tuple | list = ()) -> _Cursor:
        cur = self.raw.cursor()
        cur.execute(self._sql(sql), tuple(params))
        return _Cursor(cur)

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        cur = self.raw.cursor()
        extras = getattr(_PG_DRIVER, "extras", None) if self.postgres else None
        if extras is not None:
            extras.execute_batch(cur, self._sql(sql), rows, page_size=200)   # few round trips
        else:
            cur.executemany(self._sql(sql), rows)

    def query_df(self, sql: str, params: tuple | list = ()) -> pd.DataFrame:
        cur = self.raw.cursor()
        cur.execute(self._sql(sql), tuple(params))
        cols = [d[0] for d in (cur.description or [])]
        return pd.DataFrame([tuple(r) for r in cur.fetchall()], columns=cols)


def _pg_checkout(url: str) -> tuple[Any, Any]:
    """Get a PostgreSQL connection (pooled when the real driver is available)."""
    import time

    driver = _pg_driver()
    pool_mod = getattr(driver, "pool", None)
    if pool_mod is None:                     # test double / no pooling available
        return driver.connect(url), None
    pool = _PG_POOLS.get(url)
    if pool is None:
        pool = _PG_POOLS[url] = pool_mod.ThreadedConnectionPool(1, 8, url, connect_timeout=15)
    conn = pool.getconn()
    # Hosted databases (e.g. Neon) drop idle connections: ping before reuse.
    if conn.closed or time.time() - _PG_LAST_USED.get(id(conn), 0) > _PG_IDLE_PING_SECONDS:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            conn.rollback()
        except Exception:
            pool.putconn(conn, close=True)
            conn = pool.getconn()
    return conn, pool


SQLITE_BUSY_TIMEOUT_SECONDS = 30


@contextmanager
def get_connection(db: str | Path) -> Iterator[DBConnection]:
    """Open a connection to SQLite or PostgreSQL; commit on success, roll back on error."""
    if is_postgres(db):
        import time

        raw, pool = _pg_checkout(str(db))
        broken = False
        try:
            yield DBConnection(raw, postgres=True)
            raw.commit()
        except Exception as exc:
            try:
                raw.rollback()
            except Exception:
                broken = True
            if isinstance(exc, (getattr(_PG_DRIVER, "OperationalError", ()),
                                getattr(_PG_DRIVER, "InterfaceError", ()))):
                broken = True
            raise
        finally:
            _PG_LAST_USED[id(raw)] = time.time()
            if pool is not None:
                pool.putconn(raw, close=broken)
            else:
                raw.close()
        return

    Path(db).parent.mkdir(parents=True, exist_ok=True)
    # Several people use the app at once: wait (up to 30 s) for another user's write to finish
    # instead of failing with "database is locked".
    raw = sqlite3.connect(str(db), timeout=SQLITE_BUSY_TIMEOUT_SECONDS)
    raw.execute("PRAGMA foreign_keys = ON")
    raw.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_SECONDS * 1000}")
    try:
        yield DBConnection(raw, postgres=False)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    email         TEXT    COLLATE NOCASE,
    password_hash TEXT    NOT NULL,
    salt          TEXT    NOT NULL,
    role          TEXT    NOT NULL CHECK (role IN ('Producer', 'Consumer')),
    created_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS resources (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT    NOT NULL,
    resource_type TEXT    NOT NULL CHECK (resource_type IN ('Course', 'Summary', 'Video', 'Training')),
    description   TEXT,
    content       TEXT,
    url           TEXT    UNIQUE,
    video_url     TEXT,
    provider      TEXT,
    skills        TEXT,
    level         TEXT,
    rating        REAL,
    num_reviews   INTEGER DEFAULT 0,
    source        TEXT    NOT NULL DEFAULT 'user' CHECK (source IN ('coursera', 'user')),
    created_by    INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS interactions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    resource_id      INTEGER NOT NULL REFERENCES resources(id) ON DELETE CASCADE,
    interaction_type TEXT    NOT NULL CHECK (interaction_type IN ('rating', 'comment', 'bookmark')),
    rating           INTEGER CHECK (rating IS NULL OR rating BETWEEN 1 AND 5),
    comment          TEXT,
    created_at       TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- One rating and one bookmark per user per resource; comments are unlimited.
CREATE UNIQUE INDEX IF NOT EXISTS ux_interactions_single
    ON interactions (user_id, resource_id, interaction_type)
    WHERE interaction_type IN ('rating', 'bookmark');
CREATE INDEX IF NOT EXISTS ix_interactions_resource ON interactions (resource_id);
CREATE INDEX IF NOT EXISTS ix_resources_type ON resources (resource_type);

-- Full per-mode history of what each member explored and did (kept even when a bookmark is removed).
CREATE TABLE IF NOT EXISTS activity_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    mode        TEXT    NOT NULL CHECK (mode IN ('Consumer', 'Producer')),
    action      TEXT    NOT NULL,
    resource_id INTEGER REFERENCES resources(id) ON DELETE SET NULL,
    item_title  TEXT,
    item_type   TEXT,
    details     TEXT,
    created_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_activity_user_mode ON activity_log (user_id, mode, created_at);
"""

# Kept for backwards compatibility with code/tests that refer to ``SCHEMA``.
SCHEMA = SQLITE_SCHEMA

POSTGRES_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS users (
        id            SERIAL PRIMARY KEY,
        username      TEXT NOT NULL,
        email         TEXT,
        password_hash TEXT NOT NULL,
        salt          TEXT NOT NULL,
        role          TEXT NOT NULL CHECK (role IN ('Producer', 'Consumer')),
        created_at    TEXT NOT NULL
    )""",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS email TEXT",
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_users_username ON users (lower(username))",
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_users_email ON users (lower(email))",
    """CREATE TABLE IF NOT EXISTS resources (
        id            SERIAL PRIMARY KEY,
        title         TEXT NOT NULL,
        resource_type TEXT NOT NULL CHECK (resource_type IN ('Course', 'Summary', 'Video', 'Training')),
        description   TEXT,
        content       TEXT,
        url           TEXT UNIQUE,
        video_url     TEXT,
        provider      TEXT,
        skills        TEXT,
        level         TEXT,
        rating        DOUBLE PRECISION,
        num_reviews   INTEGER DEFAULT 0,
        source        TEXT NOT NULL DEFAULT 'user' CHECK (source IN ('coursera', 'user')),
        created_by    INTEGER REFERENCES users(id) ON DELETE SET NULL,
        created_at    TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS interactions (
        id               SERIAL PRIMARY KEY,
        user_id          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        resource_id      INTEGER NOT NULL REFERENCES resources(id) ON DELETE CASCADE,
        interaction_type TEXT NOT NULL CHECK (interaction_type IN ('rating', 'comment', 'bookmark')),
        rating           INTEGER CHECK (rating IS NULL OR rating BETWEEN 1 AND 5),
        comment          TEXT,
        created_at       TEXT NOT NULL
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS ux_interactions_single
        ON interactions (user_id, resource_id, interaction_type)
        WHERE interaction_type IN ('rating', 'bookmark')""",
    "CREATE INDEX IF NOT EXISTS ix_interactions_resource ON interactions (resource_id)",
    "CREATE INDEX IF NOT EXISTS ix_resources_type ON resources (resource_type)",
    """CREATE TABLE IF NOT EXISTS activity_log (
        id          SERIAL PRIMARY KEY,
        user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        mode        TEXT NOT NULL CHECK (mode IN ('Consumer', 'Producer')),
        action      TEXT NOT NULL,
        resource_id INTEGER REFERENCES resources(id) ON DELETE SET NULL,
        item_title  TEXT,
        item_type   TEXT,
        details     TEXT,
        created_at  TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS ix_activity_user_mode ON activity_log (user_id, mode, created_at)",
]


def init_db(db: str | Path) -> None:
    """Create the ``users``, ``resources`` and ``interactions`` tables if they do not exist.

    Also migrates databases created by earlier versions (adds ``users.email``),
    so existing accounts, content and interactions are kept.
    """
    with get_connection(db) as conn:
        if conn.postgres:
            for statement in POSTGRES_SCHEMA:
                conn.execute(statement)
        else:
            # Write-ahead logging: readers never block the writer and vice versa, so many users
            # can browse while someone publishes. The setting is stored in the database file.
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.raw.executescript(SQLITE_SCHEMA)
            user_columns = {row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
            if "email" not in user_columns:
                conn.execute("ALTER TABLE users ADD COLUMN email TEXT COLLATE NOCASE")
                logger.info("Migrated users table: added email column")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_users_email ON users (email COLLATE NOCASE)")
    backfilled = _backfill_activity_log(db)
    if backfilled:
        logger.info("Activity history: copied %d earlier actions into activity_log", backfilled)
    logger.info("Database schema ready: %s", describe_db_target(db))


def _backfill_activity_log(db: str | Path) -> int:
    """Copy actions that happened before the history log existed (one time only).

    Runs only while ``activity_log`` is empty: earlier ratings, comments and bookmarks become
    Consumer history, and earlier publications become Producer history.
    """
    with get_connection(db) as conn:
        if int(conn.execute("SELECT COUNT(*) AS n FROM activity_log").fetchone()["n"]):
            return 0
        conn.execute(
            """INSERT INTO activity_log (user_id, mode, action, resource_id, item_title, item_type,
                                         details, created_at)
               SELECT i.user_id, 'Consumer',
                      CASE i.interaction_type WHEN 'rating' THEN 'rated'
                                              WHEN 'comment' THEN 'commented' ELSE 'bookmarked' END,
                      i.resource_id, r.title, r.resource_type,
                      CASE WHEN i.interaction_type = 'rating' THEN CAST(i.rating AS TEXT) || ' / 5'
                           WHEN i.interaction_type = 'comment' THEN i.comment ELSE '' END,
                      i.created_at
               FROM interactions i JOIN resources r ON r.id = i.resource_id"""
        )
        conn.execute(
            """INSERT INTO activity_log (user_id, mode, action, resource_id, item_title, item_type,
                                         details, created_at)
               SELECT r.created_by, 'Producer', 'published', r.id, r.title, r.resource_type, '', r.created_at
               FROM resources r
               WHERE r.source = 'user' AND r.created_by IS NOT NULL"""
        )
        return int(conn.execute("SELECT COUNT(*) AS n FROM activity_log").fetchone()["n"])


def sync_courses_to_db(df: pd.DataFrame, db: str | Path) -> int:
    """Upsert processed courses into ``resources`` (keyed by URL).

    Existing rows are updated in place so their IDs - and therefore users'
    ratings, comments and bookmarks - survive re-running the pipeline. Courses
    that no longer pass the CS filter are removed unless users already
    interacted with them.

    Returns:
        Number of courses synced.
    """
    now = _now()
    rows = [
        (
            r.title, r.skills, r.url, r.provider, r.skills, r.level,
            None if pd.isna(r.rating) else float(r.rating), int(r.num_reviews), now,
        )
        for r in df.itertuples(index=False)
    ]
    sql = """
        INSERT INTO resources
            (title, resource_type, description, url, provider, skills, level, rating, num_reviews,
             source, created_at)
        VALUES (?, 'Course', ?, ?, ?, ?, ?, ?, ?, 'coursera', ?)
        ON CONFLICT(url) DO UPDATE SET
            title = excluded.title, description = excluded.description,
            provider = excluded.provider, skills = excluded.skills, level = excluded.level,
            rating = excluded.rating, num_reviews = excluded.num_reviews
    """
    current_urls = {r[2] for r in rows}
    with get_connection(db) as conn:
        conn.executemany(sql, rows)
        existing = conn.execute(
            """SELECT r.id, r.url,
                      (SELECT COUNT(*) FROM interactions i WHERE i.resource_id = r.id) AS n
               FROM resources r WHERE r.source = 'coursera'"""
        ).fetchall()
        stale = [row["id"] for row in existing if row["url"] not in current_urls and int(row["n"]) == 0]
        for resource_id in stale:
            conn.execute("DELETE FROM resources WHERE id = ?", (resource_id,))
    logger.info("Synced %d courses (pruned %d stale)", len(rows), len(stale))
    return len(rows)


# ---- users ------------------------------------------------------------------

def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")
USERNAME_PATTERN = re.compile(r"^[\w.\-]{3,30}$")


USER_MODES = ("Consumer", "Producer")


def create_user(
    db: str | Path, username: str, email: str, password: str, role: str = "Consumer"
) -> tuple[bool, str]:
    """Register a user with username, email and password. Returns ``(success, message)``.

    Every account can act as both a Consumer (learning) and a Producer (sharing); ``role``
    only stores the mode the user starts in (and later, their last active mode).
    Usernames and emails are unique (case-insensitive). Never raises on bad input.
    """
    username = (username or "").strip()
    email = (email or "").strip().lower()
    if not USERNAME_PATTERN.match(username):
        return False, "Username must be 3-30 characters: letters, numbers, '.', '_' or '-'."
    if not EMAIL_PATTERN.match(email):
        return False, "Please enter a valid email address (e.g. name@example.com)."
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters."
    if role not in ("Producer", "Consumer"):
        return False, "Role must be Producer or Consumer."
    salt = secrets.token_hex(16)
    try:
        with get_connection(db) as conn:
            if conn.execute("SELECT 1 FROM users WHERE lower(username) = lower(?)", (username,)).fetchone():
                return False, "That username is already taken."
            if conn.execute("SELECT 1 FROM users WHERE lower(email) = lower(?)", (email,)).fetchone():
                return False, "An account with that email already exists."
            conn.execute(
                "INSERT INTO users (username, email, password_hash, salt, role, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (username, email, _hash_password(password, salt), salt, role, _now()),
            )
    except _integrity_errors():
        return False, "That username or email is already registered."
    return True, "Account created - you can log in now."


def authenticate_user(db: str | Path, username: str, password: str) -> Optional[dict[str, Any]]:
    """Return ``{"id", "username", "role"}`` for valid credentials, else ``None``."""
    with get_connection(db) as conn:
        row = conn.execute(
            "SELECT id, username, role, password_hash, salt FROM users WHERE lower(username) = lower(?)",
            ((username or "").strip(),),
        ).fetchone()
    if row is None:
        return None
    if not hmac.compare_digest(row["password_hash"], _hash_password(password or "", row["salt"])):
        return None
    return {"id": int(row["id"]), "username": row["username"], "role": row["role"]}


def get_user(db: str | Path, user_id: int) -> Optional[dict[str, Any]]:
    """The current account record (``id``, ``username``, ``role``) read fresh from the database,
    or ``None`` if the account no longer exists. Used on every page load so a login always
    reflects the database, whichever device made the last change."""
    with get_connection(db) as conn:
        row = conn.execute("SELECT id, username, role FROM users WHERE id = ?", (user_id,)).fetchone()
    return {"id": int(row["id"]), "username": row["username"], "role": row["role"]} if row else None


def get_user_profile(db: str | Path, user_id: int) -> Optional[dict[str, Any]]:
    """Account details for the profile page (no password data)."""
    with get_connection(db) as conn:
        return conn.execute(
            "SELECT id, username, email, role, created_at FROM users WHERE id = ?", (user_id,)
        ).fetchone()


def update_user_email(db: str | Path, user_id: int, email: str) -> tuple[bool, str]:
    """Set or change a user's email (used for accounts created before emails were required)."""
    email = (email or "").strip().lower()
    if not EMAIL_PATTERN.match(email):
        return False, "Please enter a valid email address (e.g. name@example.com)."
    try:
        with get_connection(db) as conn:
            if conn.execute("SELECT 1 FROM users WHERE lower(email) = lower(?) AND id <> ?",
                            (email, user_id)).fetchone():
                return False, "An account with that email already exists."
            conn.execute("UPDATE users SET email = ? WHERE id = ?", (email, user_id))
    except _integrity_errors():
        return False, "An account with that email already exists."
    return True, "Email saved."


def set_user_mode(db: str | Path, user_id: int, mode: str) -> None:
    """Remember the user's active mode ("Consumer" or "Producer") for their next login.

    Raises:
        ValueError: If ``mode`` is not a valid mode.
    """
    if mode not in USER_MODES:
        raise ValueError(f"Mode must be one of {USER_MODES}.")
    with get_connection(db) as conn:
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (mode, user_id))


def count_community(db: str | Path) -> dict[str, int]:
    """Members by what they actually do (one person can be both):

    * ``members``   - all accounts
    * ``producers`` - members who have shared at least one summary, video or training
    * ``consumers`` - members who have rated, commented on or bookmarked anything
    """
    with get_connection(db) as conn:
        members = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
        producers = conn.execute(
            "SELECT COUNT(DISTINCT created_by) AS n FROM resources "
            "WHERE source = 'user' AND created_by IS NOT NULL"
        ).fetchone()["n"]
        consumers = conn.execute("SELECT COUNT(DISTINCT user_id) AS n FROM interactions").fetchone()["n"]
    return {"members": int(members), "producers": int(producers), "consumers": int(consumers)}


def count_users_by_role(db: str | Path) -> dict[str, int]:
    """``{"Producer": n, "Consumer": m}`` (zero when a role has no users)."""
    counts = {"Producer": 0, "Consumer": 0}
    with get_connection(db) as conn:
        for row in conn.execute("SELECT role, COUNT(*) AS n FROM users GROUP BY role").fetchall():
            counts[row["role"]] = int(row["n"])
    return counts


def count_resources_by_type(db: str | Path) -> dict[str, int]:
    """Number of resources per type: Summary, Video, Training and Course."""
    counts = {"Summary": 0, "Video": 0, "Training": 0, "Course": 0}
    with get_connection(db) as conn:
        for row in conn.execute(
            "SELECT resource_type, COUNT(*) AS n FROM resources GROUP BY resource_type"
        ).fetchall():
            counts[row["resource_type"]] = int(row["n"])
    return counts


# ---- resources --------------------------------------------------------------

def add_resource(
    db: str | Path,
    *,
    title: str,
    resource_type: str,
    created_by: int,
    description: str = "",
    content: str = "",
    url: str | None = None,
    video_url: str | None = None,
    skills: str = "",
    level: str = "Mixed",
    provider: str = "",
) -> tuple[bool, str]:
    """Add a producer-created resource (Summary, Video or Training). Returns ``(success, message)``."""
    title = (title or "").strip()
    if not title:
        return False, "Title is required."
    if resource_type not in ("Summary", "Video", "Training"):
        return False, "Resource type must be Summary, Video or Training."
    if resource_type == "Video" and not (video_url or "").strip():
        return False, "A video URL is required for Video resources."
    if resource_type == "Summary" and not (content or "").strip():
        return False, "A summary needs text content or an uploaded file."
    try:
        with get_connection(db) as conn:
            conn.execute(
                """INSERT INTO resources (title, resource_type, description, content, url, video_url,
                                          provider, skills, level, source, created_by, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'user', ?, ?)""",
                (title, resource_type, description.strip(), content, (url or "").strip() or None,
                 (video_url or "").strip() or None, provider.strip(), skills.strip(), level,
                 created_by, _now()),
            )
    except _integrity_errors():
        return False, "A resource with that link already exists."
    return True, f"{resource_type} '{title}' published."


RESOURCE_COLUMNS = ("r.id, r.title, r.resource_type, r.description, r.content, r.url, r.video_url, "
                    "r.provider, r.skills, r.level, r.rating, r.num_reviews, r.source, r.created_by, "
                    "r.created_at")


def list_resources(
    db: str | Path,
    resource_types: list[str] | None = None,
    search: str = "",
    level: str | None = None,
    created_by: int | None = None,
    limit: int = 200,
) -> pd.DataFrame:
    """List resources with engagement stats (average user rating, rating/comment/bookmark counts)."""
    clauses, params = [], []
    if resource_types:
        clauses.append(f"r.resource_type IN ({','.join('?' * len(resource_types))})")
        params.extend(resource_types)
    if search.strip():
        clauses.append("(lower(r.title) LIKE ? OR lower(COALESCE(r.skills, '')) LIKE ? "
                       "OR lower(COALESCE(r.description, '')) LIKE ?)")
        params.extend([f"%{search.strip().lower()}%"] * 3)
    if level and level != "All":
        clauses.append("r.level = ?")
        params.append(level)
    if created_by is not None:
        clauses.append("r.created_by = ?")
        params.append(created_by)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT {RESOURCE_COLUMNS}, u.username AS author,
               AVG(CASE WHEN i.interaction_type = 'rating' THEN i.rating END)      AS user_rating,
               SUM(CASE WHEN i.interaction_type = 'rating'   THEN 1 ELSE 0 END)    AS rating_count,
               SUM(CASE WHEN i.interaction_type = 'comment'  THEN 1 ELSE 0 END)    AS comment_count,
               SUM(CASE WHEN i.interaction_type = 'bookmark' THEN 1 ELSE 0 END)    AS bookmark_count
        FROM resources r
        LEFT JOIN users u ON u.id = r.created_by
        LEFT JOIN interactions i ON i.resource_id = r.id
        {where}
        GROUP BY r.id, u.username
        ORDER BY r.created_at DESC, r.id DESC
        LIMIT ?
    """
    with get_connection(db) as conn:
        df = conn.query_df(sql, [*params, limit])
    df["user_rating"] = pd.to_numeric(df["user_rating"], errors="coerce")   # Decimal on PostgreSQL
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    for col in ("rating_count", "comment_count", "bookmark_count"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


# ---- history (activity log) ---------------------------------------------------

HISTORY_ACTIONS = {
    "searched": "Searched",
    "looked_up_similar": "Looked up similar courses",
    "rated": "Rated",
    "commented": "Commented",
    "bookmarked": "Bookmarked",
    "removed_bookmark": "Removed bookmark",
    "published": "Published",
}


def log_activity(
    db: str | Path,
    user_id: int,
    mode: str,
    action: str,
    resource_id: Optional[int] = None,
    details: str = "",
) -> None:
    """Record one action in the member's history for the given mode.

    The resource's title and type are copied into the log, so history stays readable even if
    the resource is later removed.

    Raises:
        ValueError: If ``mode`` or ``action`` is unknown.
    """
    if mode not in USER_MODES:
        raise ValueError(f"Mode must be one of {USER_MODES}.")
    if action not in HISTORY_ACTIONS:
        raise ValueError(f"Unknown history action {action!r}.")
    with get_connection(db) as conn:
        title = rtype = None
        if resource_id is not None:
            row = conn.execute("SELECT title, resource_type FROM resources WHERE id = ?",
                               (resource_id,)).fetchone()
            if row:
                title, rtype = row["title"], row["resource_type"]
        conn.execute(
            """INSERT INTO activity_log (user_id, mode, action, resource_id, item_title, item_type,
                                         details, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, mode, action, resource_id, title, rtype, (details or "")[:500], _now()),
        )


def get_activity_log(
    db: str | Path, user_id: int, mode: Optional[str] = None, limit: int = 1000
) -> pd.DataFrame:
    """The member's history, newest first, optionally for one mode only.

    Columns: ``created_at``, ``mode``, ``action``, ``action_label``, ``item_title``,
    ``item_type``, ``details``, ``resource_id``.
    """
    clauses, params = ["user_id = ?"], [user_id]
    if mode is not None:
        clauses.append("mode = ?")
        params.append(mode)
    with get_connection(db) as conn:
        df = conn.query_df(
            f"""SELECT created_at, mode, action, item_title, item_type, details, resource_id
                FROM activity_log WHERE {' AND '.join(clauses)}
                ORDER BY created_at DESC, id DESC LIMIT ?""",
            [*params, limit],
        )
    df.insert(3, "action_label", df["action"].map(HISTORY_ACTIONS).fillna(df["action"]))
    return df


def get_latest_resource_id(db: str | Path, user_id: int) -> Optional[int]:
    """ID of the most recent resource this member published (used to log a new publication)."""
    with get_connection(db) as conn:
        row = conn.execute(
            "SELECT id FROM resources WHERE created_by = ? ORDER BY id DESC LIMIT 1", (user_id,)
        ).fetchone()
    return int(row["id"]) if row else None


def get_resource_id_by_url(db: str | Path, url: str) -> Optional[int]:
    """Look up a resource ID by its URL (used to link AI results to engagement data)."""
    with get_connection(db) as conn:
        row = conn.execute("SELECT id FROM resources WHERE url = ?", (url,)).fetchone()
    return int(row["id"]) if row else None


# ---- interactions -----------------------------------------------------------

def toggle_bookmark(db: str | Path, user_id: int, resource_id: int) -> bool:
    """Add or remove a bookmark. Returns ``True`` if the resource is now bookmarked."""
    with get_connection(db) as conn:
        cur = conn.execute(
            "DELETE FROM interactions WHERE user_id=? AND resource_id=? AND interaction_type='bookmark'",
            (user_id, resource_id),
        )
        if cur.rowcount:
            return False
        conn.execute(
            "INSERT INTO interactions (user_id, resource_id, interaction_type, created_at) "
            "VALUES (?, ?, 'bookmark', ?)",
            (user_id, resource_id, _now()),
        )
    return True


def is_bookmarked(db: str | Path, user_id: int, resource_id: int) -> bool:
    """Whether the user has bookmarked the resource."""
    with get_connection(db) as conn:
        row = conn.execute(
            "SELECT 1 AS hit FROM interactions WHERE user_id=? AND resource_id=? AND interaction_type='bookmark'",
            (user_id, resource_id),
        ).fetchone()
    return row is not None


def rate_resource(db: str | Path, user_id: int, resource_id: int, rating: int) -> None:
    """Create or update the user's 1-5 rating for a resource.

    Raises:
        ValueError: If ``rating`` is outside 1-5.
    """
    if not 1 <= int(rating) <= 5:
        raise ValueError("Rating must be between 1 and 5.")
    with get_connection(db) as conn:
        conn.execute(
            """INSERT INTO interactions (user_id, resource_id, interaction_type, rating, created_at)
               VALUES (?, ?, 'rating', ?, ?)
               ON CONFLICT (user_id, resource_id, interaction_type)
                   WHERE interaction_type IN ('rating', 'bookmark')
               DO UPDATE SET rating = excluded.rating, created_at = excluded.created_at""",
            (user_id, resource_id, int(rating), _now()),
        )


def get_user_rating(db: str | Path, user_id: int, resource_id: int) -> Optional[int]:
    """The user's own rating for a resource, if any."""
    with get_connection(db) as conn:
        row = conn.execute(
            "SELECT rating FROM interactions WHERE user_id=? AND resource_id=? AND interaction_type='rating'",
            (user_id, resource_id),
        ).fetchone()
    return int(row["rating"]) if row else None


def add_comment(db: str | Path, user_id: int, resource_id: int, comment: str) -> bool:
    """Add a comment. Empty comments are ignored and return ``False``."""
    text = (comment or "").strip()
    if not text:
        return False
    with get_connection(db) as conn:
        conn.execute(
            "INSERT INTO interactions (user_id, resource_id, interaction_type, comment, created_at) "
            "VALUES (?, ?, 'comment', ?, ?)",
            (user_id, resource_id, text[:2000], _now()),
        )
    return True


def get_comments(db: str | Path, resource_id: int) -> pd.DataFrame:
    """Comments on a resource, newest first."""
    with get_connection(db) as conn:
        return conn.query_df(
            """SELECT u.username, i.comment, i.created_at FROM interactions i
               JOIN users u ON u.id = i.user_id
               WHERE i.resource_id = ? AND i.interaction_type = 'comment'
               ORDER BY i.created_at DESC, i.id DESC""",
            [resource_id],
        )


def get_user_bookmarks(db: str | Path, user_id: int) -> pd.DataFrame:
    """All resources the user has bookmarked, newest bookmark first."""
    with get_connection(db) as conn:
        df = conn.query_df(
            f"""SELECT {RESOURCE_COLUMNS} FROM interactions i JOIN resources r ON r.id = i.resource_id
                WHERE i.user_id = ? AND i.interaction_type = 'bookmark'
                ORDER BY i.created_at DESC, i.id DESC""",
            [user_id],
        )
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    return df


def get_user_interactions(db: str | Path, user_id: int) -> pd.DataFrame:
    """Every rating, comment and bookmark the user made, with the resource's type, level and
    skills (used by the Profile "My Progress" charts), oldest first."""
    with get_connection(db) as conn:
        return conn.query_df(
            """SELECT i.interaction_type, i.rating, i.created_at,
                      r.id AS resource_id, r.title, r.resource_type, r.level, r.skills
               FROM interactions i JOIN resources r ON r.id = i.resource_id
               WHERE i.user_id = ?
               ORDER BY i.created_at, i.id""",
            [user_id],
        )


def get_user_activity(db: str | Path, user_id: int) -> pd.DataFrame:
    """Ratings and comments the user has made, newest first (bookmarks are listed separately)."""
    with get_connection(db) as conn:
        return conn.query_df(
            """SELECT i.interaction_type, i.rating, i.comment, i.created_at,
                      r.id AS resource_id, r.title, r.resource_type
               FROM interactions i JOIN resources r ON r.id = i.resource_id
               WHERE i.user_id = ? AND i.interaction_type IN ('rating', 'comment')
               ORDER BY i.created_at DESC, i.id DESC""",
            [user_id],
        )


def get_interactions_on_user_content(db: str | Path, user_id: int) -> pd.DataFrame:
    """Ratings, comments and bookmarks other users made on this user's videos, summaries
    and trainings, newest first."""
    with get_connection(db) as conn:
        return conn.query_df(
            """SELECT u.username, i.interaction_type, i.rating, i.comment, i.created_at,
                      r.id AS resource_id, r.title, r.resource_type
               FROM interactions i
               JOIN resources r ON r.id = i.resource_id
               JOIN users u ON u.id = i.user_id
               WHERE r.created_by = ?
               ORDER BY i.created_at DESC, i.id DESC""",
            [user_id],
        )


# =============================================================================
# Orchestration
# =============================================================================

def summary_path(config: dict[str, Any]) -> Path:
    """Where the pipeline summary JSON is written (``paths.summary_path`` or next to the export)."""
    configured = config.get("paths", {}).get("summary_path")
    if configured:
        return Path(configured)
    return Path(config["paths"]["processed_data_path"]).with_name("pipeline_summary.json")


def summarize_pipeline(
    raw: pd.DataFrame,
    validation: ValidationReport,
    cleaned: pd.DataFrame,
    cs_only: pd.DataFrame,
    processed: pd.DataFrame,
    export_path: str | Path | None = None,
) -> dict[str, Any]:
    """Step 7 (Summary): row counts and changes at every stage of the pipeline.

    Returns a JSON-serialisable dict with ``stages`` (one row per step), the validation
    report, cleaning statistics, a short dataset profile and a readable ``text`` version.
    """
    clean_stats = dict(cleaned.attrs.get("cleaning_stats", {}))
    vcounts = validation.counts()
    removed_unusable = clean_stats.get("dropped_missing_title_or_url", 0)
    removed_dupes = clean_stats.get("duplicates_removed", 0)
    cleared = clean_stats.get("invalid_ratings_cleared", 0)
    non_cs = len(cleaned) - len(cs_only)
    stages = [
        {"stage": "Load", "rows": int(len(raw)),
         "change": 0, "details": f"{len(raw)} rows x {raw.shape[1]} columns read from the raw CSV"},
        {"stage": "Validate", "rows": int(len(raw)), "change": 0,
         "details": f"{vcounts['pass']} passed, {vcounts['warn']} warning(s), {vcounts['fail']} failed"},
        {"stage": "Clean", "rows": int(len(cleaned)), "change": int(len(cleaned) - len(raw)),
         "details": _clean_details(clean_stats)},
        {"stage": "Filter (CS only)", "rows": int(len(cs_only)), "change": -int(non_cs),
         "details": f"kept {len(cs_only)} Computer Science / IT courses, removed {non_cs} others"},
        {"stage": "Transform", "rows": int(len(processed)), "change": 0,
         "details": "added combined_features (title x2 + skills + level) and course_id"},
        {"stage": "Export", "rows": int(len(processed)), "change": 0,
         "details": f"saved to {Path(export_path).name}" if export_path
                    else "ready to save as cleaned_courses.csv (preview, file not rewritten)"},
    ]
    ratings = pd.to_numeric(processed.get("rating", pd.Series(dtype=float)), errors="coerce")
    dataset = {
        "courses": int(len(processed)),
        "providers": int(processed["provider"].nunique()) if "provider" in processed else 0,
        "levels": {str(k): int(v) for k, v in processed["level"].value_counts().items()}
        if "level" in processed else {},
        "average_rating": None if ratings.dropna().empty else round(float(ratings.mean()), 2),
        "courses_without_rating": int(ratings.isna().sum()),
    }
    summary = {
        "generated_at": _now(),
        "rows_loaded": int(len(raw)),
        "rows_exported": int(len(processed)),
        "stages": stages,
        "validation": validation.to_dict(),
        "cleaning": clean_stats,
        "dataset": dataset,
    }
    summary["text"] = format_pipeline_summary(summary)
    return summary


def _clean_details(stats: dict[str, int]) -> str:
    """Readable description of the Clean step that only mentions what actually happened."""
    removed = []
    if stats.get("dropped_missing_title_or_url"):
        removed.append(f"{stats['dropped_missing_title_or_url']} without title/URL")
    if stats.get("duplicates_removed"):
        removed.append(f"{stats['duplicates_removed']} duplicates")
    parts = [("removed " + " and ".join(removed)) if removed else "no rows removed"]
    filled = []
    if stats.get("missing_skills_filled"):
        filled.append(f"{stats['missing_skills_filled']} missing skills")
    if stats.get("missing_price_filled"):
        filled.append(f"{stats['missing_price_filled']} missing prices")
    if filled:
        parts.append("filled " + " and ".join(filled))
    if stats.get("missing_ratings_kept_empty"):
        parts.append(f"{stats['missing_ratings_kept_empty']} missing ratings left empty")
    if stats.get("invalid_ratings_cleared"):
        parts.append(f"{stats['invalid_ratings_cleared']} invalid ratings cleared")
    return "; ".join(parts)


def format_pipeline_summary(summary: dict[str, Any]) -> str:
    """Readable multi-line version of a pipeline summary (terminal and logs)."""
    lines = ["Pipeline summary", "-" * 72]
    for stage in summary["stages"]:
        change = f"({stage['change']:+d})" if stage["change"] else ""
        lines.append(f"{stage['stage']:<17}{stage['rows']:>6} rows {change:<8} {stage['details']}")
    lines.append("-" * 72)
    lines.append(f"{summary['rows_loaded']} rows loaded -> {summary['rows_exported']} CS courses exported")
    return "\n".join(lines)


def process_dataset(
    config: dict[str, Any] | None = None, export: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Load -> Validate -> Clean -> Filter -> Transform -> Export -> Summary.

    Args:
        config: Parsed configuration (defaults to ``config.yaml``).
        export: Write ``cleaned_courses.csv`` and ``pipeline_summary.json`` when True.

    Returns:
        ``(processed_df, summary_dict)``.

    Raises:
        ValueError: If validation finds a blocking problem (empty file, missing required
            columns or invalid config values).
    """
    config = config or load_config()
    paths = config["paths"]
    raw = load_raw_data(paths["raw_data_path"])                       # 1. Load
    validation = validate_data(raw, config)                           # 2. Validate
    for warning in validation.warnings:
        logger.warning("Validation: %s", warning)
    validation.raise_if_failed()
    logger.info("Validation passed (%s)", validation.counts())
    cleaned = clean_data(raw, config)                                 # 3. Clean
    cs_only = filter_cs_courses(cleaned, config)                      # 4. Filter
    processed = build_combined_features(cs_only)                      # 5. Transform
    export_path = export_processed(processed, paths["processed_data_path"]) if export else None  # 6.
    summary = summarize_pipeline(raw, validation, cleaned, cs_only, processed, export_path)        # 7.
    if export:
        out = summary_path(config)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Pipeline summary written to %s", out.name)
    for line in summary["text"].splitlines():
        logger.info(line)
    return processed, summary


def run_pipeline(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Full pipeline (``process_dataset``) followed by the database sync.

    Returns:
        The processed, CS-only DataFrame.
    """
    config = config or load_config()
    processed, _ = process_dataset(config, export=True)
    db = resolve_db_target(config)          # DATABASE_URL (PostgreSQL) if set, else SQLite file
    init_db(db)
    sync_courses_to_db(processed, db)
    return processed


if __name__ == "__main__":
    _config = load_config()
    setup_logging(_config.get("logging", {}).get("level", "INFO"))
    result = run_pipeline(_config)
    print(f"\nDone: {len(result)} Computer Science courses ready.")
    print(result["level"].value_counts().to_string()) 