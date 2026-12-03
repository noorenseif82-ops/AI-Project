"""
Data preprocessing, Computer Science filtering and SQLite persistence for TechBridge.

Pipeline (``run_pipeline``):
    1. load the raw Coursera CSV
    2. rename columns, split "level, type and duration", parse review counts
    3. handle missing values and duplicates, normalize text
    4. keep only Computer Science / IT courses (title-first keyword filter)
    5. engineer ``combined_features`` (title + skills + level) for the AI model
    6. export ``cleaned_courses.csv`` and sync the courses into SQLite

The second half of this module is the SQLite layer used by the Streamlit app:
schema creation, course sync, users (PBKDF2-hashed passwords), resources and
interactions (ratings, comments, bookmarks).

Run directly to (re)build the processed dataset and database::

    python -m src.data_processor
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import sqlite3
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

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
    """Read the raw Coursera CSV.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If the file is empty.
    """
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Place the Coursera CSV there "
            "(see README) or update paths.raw_data_path in config.yaml."
        )
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Raw dataset at {path} is empty.")
    logger.info("Loaded %d raw rows from %s", len(df), path)
    return df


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

    # Unusable rows.
    out["title"] = out["title"].astype("string").str.strip()
    out["url"] = out["url"].astype("string").str.strip()
    out = out.dropna(subset=["title", "url"])
    out = out[(out["title"] != "") & (out["url"] != "")]

    # Duplicates: exact rows, then same URL, then same title from the same provider.
    before = len(out)
    out = out.drop_duplicates()
    out = out.drop_duplicates(subset=["url"])
    out = out.drop_duplicates(subset=["title", "provider"])
    logger.info("Removed %d duplicate rows", before - len(out))

    # Structured fields.
    parsed = out["level_type_duration"].apply(
        lambda v: split_level_type_duration(v, valid_levels, default_level)
    )
    out["level"] = parsed.str[0]
    out["course_type"] = parsed.str[1]
    out["duration"] = parsed.str[2]
    out["num_reviews"] = out["num_reviews"].apply(parse_review_count).astype(int)
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    out.loc[(out["rating"] < 0) | (out["rating"] > 5), "rating"] = np.nan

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

    return out.drop(columns=["level_type_duration"]).reset_index(drop=True)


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
# SQLite layer
# =============================================================================

SCHEMA = """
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
"""


@contextmanager
def get_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys on; commit on success, roll back on error."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path) -> None:
    """Create the ``users``, ``resources`` and ``interactions`` tables if they do not exist.

    Also migrates databases created by earlier versions (adds ``users.email``),
    so existing accounts, content and interactions are kept.
    """
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)
        user_columns = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
        if "email" not in user_columns:
            conn.execute("ALTER TABLE users ADD COLUMN email TEXT COLLATE NOCASE")
            logger.info("Migrated users table: added email column")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_users_email ON users (email COLLATE NOCASE)")
    logger.info("SQLite schema ready at %s", db_path)


def sync_courses_to_db(df: pd.DataFrame, db_path: str | Path) -> int:
    """Upsert processed courses into ``resources`` (keyed by URL).

    Existing rows are updated in place so their IDs - and therefore users'
    ratings, comments and bookmarks - survive re-running the pipeline.

    Returns:
        Number of courses synced.
    """
    rows = [
        (
            r.title, r.skills, r.url, r.provider, r.skills, r.level,
            None if pd.isna(r.rating) else float(r.rating), int(r.num_reviews),
        )
        for r in df.itertuples(index=False)
    ]
    sql = """
        INSERT INTO resources
            (title, resource_type, description, url, provider, skills, level, rating, num_reviews, source)
        VALUES (?, 'Course', ?, ?, ?, ?, ?, ?, ?, 'coursera')
        ON CONFLICT(url) DO UPDATE SET
            title = excluded.title, description = excluded.description,
            provider = excluded.provider, skills = excluded.skills, level = excluded.level,
            rating = excluded.rating, num_reviews = excluded.num_reviews
    """
    current_urls = [r[2] for r in rows]
    with get_connection(db_path) as conn:
        conn.executemany(sql, rows)
        # Prune Coursera courses that no longer pass the filter, unless users
        # have already rated, commented on or bookmarked them.
        conn.execute("CREATE TEMP TABLE _current_urls (url TEXT PRIMARY KEY)")
        conn.executemany("INSERT OR IGNORE INTO _current_urls VALUES (?)", [(u,) for u in current_urls])
        pruned = conn.execute(
            """DELETE FROM resources
               WHERE source = 'coursera'
                 AND url NOT IN (SELECT url FROM _current_urls)
                 AND id NOT IN (SELECT resource_id FROM interactions)"""
        ).rowcount
    logger.info("Synced %d courses into SQLite (pruned %d stale)", len(rows), pruned)
    return len(rows)


# ---- users ------------------------------------------------------------------

def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")
USERNAME_PATTERN = re.compile(r"^[\w.\-]{3,30}$")


def create_user(
    db_path: str | Path, username: str, email: str, password: str, role: str
) -> tuple[bool, str]:
    """Register a user with username, email and password. Returns ``(success, message)``.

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
    with get_connection(db_path) as conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            return False, "That username is already taken."
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            return False, "An account with that email already exists."
        try:
            conn.execute(
                "INSERT INTO users (username, email, password_hash, salt, role) VALUES (?, ?, ?, ?, ?)",
                (username, email, _hash_password(password, salt), salt, role),
            )
        except sqlite3.IntegrityError:
            return False, "That username or email is already registered."
    return True, "Account created - you can log in now."


def authenticate_user(db_path: str | Path, username: str, password: str) -> Optional[dict[str, Any]]:
    """Return ``{"id", "username", "role"}`` for valid credentials, else ``None``."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, role, password_hash, salt FROM users WHERE username = ?",
            ((username or "").strip(),),
        ).fetchone()
    if row is None:
        return None
    if not hmac.compare_digest(row["password_hash"], _hash_password(password or "", row["salt"])):
        return None
    return {"id": row["id"], "username": row["username"], "role": row["role"]}


def get_user_profile(db_path: str | Path, user_id: int) -> Optional[dict[str, Any]]:
    """Account details for the profile page (no password data)."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, role, created_at FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return dict(row) if row else None


def update_user_email(db_path: str | Path, user_id: int, email: str) -> tuple[bool, str]:
    """Set or change a user's email (used for accounts created before emails were required)."""
    email = (email or "").strip().lower()
    if not EMAIL_PATTERN.match(email):
        return False, "Please enter a valid email address (e.g. name@example.com)."
    try:
        with get_connection(db_path) as conn:
            conn.execute("UPDATE users SET email = ? WHERE id = ?", (email, user_id))
    except sqlite3.IntegrityError:
        return False, "An account with that email already exists."
    return True, "Email saved."


def count_users_by_role(db_path: str | Path) -> dict[str, int]:
    """``{"Producer": n, "Consumer": m}`` (zero when a role has no users)."""
    counts = {"Producer": 0, "Consumer": 0}
    with get_connection(db_path) as conn:
        for row in conn.execute("SELECT role, COUNT(*) AS n FROM users GROUP BY role"):
            counts[row["role"]] = int(row["n"])
    return counts


def count_resources_by_type(db_path: str | Path) -> dict[str, int]:
    """Number of resources per type: Summary, Video, Training and Course."""
    counts = {"Summary": 0, "Video": 0, "Training": 0, "Course": 0}
    with get_connection(db_path) as conn:
        for row in conn.execute("SELECT resource_type, COUNT(*) AS n FROM resources GROUP BY resource_type"):
            counts[row["resource_type"]] = int(row["n"])
    return counts


# ---- resources --------------------------------------------------------------

def add_resource(
    db_path: str | Path,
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
        with get_connection(db_path) as conn:
            conn.execute(
                """INSERT INTO resources (title, resource_type, description, content, url, video_url,
                                          provider, skills, level, source, created_by)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'user', ?)""",
                (title, resource_type, description.strip(), content, (url or "").strip() or None,
                 (video_url or "").strip() or None, provider.strip(), skills.strip(), level, created_by),
            )
    except sqlite3.IntegrityError:
        return False, "A resource with that link already exists."
    return True, f"{resource_type} '{title}' published."


def list_resources(
    db_path: str | Path,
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
        clauses.append("(r.title LIKE ? OR r.skills LIKE ? OR r.description LIKE ?)")
        params.extend([f"%{search.strip()}%"] * 3)
    if level and level != "All":
        clauses.append("r.level = ?")
        params.append(level)
    if created_by is not None:
        clauses.append("r.created_by = ?")
        params.append(created_by)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT r.*, u.username AS author,
               AVG(CASE WHEN i.interaction_type = 'rating' THEN i.rating END) AS user_rating,
               SUM(i.interaction_type = 'rating')   AS rating_count,
               SUM(i.interaction_type = 'comment')  AS comment_count,
               SUM(i.interaction_type = 'bookmark') AS bookmark_count
        FROM resources r
        LEFT JOIN users u ON u.id = r.created_by
        LEFT JOIN interactions i ON i.resource_id = r.id
        {where}
        GROUP BY r.id
        ORDER BY r.created_at DESC, r.id DESC
        LIMIT ?
    """
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=[*params, limit])
    for col in ("rating_count", "comment_count", "bookmark_count"):
        df[col] = df[col].fillna(0).astype(int)
    return df


def get_resource_id_by_url(db_path: str | Path, url: str) -> Optional[int]:
    """Look up a resource ID by its URL (used to link AI results to engagement data)."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT id FROM resources WHERE url = ?", (url,)).fetchone()
    return int(row["id"]) if row else None


# ---- interactions -----------------------------------------------------------

def toggle_bookmark(db_path: str | Path, user_id: int, resource_id: int) -> bool:
    """Add or remove a bookmark. Returns ``True`` if the resource is now bookmarked."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM interactions WHERE user_id=? AND resource_id=? AND interaction_type='bookmark'",
            (user_id, resource_id),
        )
        if cur.rowcount:
            return False
        conn.execute(
            "INSERT INTO interactions (user_id, resource_id, interaction_type) VALUES (?, ?, 'bookmark')",
            (user_id, resource_id),
        )
    return True


def is_bookmarked(db_path: str | Path, user_id: int, resource_id: int) -> bool:
    """Whether the user has bookmarked the resource."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM interactions WHERE user_id=? AND resource_id=? AND interaction_type='bookmark'",
            (user_id, resource_id),
        ).fetchone()
    return row is not None


def rate_resource(db_path: str | Path, user_id: int, resource_id: int, rating: int) -> None:
    """Create or update the user's 1-5 rating for a resource.

    Raises:
        ValueError: If ``rating`` is outside 1-5.
    """
    if not 1 <= int(rating) <= 5:
        raise ValueError("Rating must be between 1 and 5.")
    with get_connection(db_path) as conn:
        conn.execute(
            """INSERT INTO interactions (user_id, resource_id, interaction_type, rating)
               VALUES (?, ?, 'rating', ?)
               ON CONFLICT (user_id, resource_id, interaction_type)
                   WHERE interaction_type IN ('rating', 'bookmark')
               DO UPDATE SET rating = excluded.rating, created_at = datetime('now')""",
            (user_id, resource_id, int(rating)),
        )


def get_user_rating(db_path: str | Path, user_id: int, resource_id: int) -> Optional[int]:
    """The user's own rating for a resource, if any."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT rating FROM interactions WHERE user_id=? AND resource_id=? AND interaction_type='rating'",
            (user_id, resource_id),
        ).fetchone()
    return int(row["rating"]) if row else None


def add_comment(db_path: str | Path, user_id: int, resource_id: int, comment: str) -> bool:
    """Add a comment. Empty comments are ignored and return ``False``."""
    text = (comment or "").strip()
    if not text:
        return False
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO interactions (user_id, resource_id, interaction_type, comment) VALUES (?, ?, 'comment', ?)",
            (user_id, resource_id, text[:2000]),
        )
    return True


def get_comments(db_path: str | Path, resource_id: int) -> pd.DataFrame:
    """Comments on a resource, newest first."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """SELECT u.username, i.comment, i.created_at FROM interactions i
               JOIN users u ON u.id = i.user_id
               WHERE i.resource_id = ? AND i.interaction_type = 'comment'
               ORDER BY i.created_at DESC, i.id DESC""",
            conn, params=[resource_id],
        )


def get_user_bookmarks(db_path: str | Path, user_id: int) -> pd.DataFrame:
    """All resources the user has bookmarked, newest bookmark first."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """SELECT r.* FROM interactions i JOIN resources r ON r.id = i.resource_id
               WHERE i.user_id = ? AND i.interaction_type = 'bookmark'
               ORDER BY i.created_at DESC, i.id DESC""",
            conn, params=[user_id],
        )


def get_user_interactions(db_path: str | Path, user_id: int) -> pd.DataFrame:
    """Every rating, comment and bookmark the user made, with the resource's type, level and
    skills (used by the Profile "My Progress" charts), oldest first."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """SELECT i.interaction_type, i.rating, i.created_at,
                      r.id AS resource_id, r.title, r.resource_type, r.level, r.skills
               FROM interactions i JOIN resources r ON r.id = i.resource_id
               WHERE i.user_id = ?
               ORDER BY i.created_at, i.id""",
            conn, params=[user_id],
        )


def get_user_activity(db_path: str | Path, user_id: int) -> pd.DataFrame:
    """Ratings and comments the user has made, newest first (bookmarks are listed separately)."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """SELECT i.interaction_type, i.rating, i.comment, i.created_at,
                      r.id AS resource_id, r.title, r.resource_type
               FROM interactions i JOIN resources r ON r.id = i.resource_id
               WHERE i.user_id = ? AND i.interaction_type IN ('rating', 'comment')
               ORDER BY i.created_at DESC, i.id DESC""",
            conn, params=[user_id],
        )


def get_interactions_on_user_content(db_path: str | Path, user_id: int) -> pd.DataFrame:
    """Ratings, comments and bookmarks other users made on this user's videos, summaries
    and trainings, newest first."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """SELECT u.username, i.interaction_type, i.rating, i.comment, i.created_at,
                      r.id AS resource_id, r.title, r.resource_type
               FROM interactions i
               JOIN resources r ON r.id = i.resource_id
               JOIN users u ON u.id = i.user_id
               WHERE r.created_by = ?
               ORDER BY i.created_at DESC, i.id DESC""",
            conn, params=[user_id],
        )


# =============================================================================
# Orchestration
# =============================================================================

def run_pipeline(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run load -> clean -> CS filter -> features -> export -> SQLite sync.

    Returns:
        The processed, CS-only DataFrame.
    """
    config = config or load_config()
    paths = config["paths"]
    raw = load_raw_data(paths["raw_data_path"])
    cleaned = clean_data(raw, config)
    cs_only = filter_cs_courses(cleaned, config)
    processed = build_combined_features(cs_only)
    export_processed(processed, paths["processed_data_path"])
    init_db(paths["db_path"])
    sync_courses_to_db(processed, paths["db_path"])
    return processed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    result = run_pipeline()
    print(f"\nDone: {len(result)} Computer Science courses ready.")
    print(result["level"].value_counts().to_string()) 