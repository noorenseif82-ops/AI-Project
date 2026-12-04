"""
TechBridge — Smart Academic Hub & AI Course Recommender (Streamlit app).

Run with::

    streamlit run app.py

Pages:
    * Home                  - overview, community and content counts
    * Smart Resources & AI  - model quality, skill/topic search, similar-course search, catalog insights
    * Academic Hub          - summaries, videos, training directory; Publish tab in Producer mode only
    * Profile               - shows only what belongs to the active mode: Consumer (learning progress,
                              bookmarks, history) or Producer (publishing progress, content, engagement,
                              history)

Data ownership: accounts, password hashes, published resources, ratings, comments, bookmarks,
history and every count shown in the app live in the database (``src/data_processor.py``) and are
read fresh on each page load. ``st.session_state`` only remembers which account is logged in on
this browser tab and screen settings (active mode, open page, search box text); the account itself
is re-read from the database on every run.

Every account can act as a **Consumer** (browsing & learning) and a **Producer** (publishing).
The active mode lives in ``st.session_state["mode"]``; it changes the accent colours instantly and
is remembered for the next login. Publishing is only possible in Producer mode.

Icons are Google Material Symbols, rendered by Streamlit from ``:material/<name>:`` shortcodes.
"""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from src import data_processor as dp
from src import document_reader as docs
from src import eda_visualizer as eda
from src.ai_model import CourseRecommender


# =============================================================================
# Logging — configured first, so messages from app.py and every src/ module appear in the
# terminal running `streamlit run app.py` (format: time | level | logger | message).
# =============================================================================

@st.cache_resource(show_spinner=False)
def _configure_logging() -> logging.Logger:
    """Set up logging once per server process (Streamlit re-runs this script on every click)."""
    try:
        level = dp.load_config().get("logging", {}).get("level", "INFO")
    except Exception:                      # config problems are reported in the UI below
        level = "INFO"
    dp.setup_logging(level)
    app_logger = logging.getLogger("techbridge.app")
    app_logger.info("TechBridge app starting (log level %s)", level)
    return app_logger


@st.cache_resource(show_spinner=False)
def _profile_refresh_seconds() -> int:
    """How often the profile's live charts re-read the database (config: app.profile_refresh_seconds)."""
    try:
        return max(5, int(dp.load_config().get("app", {}).get("profile_refresh_seconds", 15)))
    except Exception:
        return 15


log = _configure_logging()
PROFILE_REFRESH = _profile_refresh_seconds()

# =============================================================================
# Icons (Material Symbols) and constants
# =============================================================================

ICON = {
    "brand": ":material/school:",
    "home": ":material/home:",
    "ai": ":material/auto_awesome:",
    "hub": ":material/local_library:",
    "profile": ":material/account_circle:",
    "login": ":material/login:",
    "logout": ":material/logout:",
    "register": ":material/person_add:",
    "search": ":material/search:",
    "similar": ":material/explore:",
    "quality": ":material/query_stats:",
    "catalog": ":material/menu_book:",
    "Summary": ":material/description:",
    "Video": ":material/smart_display:",
    "Training": ":material/model_training:",
    "Course": ":material/school:",
    "directory": ":material/library_books:",
    "publish": ":material/add_circle:",
    "open": ":material/open_in_new:",
    "download": ":material/download:",
    "bookmark": ":material/bookmark:",
    "bookmarked": ":material/bookmark_added:",
    "remove": ":material/bookmark_remove:",
    "star": ":material/star:",
    "comment": ":material/chat:",
    "send": ":material/send:",
    "save": ":material/save:",
    "pdf": ":material/picture_as_pdf:",
    "progress": ":material/insights:",
    "history": ":material/history:",
    "content": ":material/inventory_2:",
    "account_activity": ":material/notifications:",
    "insights": ":material/bar_chart:",
    "pipeline": ":material/account_tree:",
    "validate": ":material/fact_check:",
    "notice": ":material/info:",
    "suggest": ":material/spellcheck:",
    "Producer": ":material/edit_note:",
    "Consumer": ":material/person:",
}
INTERACTION_VERB = {"rating": "Rated", "comment": "Commented", "bookmark": "Bookmarked"}

LEVELS = ["All", "Beginner", "Intermediate", "Advanced", "Mixed"]
WEAK_MATCH = 25.0      # replaced by config model.weak_match_threshold at startup
EXAMPLE_QUERIES = ["Python data structures", "Machine Learning", "SQL databases",
                   "Cybersecurity", "Cloud computing AWS"]
MODES = ("Consumer", "Producer")

PAGE_HOME = f"{ICON['home']} Home"
PAGE_AI = f"{ICON['ai']} Smart Resources & AI"
PAGE_HUB = f"{ICON['hub']} Academic Hub"
PAGE_PROFILE = f"{ICON['profile']} Profile"
PAGES_ORDER = [PAGE_HOME, PAGE_AI, PAGE_HUB, PAGE_PROFILE]


# =============================================================================
# Theme: calm academic palette + role-based accents
# =============================================================================

BASE_COLORS = {
    "bg": "#F8FAFC",        # warm off-white / alabaster
    "surface": "#FFFFFF",   # cards
    "mist": "#EFF4F8",      # sidebar
    "ink": "#1E293B",       # deep charcoal text
    "muted": "#64748B",     # secondary text
    "border": "#E2E8F0",    # subtle borders
}
MODE_THEMES = {
    "Consumer": {"accent": "#3B6E8C", "accent_hover": "#2F5A73", "soft": "#E6EFF5",
                 "soft_border": "#C9DAE6", "tagline": "Browsing & learning"},
    "Producer": {"accent": "#2D6A4F", "accent_hover": "#24553F", "soft": "#E5F1EA",
                 "soft_border": "#C6DFD0", "tagline": "Publishing & sharing"},
}


def active_mode() -> str:
    """The user's active mode ("Consumer" or "Producer"); visitors browse as Consumers."""
    mode = st.session_state.get("mode", "Consumer")
    return mode if mode in MODES and current_user() else "Consumer"


def inject_theme(mode: str) -> None:
    """Global CSS: calm palette, cards, tabs, buttons, metrics and role badges.

    Accent colours come from the active mode, so switching Consumer <-> Producer recolours
    the interface on the next rerun without touching any widget state.
    """
    c = {**BASE_COLORS, **MODE_THEMES[mode]}
    consumer, producer = MODE_THEMES["Consumer"], MODE_THEMES["Producer"]
    css = f"""
<style>
:root {{
  --tb-accent: {c['accent']}; --tb-accent-hover: {c['accent_hover']};
  --tb-soft: {c['soft']}; --tb-soft-border: {c['soft_border']};
  --tb-bg: {c['bg']}; --tb-surface: {c['surface']}; --tb-mist: {c['mist']};
  --tb-ink: {c['ink']}; --tb-muted: {c['muted']}; --tb-border: {c['border']};
}}
.stApp, [data-testid="stAppViewContainer"] {{ background-color: var(--tb-bg); color: var(--tb-ink); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{
  background-color: var(--tb-mist); border-right: 1px solid var(--tb-border);
  border-top: 4px solid var(--tb-accent); transition: border-color .3s ease;
}}
h1, h2, h3, h4 {{ color: var(--tb-ink); letter-spacing: -0.01em; }}
h4 [data-testid="stIconMaterial"], h1 [data-testid="stIconMaterial"] {{ color: var(--tb-accent); }}

/* Cards: any container created with key "card_..." */
div[class*="st-key-card_"] {{
  background: var(--tb-surface); border: 1px solid var(--tb-border); border-radius: 14px;
  padding: 1rem 1.15rem; box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 6px 18px rgba(15,23,42,.05);
  transition: border-color .3s ease, box-shadow .3s ease;
}}
div[class*="st-key-card_course"] {{ border-left: 4px solid var(--tb-accent); }}
div[class*="st-key-card_cta"] {{ background: var(--tb-soft); border-color: var(--tb-soft-border); }}

/* Metrics */
[data-testid="stMetric"] {{
  background: var(--tb-soft); border: 1px solid var(--tb-soft-border); border-radius: 12px;
  padding: .65rem .85rem; transition: background-color .3s ease, border-color .3s ease;
}}
[data-testid="stMetricLabel"] {{ color: var(--tb-muted); }}
[data-testid="stMetricValue"] {{ color: var(--tb-accent); font-weight: 650; }}

/* Buttons */
.stButton > button, .stDownloadButton > button, .stLinkButton > a,
[data-testid="stFormSubmitButton"] > button, [data-testid="stPopover"] button {{
  border-radius: 10px; border: 1px solid var(--tb-soft-border); background: var(--tb-surface);
  color: var(--tb-accent); transition: all .2s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover,
[data-testid="stFormSubmitButton"] > button:hover, [data-testid="stPopover"] button:hover {{
  background: var(--tb-soft); border-color: var(--tb-accent); color: var(--tb-accent-hover);
}}
button[kind="primary"], button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{
  background: var(--tb-accent) !important; border-color: var(--tb-accent) !important; color: #FFFFFF !important;
}}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover,
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {{
  background: var(--tb-accent-hover) !important; border-color: var(--tb-accent-hover) !important;
}}

/* Tabs */
[data-baseweb="tab-list"] {{ gap: .25rem; border-bottom: 1px solid var(--tb-border); }}
[data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: .45rem .95rem; color: var(--tb-muted); }}
[data-baseweb="tab"][aria-selected="true"] {{ color: var(--tb-accent); background: var(--tb-soft); font-weight: 600; }}
[data-baseweb="tab-highlight"] {{ background-color: var(--tb-accent) !important; }}

/* Inputs, expanders, tables, alerts */
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {{ border-radius: 10px !important; }}
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within {{ border-color: var(--tb-accent) !important; }}
[data-testid="stExpander"] details {{ border-radius: 12px; border: 1px solid var(--tb-border); background: var(--tb-surface); }}
[data-testid="stExpander"] summary:hover {{ color: var(--tb-accent); }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--tb-border); border-radius: 12px; overflow: hidden; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stProgress"] [role="progressbar"] > div > div {{ background-color: var(--tb-accent) !important; }}

/* Role badges, mode banner, avatar */
.tb-badge {{ display: inline-block; padding: 2px 11px; border-radius: 999px; font-size: .78rem;
            font-weight: 600; border: 1px solid; margin-right: 6px; opacity: .55; }}
.tb-badge.tb-active {{ opacity: 1; box-shadow: 0 1px 4px rgba(15,23,42,.08); }}
.tb-consumer {{ color: {consumer['accent']}; background: {consumer['soft']}; border-color: {consumer['soft_border']}; }}
.tb-producer {{ color: {producer['accent']}; background: {producer['soft']}; border-color: {producer['soft_border']}; }}
.tb-mode-banner {{ display: flex; align-items: center; gap: .6rem; padding: .55rem .95rem; margin: 0 0 1rem 0;
                  border-radius: 12px; background: var(--tb-soft); border: 1px solid var(--tb-soft-border);
                  color: var(--tb-ink); font-size: .92rem; transition: background-color .3s ease; }}
.tb-dot {{ width: 10px; height: 10px; border-radius: 50%; background: var(--tb-accent); flex-shrink: 0; }}
.tb-avatar {{ width: 64px; height: 64px; border-radius: 50%; background: var(--tb-accent); color: #FFFFFF;
             display: flex; align-items: center; justify-content: center; font-size: 24px; font-weight: 700;
             flex-shrink: 0; transition: background-color .3s ease; }}
.tb-muted {{ color: var(--tb-muted); font-size: .92rem; }}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def role_badges(mode: Optional[str]) -> str:
    """HTML badges for both roles; the active one is highlighted."""
    def badge(role: str) -> str:
        active = " tb-active" if role == mode else ""
        return f'<span class="tb-badge tb-{role.lower()}{active}">{role}</span>'
    return badge("Consumer") + badge("Producer")


def card(key: str, parent: Any = None, **kwargs: Any) -> Any:
    """A styled card: a container whose key starts with ``card_`` (see ``inject_theme``)."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(key))
    return (parent if parent is not None else st).container(key=f"card_{safe}", **kwargs)


# =============================================================================
# Cached resources
# =============================================================================

@st.cache_resource(show_spinner=False)
def get_config() -> dict[str, Any]:
    """Configuration from config.yaml (paths resolved)."""
    return dp.load_config()


@st.cache_data(show_spinner="Preparing the Computer Science course catalog...")
def get_courses() -> pd.DataFrame:
    """Processed CS courses; runs the preprocessing pipeline on first launch if needed."""
    config = get_config()
    if not Path(config["paths"]["processed_data_path"]).exists():
        return dp.run_pipeline(config)
    return dp.load_processed_data(config["paths"]["processed_data_path"])


@st.cache_resource(show_spinner="Training the recommendation model...")
def get_model() -> CourseRecommender:
    """Fitted TF-IDF recommender."""
    m = get_config().get("model", {})
    model = CourseRecommender(
        max_features=m.get("max_features", 5000), top_n=m.get("top_n", 5),
        ngram_range=tuple(m.get("ngram_range", (1, 2))), min_similarity=m.get("min_similarity", 0.01),
    )
    model.fit(get_courses())
    log.info("Recommendation model ready: %d courses, %d TF-IDF terms",
             len(model.df), len(model.vectorizer.vocabulary_))
    return model


@st.cache_data(show_spinner="Summarising the data pipeline...")
def get_pipeline_summary() -> dict[str, Any]:
    """The Summary step's output: the saved pipeline_summary.json, or an in-memory run if missing."""
    import json

    path = dp.summary_path(get_config())
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("Could not read %s; summarising in memory instead", path.name)
    _, summary = dp.process_dataset(get_config(), export=False)
    return summary


@st.cache_data(show_spinner=False)
def catalog_chart_png(chart: str) -> bytes:
    """A catalog chart rendered once and cached as PNG bytes (the catalog itself never changes)."""
    return eda.figure_to_png(eda.catalog_figure(chart, get_courses(), get_config()))


def _secret_database_url() -> Optional[str]:
    """``DATABASE_URL`` from Streamlit secrets (Streamlit Cloud settings or .streamlit/secrets.toml)."""
    try:
        return st.secrets.get("DATABASE_URL")
    except Exception:          # no secrets file at all -> run locally on SQLite
        return None


@st.cache_resource(show_spinner="Connecting to the database...")
def ensure_database() -> str:
    """Pick the database (shared PostgreSQL if DATABASE_URL is set, else local SQLite),
    create/migrate its tables and make sure the course catalog is synced into it."""
    db = dp.resolve_db_target(get_config(), _secret_database_url())
    dp.init_db(db)
    if dp.count_resources_by_type(db)["Course"] == 0:
        dp.sync_courses_to_db(get_courses(), db)
    log.info("Database ready: %s", dp.describe_db_target(db))
    return db


@st.cache_data(show_spinner="Evaluating the model...")
def get_evaluation() -> dict[str, float]:
    """Offline evaluation metrics for the recommender."""
    return get_model().evaluate(get_config()["model"].get("evaluation_queries", []))


# =============================================================================
# Session helpers
# =============================================================================

def current_user() -> Optional[dict[str, Any]]:
    """The logged-in user (``id``, ``username``, ``role``) or ``None``."""
    return st.session_state.get("user")


def request_switch(mode: Optional[str] = None, page: Optional[str] = None) -> None:
    """Switch mode and/or page from anywhere (buttons, forms, live fragments).

    Widget-bound keys can't be changed after their widget is drawn, so the request is stored
    and applied at the very top of the next run (``apply_pending_switch``), then the whole
    app reruns. User inputs elsewhere keep their session-state values.
    """
    if mode:
        st.session_state["_pending_mode"] = mode
    if page:
        st.session_state["_pending_page"] = page
    st.rerun()


def refresh_login() -> None:
    """Re-read the logged-in account from the database on every run.

    The tab only stores the account id; username and saved mode come from the database, so a
    change made on another device is picked up, and a deleted account is logged out.
    """
    user = current_user()
    if not user:
        return
    fresh = dp.get_user(DB, user["id"])
    if fresh is None:
        log.warning("Logged-in account id %s no longer exists; logging out this session", user["id"])
        for key in ("user", "mode"):
            st.session_state.pop(key, None)
        st.toast("Your account was not found in the database, so you have been logged out.",
                 icon=ICON["logout"])
        return
    st.session_state["user"] = fresh
    if st.session_state.get("mode") not in MODES:
        st.session_state["mode"] = fresh["role"] if fresh["role"] in MODES else "Consumer"


def apply_pending_switch() -> None:
    """Apply a requested mode/page switch before any widget is created."""
    mode = st.session_state.pop("_pending_mode", None)
    page = st.session_state.pop("_pending_page", None)
    user = current_user()
    if mode in MODES and user:
        st.session_state["mode"] = mode
        _remember_mode(user["id"], mode)
    if page in PAGES_ORDER:
        st.session_state["nav"] = page


def _remember_mode(user_id: int, mode: str) -> None:
    try:
        dp.set_user_mode(DB, user_id, mode)
        log.info("User id %s switched to %s mode", user_id, mode)
    except Exception as exc:   # never block the UI on a preference write
        log.warning("Could not save mode for user id %s: %s", user_id, exc)


def _on_mode_change() -> None:
    """Sidebar mode switch callback: persist the new mode."""
    user = current_user()
    if user and st.session_state.get("mode") in MODES:
        _remember_mode(user["id"], st.session_state["mode"])


def record(action: str, resource_id: Optional[int] = None, details: str = "") -> None:
    """Add an entry to the logged-in member's history for their active mode (never blocks the UI)."""
    user = current_user()
    if not user:
        return
    try:
        dp.log_activity(DB, user["id"], active_mode(), action, resource_id, details)
    except Exception as exc:
        log.warning("Could not record %s in history for user id %s: %s", action, user["id"], exc)


def record_once(action: str, signature: str, resource_id: Optional[int] = None, details: str = "") -> None:
    """Like ``record``, but only when ``signature`` changed since the last time.

    Streamlit re-runs the page on every click, so a search that stays on screen would otherwise
    be logged again and again.
    """
    state_key = f"_last_logged_{action}"
    if st.session_state.get(state_key) != signature:
        st.session_state[state_key] = signature
        record(action, resource_id, details)


def _toggle_bookmark(resource_id: int) -> None:
    user = current_user()
    if user:
        now = dp.toggle_bookmark(DB, user["id"], resource_id)
        record("bookmarked" if now else "removed_bookmark", resource_id)
        st.toast("Saved to your bookmarks" if now else "Bookmark removed",
                 icon=ICON["bookmarked"] if now else ICON["remove"])


def _set_query(q: str) -> None:
    st.session_state["skill_query"] = q


def _fmt_rating(value: Any) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{float(value):.1f} ★"


def _val(row: pd.Series, key: str) -> str:
    """Field value as a string; ``None``/``NaN`` become ``""`` (NaN is truthy, so never test it directly)."""
    v = row.get(key)
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def _truncate(text: str, n: int = 160) -> str:
    text = str(text or "")
    return text if len(text) <= n else text[: n - 1].rsplit(",", 1)[0] + " …"


def _plural(n: int, word: str) -> str:
    """``1 rating`` / ``3 ratings``."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _section(icon: str, title: str, caption: str = "") -> None:
    """Consistent section heading with an optional one-line explanation."""
    st.markdown(f"#### {ICON[icon]} {title}")
    if caption:
        st.caption(caption)


def _plot(fig: Any, key: str) -> None:
    """Render an interactive Plotly chart (hover for details; toolbar hidden for a calm look)."""
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=key)


# =============================================================================
# Sidebar: auth, mode switch, navigation
# =============================================================================

def render_sidebar() -> str:
    """Draw the sidebar and return the selected page."""
    st.sidebar.markdown(f"## {ICON['brand']} TechBridge")
    st.sidebar.caption("Smart Academic Hub & AI Course Recommender")

    user = current_user()
    if user:
        mode = active_mode()
        st.sidebar.markdown(f"**{html.escape(user['username'])}**<br>{role_badges(mode)}",
                            unsafe_allow_html=True)
        st.sidebar.radio(
            "Active mode", MODES, key="mode", horizontal=True, on_change=_on_mode_change,
            format_func=lambda m: f"{ICON[m]} {m}",
            help="Every account can learn and publish. Consumer mode is for browsing and learning; "
                 "switch to Producer mode to publish summaries, videos and trainings.",
        )
        st.sidebar.caption(MODE_THEMES[mode]["tagline"])
        if st.sidebar.button(f"{ICON['logout']} Log out", use_container_width=True):
            log.info("User id %s logged out", user["id"])
            for key in ("user", "mode"):
                st.session_state.pop(key, None)
            st.rerun()
    else:
        login_tab, register_tab = st.sidebar.tabs([f"{ICON['login']} Log in", f"{ICON['register']} Register"])
        with login_tab.form("login_form", clear_on_submit=False):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", use_container_width=True, type="primary"):
                found = dp.authenticate_user(DB, username, password)
                if found:
                    mode = found["role"] if found["role"] in MODES else "Consumer"
                    log.info("Login succeeded (user id %s, starts in %s mode)", found["id"], mode)
                    st.session_state["user"] = found
                    st.session_state["mode"] = mode
                    st.rerun()
                else:
                    log.warning("Login failed (invalid username or password)")
                    st.error("Invalid username or password.")
        with register_tab.form("register_form", clear_on_submit=False):
            new_email = st.text_input("Email", placeholder="name@example.com")
            new_user = st.text_input("Username", key="reg_username", placeholder="3-30 characters")
            new_pass = st.text_input("Password", type="password", key="reg_password",
                                     placeholder="At least 6 characters")
            confirm = st.text_input("Confirm password", type="password")
            st.caption("Every account can both learn and publish. Switch between Consumer and "
                       "Producer mode at any time.")
            if st.form_submit_button("Create account", use_container_width=True, type="primary"):
                if new_pass != confirm:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = dp.create_user(DB, new_user, new_email, new_pass)
                    log.info("Registration %s: %s", "succeeded" if ok else "rejected", msg)
                    (st.success if ok else st.error)(msg)

    st.sidebar.divider()
    page = st.sidebar.radio("Navigate", PAGES_ORDER, key="nav", label_visibility="collapsed")
    return page


def render_mode_banner() -> None:
    """A slim strip at the top of every page showing the active mode in its colour."""
    if not current_user():
        return
    mode = active_mode()
    other = "Producer" if mode == "Consumer" else "Consumer"
    st.markdown(
        f'<div class="tb-mode-banner"><span class="tb-dot"></span><b>{mode} mode</b>'
        f'<span class="tb-muted">· {MODE_THEMES[mode]["tagline"]} — switch to {other} mode '
        f'anytime in the sidebar</span></div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# Shared UI components
# =============================================================================

def render_course_card(row: pd.Series, key_prefix: str) -> None:
    """Result card for a recommended course: title, provider, skills, rating, match score, link."""
    with card(f"course_{key_prefix}_{row['course_id']}"):
        left, right = st.columns([5, 1.4])
        with left:
            st.markdown(f"##### {row['title']}")
            st.caption(f"{row['provider']}  ·  {row['level']}  ·  {_fmt_rating(row['rating'])}"
                       f"  ·  {int(row.get('num_reviews', 0) or 0):,} reviews")
            if _val(row, "skills"):
                st.markdown(f"**Skills:** {_truncate(row['skills'])}")
        with right:
            st.metric("Match score", f"{row['match_score']:.1f}%")
            st.progress(min(max(float(row["similarity"]), 0.0), 1.0))
        b1, b2, _ = st.columns([1.3, 1.3, 3])
        b1.link_button(f"{ICON['open']} Open course", row["url"], use_container_width=True)
        user = current_user()
        rid = dp.get_resource_id_by_url(DB, row["url"])
        if user and rid:
            marked = dp.is_bookmarked(DB, user["id"], rid)
            b2.button(f"{ICON['bookmarked']} Saved" if marked else f"{ICON['bookmark']} Bookmark",
                      key=f"{key_prefix}_bm_{rid}", on_click=_toggle_bookmark, args=(rid,),
                      use_container_width=True)


def render_results(results: pd.DataFrame, key_prefix: str, empty_message: str) -> None:
    """Render recommendation results or a friendly empty state."""
    if results.empty:
        if empty_message:
            st.info(empty_message)
        return
    st.caption(f"Top {len(results)} recommendations")
    for _, row in results.iterrows():
        render_course_card(row, key_prefix)


def render_resource(res: pd.Series, key_prefix: str) -> None:
    """Expandable hub resource with content, video embed, and rating/comment/bookmark controls."""
    community = (f"★ {res['user_rating']:.1f} ({res['rating_count']})"
                 if pd.notna(res.get("user_rating")) else "No ratings yet")
    header = f"{ICON.get(res['resource_type'], ICON['Summary'])} {res['title']}  ·  " \
             f"{_val(res, 'level') or 'Mixed'}  ·  {community}"
    with st.expander(header):
        meta = []
        if _val(res, "author"):
            meta.append(f"by **{res['author']}**")
        if _val(res, "provider"):
            meta.append(res["provider"])
        meta.append(f"{_plural(int(res['bookmark_count']), 'bookmark')} · "
                    f"{_plural(int(res['comment_count']), 'comment')}")
        st.caption("  ·  ".join(meta))
        if _val(res, "skills"):
            st.markdown(f"**Skills / topics:** {_truncate(res['skills'], 300)}")
        if _val(res, "description") and res["resource_type"] != "Course":
            st.write(res["description"])
        if res["resource_type"] == "Video" and _val(res, "video_url"):
            try:
                st.video(res["video_url"])
            except Exception:  # malformed or unsupported link
                st.warning("This video link could not be embedded.")
                st.link_button(f"{ICON['open']} Open video", res["video_url"])
        if res["resource_type"] == "Summary" and _val(res, "content"):
            with st.container(border=True, height=320):
                st.markdown(res["content"])
            st.download_button(f"{ICON['download']} Download summary", res["content"],
                               file_name=f"{res['title'][:40]}.md", key=f"{key_prefix}_dl_{res['id']}")
        if _val(res, "url"):
            st.link_button(f"{ICON['open']} Open link", res["url"])

        user = current_user()
        if not user:
            st.caption("Log in to rate, comment on or bookmark this resource.")
        else:
            rid = int(res["id"])
            c1, c2, c3 = st.columns([1.2, 2, 1])
            marked = dp.is_bookmarked(DB, user["id"], rid)
            c1.button(f"{ICON['bookmarked']} Saved" if marked else f"{ICON['bookmark']} Bookmark",
                      key=f"{key_prefix}_bm_{rid}", on_click=_toggle_bookmark, args=(rid,),
                      use_container_width=True)
            mine = dp.get_user_rating(DB, user["id"], rid) or 5
            stars = c2.select_slider("Your rating", options=[1, 2, 3, 4, 5], value=mine,
                                     format_func=lambda v: "★" * v + "☆" * (5 - v),
                                     key=f"{key_prefix}_rt_{rid}")
            if c3.button(f"{ICON['save']} Save rating", key=f"{key_prefix}_rs_{rid}", use_container_width=True):
                dp.rate_resource(DB, user["id"], rid, stars)
                record("rated", rid, f"{stars} / 5")
                st.toast("Rating saved", icon=ICON["star"])
                st.rerun()
            with st.form(f"{key_prefix}_cf_{rid}", clear_on_submit=True):
                text = st.text_area("Add a comment", max_chars=2000, height=80)
                if st.form_submit_button(f"{ICON['send']} Post comment"):
                    if dp.add_comment(DB, user["id"], rid, text):
                        record("commented", rid, _truncate(text, 300))
                        st.rerun()
                    else:
                        st.warning("Comment is empty.")

        comments = dp.get_comments(DB, int(res["id"]))
        if not comments.empty:
            st.markdown(f"**{ICON['comment']} Comments**")
            for c in comments.itertuples(index=False):
                st.markdown(f"**{html.escape(str(c.username))}** · <small>{c.created_at}</small>",
                            unsafe_allow_html=True)
                st.text(c.comment)


def activity_table(feed: pd.DataFrame, show_user: bool) -> pd.DataFrame:
    """Turn an interactions feed into a clean, readable table."""
    def detail(row: pd.Series) -> str:
        if row["interaction_type"] == "rating" and pd.notna(row.get("rating")):
            r = int(row["rating"])
            return "★" * r + "☆" * (5 - r)
        if row["interaction_type"] == "comment" and isinstance(row.get("comment"), str):
            return _truncate(row["comment"], 120)
        return ""
    table = pd.DataFrame({
        "Date": pd.to_datetime(feed["created_at"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M"),
        "Action": feed["interaction_type"].map(INTERACTION_VERB),
        "Item": feed["title"],
        "Type": feed["resource_type"],
        "Details": feed.apply(detail, axis=1) if not feed.empty else pd.Series(dtype=str),
    })
    if show_user:
        table.insert(1, "Member", feed["username"])
    return table


# =============================================================================
# Home
# =============================================================================

@st.fragment(run_every=PROFILE_REFRESH)
def render_live_counts() -> None:
    """Community and content counts, computed with SQL on every refresh (never cached), so new
    members and newly published content from any device appear within seconds."""
    community = dp.count_community(DB)
    resources = dp.count_resources_by_type(DB)
    left, right = st.columns(2)
    with card("home_community", left):
        _section("profile", "Community")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Members", community["members"])
        c2.metric("Producers", community["producers"],
                  help="Members who have published at least one summary, video or training.")
        c3.metric("Consumers", community["consumers"],
                  help="Members who have rated, commented on or bookmarked something. "
                       "One person can be both a Producer and a Consumer.")
        c4.metric("CS courses", len(COURSES))
    with card("home_content", right):
        _section("hub", "Content")
        c5, c6, c7 = st.columns(3)
        c5.metric("Summaries", resources["Summary"])
        c6.metric("Videos", resources["Video"])
        c7.metric("Training directory", resources["Training"],
                  help="Trainings published by members. The course catalog is counted in CS courses.")
    st.caption(f":material/sync: Live from the database · refreshes every {PROFILE_REFRESH} s · "
               f"updated {datetime.now().strftime('%H:%M:%S')}")


def page_home() -> None:
    st.title(CONFIG["app"]["title"])
    st.write(
        "A centralized academic platform for Computer Science students: share study summaries "
        "and videos, browse a training directory, and get **AI-powered course recommendations** "
        "from a curated catalog of free CS / IT courses."
    )
    render_live_counts()

    st.write("")
    a, b, c = st.columns(3)
    with card("home_ai", a):
        st.markdown(f"#### {ICON['ai']} AI Recommender")
        st.write("Describe the skills you want to learn, or search for a course you liked, and get the "
                 "five most relevant courses with a match score.")
    with card("home_hub", b):
        st.markdown(f"#### {ICON['hub']} Academic Hub")
        st.write("Browse, rate and bookmark summaries, videos and trainings — or switch to Producer "
                 "mode to publish your own.")
    with card("home_profile", c):
        st.markdown(f"#### {ICON['profile']} Profile")
        st.write("Live progress charts for the mode you are in: your learning as a Consumer, or your "
                 "published content and its engagement as a Producer.")
    if not current_user():
        st.info("Create an account or log in from the sidebar to learn, share, rate and bookmark.",
                icon=ICON["login"])


# =============================================================================
# Smart Resources & AI
# =============================================================================

def page_recommender() -> None:
    st.title("Smart Resources & AI Recommender")
    st.caption("Content-based recommendations: TF-IDF over course title + skills + level, "
               "ranked by cosine similarity.")

    ev = get_evaluation()
    stats = eda.get_summary_stats(COURSES)
    quality_col, catalog_col = st.columns([2.2, 1])
    with card("ai_quality", quality_col):
        _section("quality", "Recommendation model quality",
                 f"Offline evaluation over {ev['n_courses']} courses and a "
                 f"{ev['vocabulary_size']:,}-term TF-IDF vocabulary.")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Avg similarity (top-5)", f"{ev['avg_similarity'] * 100:.1f}%",
                  help="Mean cosine similarity between a course and its top-5 recommendations.")
        q2.metric("Avg skill overlap", f"{ev['avg_skill_overlap'] * 100:.1f}%",
                  help="Jaccard overlap between a course's skill tags and its recommendations' tags.")
        q3.metric("Catalog coverage", f"{ev['catalog_coverage'] * 100:.0f}%",
                  help="Share of courses that appear in at least one recommendation list.")
        q4.metric("Query hit rate", f"{ev['query_hit_rate'] * 100:.0f}%",
                  help="Share of results for test queries that contain a query term.")
    with card("ai_catalog", catalog_col):
        _section("catalog", "Catalog", f"{len(COURSES)} Computer Science courses.")
        k1, k2 = st.columns(2)
        k1.metric("Providers", stats["providers"])
        k2.metric("Average rating", stats["avg_rating"] or "N/A")

    st.write("")
    default_n = int(CONFIG["model"].get("top_n", 5))
    skills_tab, similar_tab, insights_tab = st.tabs([
        f"{ICON['search']} Search by skills / topic",
        f"{ICON['similar']} Similar courses",
        f"{ICON['insights']} Catalog insights",
    ])

    with skills_tab:
        q_col, lvl_col, n_col = st.columns([4, 1.4, 1.2])
        query = q_col.text_input("What do you want to learn?", key="skill_query",
                                 placeholder="e.g. Python data structures, Machine Learning, SQL databases")
        level = lvl_col.selectbox("Difficulty", LEVELS, key="skill_level")
        top_n = n_col.number_input("Results", 1, 10, default_n, key="skill_n")
        st.caption("Try an example:")
        chips = st.columns(len(EXAMPLE_QUERIES))
        for col, example in zip(chips, EXAMPLE_QUERIES):
            col.button(example, key=f"ex_{example}", on_click=_set_query, args=(example,),
                       use_container_width=True)
        if not query.strip():
            st.info("Type a skill or topic above, or try one of the examples.", icon=ICON["search"])
        else:
            results = MODEL.recommend_by_skills(query, level_filter=level, top_n=int(top_n))
            log.info("Skill search %r (level=%s) -> %d result(s)", query, level, len(results))
            level_note = "" if level == "All" else f", {level}"
            record_once("searched", f"{query.strip().lower()}|{level}",
                        details=f"“{query.strip()}”{level_note} → {_plural(len(results), 'result')}")
            if render_search_feedback(query, results, level):
                render_results(results, "skill", "")

    with similar_tab:
        render_similar_search(default_n)

    with insights_tab:
        render_catalog_insights()


MATCH_EXPLANATIONS = {
    "title": "Courses whose title contains your words",
    "spelling": "No exact title match — closest titles by spelling",
    "content": "No title match — closest courses by content",
}


def render_similar_search(default_n: int) -> None:
    """Live text search for a course (partial, case-insensitive), then its most similar courses."""
    c1, c2 = st.columns([5, 1.2])
    text = c1.text_input("Search for a course you liked", key="similar_query",
                         placeholder="Type any part of a title or a keyword, e.g. cryptography, "
                                     "learn to program, part a")
    top_n_sim = c2.number_input("Results", 1, 10, default_n, key="similar_n")
    if not text.strip():
        st.info("Type a course title or keyword. Partial words work, and capital letters don't matter.",
                icon=ICON["similar"])
        return

    candidates = MODEL.search_courses(text, limit=6).drop_duplicates("title").reset_index(drop=True)
    if candidates.empty:
        st.warning(f"No course matches “{text}”. Try another part of the title or a broader keyword.",
                   icon=ICON["notice"])
        log.info("Similar-course search %r -> no matching course", text)
        return

    how = candidates.iloc[0]["match"]
    st.caption(MATCH_EXPLANATIONS[how])
    providers = dict(zip(candidates["title"], candidates["provider"]))
    if len(candidates) == 1:
        chosen = candidates.iloc[0]["title"]
    else:
        chosen = st.radio(
            "Which course do you mean?", candidates["title"].tolist(),
            key=f"similar_pick_{abs(hash(text.strip().lower()))}",
            format_func=lambda t: f"{t} · {providers.get(t, '')}",
        )
    src = COURSES[COURSES["title"] == chosen].iloc[0]
    st.markdown(f"Courses similar to **{src['title']}** · {src['provider']} · {src['level']}")
    similar = MODEL.recommend_by_course(chosen, top_n=int(top_n_sim))
    log.info("Similar-course search %r -> %r (%s match) -> %d result(s)", text, chosen, how, len(similar))
    record_once("looked_up_similar", chosen, resource_id=dp.get_resource_id_by_url(DB, src["url"]),
                details=f"Searched “{text.strip()}” → {_plural(len(similar), 'similar course')}")
    if not similar.empty and similar.iloc[0]["match_score"] < WEAK_MATCH:
        st.info(f"Few close matches: the best match is only {similar.iloc[0]['match_score']:.0f}%. "
                f"The catalog has {len(COURSES)} Computer Science courses, so this course may "
                "not have close neighbours.", icon=ICON["notice"])
    render_results(similar, "similar", "No sufficiently similar courses were found.")


def render_catalog_insights() -> None:
    """Catalog charts (dataset EDA) and the data-pipeline summary; no login needed."""
    _section("insights", "Catalog insights",
             f"Exploratory analysis of the {len(COURSES)} Computer Science courses the recommender learns from.")
    charts = [("levels", "Difficulty levels"), ("providers", "Top providers")]
    cols = st.columns(2)
    for col, (key, label) in zip(cols, charts):
        with card(f"chart_{key}", col):
            st.image(catalog_chart_png(key), caption=label, use_container_width=True)

    st.write("")
    summary = get_pipeline_summary()
    with st.expander(f"How this catalog was built — {summary['rows_loaded']} courses loaded → "
                     f"{summary['rows_exported']} Computer Science courses kept", icon=ICON["pipeline"]):
        st.caption("Load → Validate → Clean → Filter → Transform → Export → Summary")
        stages = pd.DataFrame(summary["stages"])
        stages["change"] = stages["change"].map(lambda c: f"{int(c):+,}" if c else "")
        st.dataframe(
            stages, hide_index=True, use_container_width=True,
            column_config={"stage": "Stage", "rows": st.column_config.NumberColumn("Rows", format="%d"),
                           "change": "Change", "details": "What happened"},
        )
        validation = summary["validation"]
        counts = validation["counts"]
        # Plain heading, not a nested expander (Streamlit does not allow expanders inside expanders).
        st.markdown(f"**{ICON['validate']} Validation report** — {counts['pass']} passed, "
                    f"{counts['warn']} warnings, {counts['fail']} failed")
        checks = pd.DataFrame(validation["checks"])
        checks["status"] = checks["status"].map({"pass": "Pass", "warn": "Warning", "fail": "Fail"})
        st.dataframe(checks, hide_index=True, use_container_width=True,
                     column_config={"name": "Check", "status": "Result", "detail": "Details"})


def _corrected_query(analysis: dict[str, Any]) -> str:
    """The query with likely typos replaced by their closest catalog word."""
    return " ".join(analysis["suggestions"].get(t, t) for t in analysis["terms"])


def render_search_feedback(query: str, results: pd.DataFrame, level: str) -> bool:
    """Explain the recommender's limits right where they matter: words the catalog does not
    contain, likely typos, no results or weak matches. Returns True when results should be shown."""
    analysis = MODEL.analyze_query(query)
    suggestion = _corrected_query(analysis) if analysis["suggestions"] else ""
    unknown = ", ".join(f"**{w}**" for w in analysis["unknown"])

    def suggest_button() -> None:
        if suggestion:
            st.button(f"{ICON['suggest']} Did you mean: {suggestion}", key="did_you_mean",
                      on_click=_set_query, args=(suggestion,))

    if not analysis["terms"]:
        st.info("Your search only contains common words (like “the” or “for”). Add a skill or topic, "
                "for example *Python*, *SQL* or *cybersecurity*.", icon=ICON["notice"])
        return False

    if results.empty:
        if level != "All" and not MODEL.recommend_by_skills(query, top_n=1).empty:
            st.info(f"No **{level}** courses match “{query}”, but other levels do. "
                    "Set Difficulty to **All** to see them.", icon=ICON["notice"])
            return False
        lines = [f"No courses match “{query}”."]
        if analysis["unknown"]:
            lines.append(f"These words don't appear in any of our {len(COURSES)} course titles or "
                         f"skill tags: {unknown}.")
        lines.append("TechBridge matches **words, not meanings**, so synonyms, abbreviations and other "
                     "languages are not recognised. Try a related skill name, e.g. *cybersecurity*, "
                     "*machine learning* or *web design*.")
        st.warning("  \n".join(lines), icon=ICON["notice"])
        suggest_button()
        log.info("Search feedback: no results (unknown words: %s)", analysis["unknown"])
        return False

    typos_only = analysis["unknown"] and set(analysis["unknown"]) == set(analysis["suggestions"])
    if typos_only:
        st.info(f"Some words look misspelled: {unknown}. Results use only the words we recognised.",
                icon=ICON["suggest"])
        suggest_button()
        log.info("Search feedback: likely typos %s", analysis["suggestions"])
    elif analysis["unknown"]:
        known = ", ".join(analysis["known"])
        st.info(f"Not found in any course: {unknown}. Results are based only on: **{known}**, so they may "
                "not match what you meant — our catalog may not cover this topic.", icon=ICON["notice"])
        suggest_button()
        log.info("Search feedback: unknown words %s", analysis["unknown"])
    elif results.iloc[0]["match_score"] < WEAK_MATCH:
        st.info(f"Weak matches: the best result matches only {results.iloc[0]['match_score']:.0f}%. "
                f"Our catalog has {len(COURSES)} Computer Science courses and may not cover this topic "
                "well. Try more specific skill names.", icon=ICON["notice"])
        log.info("Search feedback: weak matches (best %.1f%%)", results.iloc[0]["match_score"])
    return True


# =============================================================================
# Academic Hub
# =============================================================================

def page_hub() -> None:
    head, refresh = st.columns([6, 1], vertical_alignment="bottom")
    head.title("Academic Hub")
    if refresh.button(":material/refresh: Refresh", key="hub_refresh", use_container_width=True,
                      help="Load content other members published since you opened this page."):
        st.rerun()
    user = current_user()
    can_publish = bool(user) and active_mode() == "Producer"
    publish_label = f"{ICON['publish']} Publish"
    browse_labels = [f"{ICON['Summary']} Summaries", f"{ICON['Video']} Videos",
                     f"{ICON['directory']} Training Directory"]
    # The Publish tab exists only in Producer mode (and comes first there).
    labels = [publish_label, *browse_labels] if can_publish else browse_labels
    views = dict(zip(labels, st.tabs(labels)))

    def browse(resource_types: list[str], key: str) -> None:
        s_col, l_col = st.columns([4, 1.4])
        search = s_col.text_input("Search", key=f"{key}_search", placeholder="Title, skill or keyword")
        level = l_col.selectbox("Level", LEVELS, key=f"{key}_level")
        items = dp.list_resources(DB, resource_types=resource_types, search=search, level=level)
        if items.empty:
            st.info("Nothing here yet." + (" Be the first — open the Publish tab."
                                           if can_publish and not search else ""))
        for _, res in items.iterrows():
            render_resource(res, key)

    with views[browse_labels[0]]:
        browse(["Summary"], "sum")
    with views[browse_labels[1]]:
        browse(["Video"], "vid")
    with views[browse_labels[2]]:
        _section("Training", "Community trainings")
        browse(["Training"], "trn")
        st.write("")
        _section("catalog", "Course catalog", "The full catalog of free Computer Science courses.")
        f1, f2, f3 = st.columns([3, 1.4, 1.4])
        term = f1.text_input("Filter courses", key="cat_search", placeholder="e.g. python, security")
        lvl = f2.selectbox("Level", LEVELS, key="cat_level")
        prov = f3.selectbox("Provider", ["All"] + sorted(COURSES["provider"].unique()), key="cat_prov")
        cat = COURSES
        if term.strip():
            t = term.strip().lower()
            cat = cat[cat["title"].str.lower().str.contains(t, regex=False)
                      | cat["skills"].str.lower().str.contains(t, regex=False)]
        if lvl != "All":
            cat = cat[cat["level"] == lvl]
        if prov != "All":
            cat = cat[cat["provider"] == prov]
        st.dataframe(
            cat[["title", "provider", "level", "course_type", "duration", "rating", "num_reviews", "url"]],
            hide_index=True, use_container_width=True,
            column_config={
                "title": "Course", "provider": "Provider", "level": "Level", "course_type": "Type",
                "duration": "Duration",
                "rating": st.column_config.NumberColumn("Rating", format="%.1f ★"),
                "num_reviews": st.column_config.NumberColumn("Reviews", format="%d"),
                "url": st.column_config.LinkColumn("Link", display_text="Open ↗"),
            },
        )
        st.caption(f"{len(cat)} of {len(COURSES)} courses")

    if can_publish:
        with views[publish_label]:
            render_publish_form(user)


def render_publish_form(user: dict[str, Any]) -> None:
    """Form for publishing a Summary, Video or Training — Producer mode only."""
    if active_mode() != "Producer":          # strict role isolation: never shown to Consumers
        return
    _section("publish", "Publish a resource", "Your summaries, notes and videos help other students learn.")
    rtype = st.radio("Type", CONFIG["app"].get("resource_types", ["Summary", "Video", "Training"]),
                     horizontal=True, key="pub_type", format_func=lambda t: f"{ICON.get(t, '')} {t}")
    app_cfg = CONFIG["app"]
    max_bytes = int(float(app_cfg.get("max_upload_mb", 10)) * 1024 * 1024)
    max_pdf_pages = int(app_cfg.get("max_pdf_pages", 100))
    with st.form("publish_form", clear_on_submit=True):
        title = st.text_input("Title *")
        description = st.text_area("Short description", height=80)
        c1, c2 = st.columns(2)
        skills = c1.text_input("Skills / topics (comma-separated)", placeholder="Python, Recursion, Big-O")
        level = c2.selectbox("Level", LEVELS[1:])
        content, video_url, url, provider, upload = "", "", "", "", None
        if rtype == "Summary":
            content = st.text_area("Summary or notes (Markdown supported)", height=220)
            upload = st.file_uploader(
                f"{ICON['pdf']} …or upload a PDF, Markdown or text file",
                type=list(docs.SUPPORTED_EXTENSIONS),
                help=f"PDF (text is extracted page by page), .md or .txt — up to "
                     f"{app_cfg.get('max_upload_mb', 10)} MB. Scanned PDFs without selectable text "
                     "can't be read. An uploaded file replaces the text box.",
            )
        elif rtype == "Video":
            video_url = st.text_input("Video URL * (YouTube, Vimeo or direct .mp4)")
        else:
            provider = st.text_input("Organizer / provider")
            url = st.text_input("Registration or info link")
        submitted = st.form_submit_button(f"{ICON['publish']} Publish", type="primary")

    if submitted:
        if active_mode() != "Producer":      # re-checked at submit time
            st.error("Switch to Producer mode to publish.")
            log.warning("Blocked publish attempt outside Producer mode (user id %s)", user["id"])
            return
        document = None
        if upload is not None:
            try:
                document = docs.read_upload(upload.name, upload.getvalue(), max_bytes, max_pdf_pages)
            except docs.UploadError as exc:
                (st.warning if exc.level == "warning" else st.error)(str(exc), icon=ICON["pdf"])
                log.warning("Upload %r rejected for user id %s (%s)", upload.name, user["id"], exc.reason)
                return
            except Exception:              # never crash the page on an unexpected file problem
                log.exception("Unexpected error reading upload %r", upload.name)
                st.error("Something went wrong while reading this file. Please try another file.",
                         icon=ICON["pdf"])
                return
            if content.strip():
                st.info("Your uploaded file was used; the text typed in the box was not.", icon=ICON["notice"])
            content = document.text
            if not title.strip():          # sensible defaults from the file
                title = document.title or Path(upload.name).stem.replace("_", " ").strip()
            if not description.strip() and document.source_type == "pdf":
                description = (f"Summary from {upload.name} "
                               f"({_plural(document.pages_with_text, 'page')} of text).")
        for link in (video_url, url):
            if link and not link.strip().lower().startswith(("http://", "https://")):
                st.error("Links must start with http:// or https://")
                return
        ok, msg = dp.add_resource(
            DB, title=title, resource_type=rtype, created_by=user["id"], description=description,
            content=content, url=url, video_url=video_url, skills=skills, level=level, provider=provider,
        )
        log.info("Publish %s (%s by user id %s): %s", "succeeded" if ok else "rejected",
                 rtype, user["id"], msg)
        if ok:
            source = f" · from {upload.name}" if document is not None else ""
            record("published", dp.get_latest_resource_id(DB, user["id"]), f"{rtype}{source}")
            st.success(f"{msg} Your Producer profile charts update automatically.")
            if document is not None:
                if document.source_type == "pdf":
                    st.caption(f"{ICON['pdf']} Extracted {document.char_count:,} characters from "
                               f"{document.pages_with_text} of {_plural(document.pages, 'page')} "
                               f"of {upload.name}.")
                for note in document.warnings:
                    st.warning(note, icon=ICON["notice"])
        else:
            st.error(msg)


# =============================================================================
# Profile (one profile for both roles)
# =============================================================================

def render_profile_header(user: dict[str, Any], profile: dict[str, Any], mode: str) -> None:
    """Identity card: initials avatar, name, both role badges, email and join date."""
    initials = html.escape(user["username"][:2].upper())
    name = html.escape(user["username"])
    email = html.escape(profile.get("email") or "No email on file")
    joined = html.escape(str(profile.get("created_at", ""))[:10])
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:18px;padding:4px 0 6px 0;">
          <div class="tb-avatar">{initials}</div>
          <div>
            <div style="font-size:1.6rem;font-weight:700;line-height:1.2;">{name}</div>
            <div style="margin-top:6px;">{role_badges(mode)}</div>
            <div class="tb-muted" style="margin-top:6px;">{email}&nbsp;&nbsp;·&nbsp;&nbsp;Joined {joined}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _learning_section(interactions: pd.DataFrame, accent: str) -> None:
    """Consumer charts: interactions by type and what I engage with."""
    if interactions.empty:
        st.info("Your learning charts appear as soon as you rate, comment on or bookmark a resource "
                "in the Academic Hub or the AI Recommender.", icon=ICON["progress"])
        return
    left, right = st.columns(2)
    with card("prog_interactions", left):
        counts = eda.progress_interaction_counts(interactions)
        st.markdown("**My interactions**")
        st.caption(f"{_plural(int(counts['count'].sum()), 'interaction')} with "
                   f"{_plural(interactions['resource_id'].nunique(), 'different resource')}")
        _plot(eda.bar_figure(counts, "type", "count", order=eda.INTERACTION_ORDER,
                             value_title="Interactions", color=accent), "fig_interactions")
    with card("prog_engage", right):
        st.markdown("**What I engage with**")
        group = st.radio("Group by", ["Content type", "Difficulty"],
                         horizontal=True, key="prog_group", label_visibility="collapsed")
        by = {"Content type": "type", "Difficulty": "level"}[group]
        breakdown = eda.progress_content_breakdown(interactions, by)
        st.caption(f"{_plural(interactions['resource_id'].nunique(), 'different resource')}, "
                   f"grouped by {group.lower()}")
        _plot(eda.bar_figure(breakdown, "category", "count", value_title="Resources", color=accent),
              "fig_engage")


def _publishing_section(mine: pd.DataFrame, received: pd.DataFrame, accent: str) -> None:
    """Producer charts: published content and audience engagement."""
    if mine.empty:
        st.info("Your publishing charts appear once you publish your first summary, notes, video or "
                "training (Academic Hub → Publish).", icon=ICON["progress"])
        return
    left, right = st.columns(2)
    with card("prog_published", left):
        st.markdown("**Published content**")
        st.caption(f"{_plural(len(mine), 'item')} published")
        _plot(eda.bar_figure(eda.progress_published_counts(mine), "type", "count",
                             value_title="Items published", color=accent), "fig_published")
    with card("prog_audience", right):
        st.markdown("**Audience engagement**")
        if received.empty:
            st.info("No ratings, comments or bookmarks on your content yet. Engagement will show "
                    "here as students discover it.")
        else:
            totals = eda.progress_interaction_counts(received).set_index("type")["count"]
            st.caption(f"{_plural(int(totals['Ratings']), 'rating')} · "
                       f"{_plural(int(totals['Comments']), 'comment')} · "
                       f"{_plural(int(totals['Bookmarks']), 'bookmark')} received")
            view = st.radio("Engagement view", ["By content type", "By item"], horizontal=True,
                            key="prog_engagement", label_visibility="collapsed")
            by = "type" if view == "By content type" else "item"
            _plot(eda.stacked_bar_figure(eda.progress_engagement_breakdown(received, by), "category"),
                  "fig_audience")


@st.fragment(run_every=PROFILE_REFRESH)
def render_live_progress(user_id: int, mode: str) -> None:
    """Live "My Progress" for the active mode only. Re-reads the database on every action and
    every few seconds, so charts always show the latest activity and published content."""
    accent = MODE_THEMES[mode]["accent"]
    st.caption(f":material/sync: Live · refreshes automatically every {PROFILE_REFRESH} s · "
               f"last updated {datetime.now().strftime('%H:%M:%S')}")
    if mode == "Producer":
        _publishing_section(dp.list_resources(DB, created_by=user_id),
                            dp.get_interactions_on_user_content(DB, user_id), accent)
    else:
        _learning_section(dp.get_user_interactions(DB, user_id), accent)


def render_bookmarks(bookmarks: pd.DataFrame) -> None:
    """Compact list of saved resources with open / read and remove actions."""
    if bookmarks.empty:
        st.info("No bookmarks yet. Use the Bookmark button on any resource or AI recommendation.",
                icon=ICON["bookmark"])
        return
    st.caption(f"{_plural(len(bookmarks), 'saved resource')}")
    for _, res in bookmarks.iterrows():
        rid = int(res["id"])
        with card(f"bookmark_{rid}"):
            info, action, remove = st.columns([6, 1.3, 1.3], vertical_alignment="center")
            details = " · ".join(x for x in [res["resource_type"], _val(res, "level"), _val(res, "provider")] if x)
            info.markdown(f"{ICON.get(res['resource_type'], ICON['Summary'])} **{res['title']}**  \n"
                          f"<small>{html.escape(details)}</small>", unsafe_allow_html=True)
            link = _val(res, "url") or _val(res, "video_url")
            if res["resource_type"] == "Summary" and _val(res, "content"):
                with action.popover("Read", use_container_width=True):
                    st.markdown(res["content"])
            elif link:
                action.link_button(f"{ICON['open']} Open", link, use_container_width=True)
            remove.button(f"{ICON['remove']} Remove", key=f"bkm_rm_{rid}", on_click=_toggle_bookmark,
                          args=(rid,), use_container_width=True)


def render_history(user_id: int, mode: str) -> None:
    """Full log of everything the member explored, reviewed or did in this mode, newest first."""
    history = dp.get_activity_log(DB, user_id, mode)
    if history.empty:
        hint = ("Search for courses, look up similar courses, or rate, comment on and bookmark resources."
                if mode == "Consumer" else "Publish a summary, video or training from Academic Hub → Publish.")
        st.info(f"Your {mode} history is empty. {hint}", icon=ICON["history"])
        return
    actions = list(dict.fromkeys(history["action_label"]))
    f1, f2 = st.columns([2, 3])
    chosen = f1.multiselect("Show", actions, default=actions, key=f"history_actions_{mode}")
    term = f2.text_input("Search your history", key=f"history_search_{mode}",
                         placeholder="Course, resource, search words…")
    view = history[history["action_label"].isin(chosen)]
    if term.strip():
        t = term.strip().lower()
        view = view[view["item_title"].fillna("").str.lower().str.contains(t, regex=False)
                    | view["details"].fillna("").str.lower().str.contains(t, regex=False)]
    table = pd.DataFrame({
        "When": pd.to_datetime(view["created_at"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M"),
        "Action": view["action_label"],
        "Item": view["item_title"].fillna("—"),
        "Type": view["item_type"].fillna("—"),
        "Details": view["details"].fillna(""),
    })
    entries = "entry" if len(table) == 1 else "entries"
    st.caption(f"{len(table)} {entries} of {len(history)} in your {mode} history, newest first")
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button(f"{ICON['download']} Download history (CSV)", table.to_csv(index=False),
                       file_name=f"techbridge_{mode.lower()}_history.csv", mime="text/csv",
                       key=f"history_download_{mode}")


def render_activity(feed: pd.DataFrame, show_user: bool, empty_message: str) -> None:
    """Activity as a clean table, newest first."""
    if feed.empty:
        st.info(empty_message, icon=ICON["history"])
        return
    st.caption(f"{_plural(len(feed), 'interaction')}, newest first")
    st.dataframe(activity_table(feed, show_user), hide_index=True, use_container_width=True)


def _consumer_profile(user: dict[str, Any]) -> None:
    """Consumer mode: learning metrics, learning charts, bookmarks and my own activity only."""
    activity = dp.get_user_activity(DB, user["id"])
    bookmarks = dp.get_user_bookmarks(DB, user["id"])
    explored = dp.get_user_interactions(DB, user["id"])["resource_id"].nunique()
    with card("overview_learning"):
        st.markdown(f"**{ICON['Consumer']} My learning**")
        m = st.columns(4)
        m[0].metric("Ratings given", int((activity["interaction_type"] == "rating").sum()))
        m[1].metric("Comments", int((activity["interaction_type"] == "comment").sum()))
        m[2].metric("Bookmarks", len(bookmarks))
        m[3].metric("Resources explored", explored,
                    help="Different resources you rated, commented on or bookmarked.")
    st.write("")
    t_progress, t_bookmarks, t_history = st.tabs([
        f"{ICON['progress']} My Progress", f"{ICON['bookmark']} Bookmarks", f"{ICON['history']} History",
    ])
    with t_progress:
        render_live_progress(user["id"], "Consumer")
    with t_bookmarks:
        render_bookmarks(bookmarks)
    with t_history:
        render_history(user["id"], "Consumer")


def _producer_profile(user: dict[str, Any]) -> None:
    """Producer mode: publishing metrics, publishing charts, my content and its engagement only."""
    mine = dp.list_resources(DB, created_by=user["id"])
    received = dp.get_interactions_on_user_content(DB, user["id"])
    rec_ratings = pd.to_numeric(received.loc[received["interaction_type"] == "rating", "rating"], errors="coerce")
    with card("overview_publishing"):
        st.markdown(f"**{ICON['Producer']} My publishing**")
        m = st.columns(3)
        m[0].metric("Published items", len(mine))
        m[1].metric("Activity on my account", len(received),
                    help="Ratings, comments and bookmarks other members made on your content.")
        m[2].metric("Avg rating received", f"{rec_ratings.mean():.1f} ★" if rec_ratings.notna().any() else "N/A")
    st.write("")
    t_progress, t_content, t_account, t_history = st.tabs([
        f"{ICON['progress']} My Progress", f"{ICON['content']} My Content",
        f"{ICON['account_activity']} Activity on my account", f"{ICON['history']} History",
    ])
    with t_progress:
        render_live_progress(user["id"], "Producer")
    with t_content:
        if mine.empty:
            st.info("You haven't published anything yet.", icon=ICON["publish"])
            if st.button(f"{ICON['publish']} Go to Publish", key="goto_publish"):
                request_switch(page=PAGE_HUB)
        else:
            st.caption(f"{_plural(len(mine), 'published item')} with their engagement")
            st.dataframe(
                mine[["title", "resource_type", "level", "user_rating", "rating_count",
                      "comment_count", "bookmark_count", "created_at"]],
                hide_index=True, use_container_width=True,
                column_config={
                    "title": "Title", "resource_type": "Type", "level": "Level",
                    "user_rating": st.column_config.NumberColumn("Avg rating", format="%.1f ★"),
                    "rating_count": "Ratings", "comment_count": "Comments",
                    "bookmark_count": "Bookmarks", "created_at": "Published",
                },
            )
    with t_account:
        render_activity(received, show_user=True,
                        empty_message="No one has interacted with your content yet.")
    with t_history:
        render_history(user["id"], "Producer")


def page_profile() -> None:
    user = current_user()
    if not user:
        st.title("Profile")
        st.info("Log in or create an account from the sidebar to see your profile.", icon=ICON["login"])
        return
    mode = active_mode()
    profile = dp.get_user_profile(DB, user["id"]) or {}

    render_profile_header(user, profile, mode)
    if not profile.get("email"):
        with st.expander("Add an email address to your account", icon=ICON["profile"]):
            with st.form("add_email"):
                email = st.text_input("Email", placeholder="name@example.com")
                if st.form_submit_button(f"{ICON['save']} Save email"):
                    ok, msg = dp.update_user_email(DB, user["id"], email)
                    if ok:
                        st.rerun()
                    st.error(msg)
    st.caption(f"Showing your **{mode}** profile. Switch mode in the sidebar to see your "
               f"{'publishing' if mode == 'Consumer' else 'learning'} profile.")
    st.write("")
    if mode == "Producer":
        _producer_profile(user)
    else:
        _consumer_profile(user)


# =============================================================================
# Entry point
# =============================================================================

st.set_page_config(page_title="TechBridge", page_icon=ICON["brand"], layout="wide")

try:
    CONFIG = get_config()
    WEAK_MATCH = float(CONFIG["model"].get("weak_match_threshold", WEAK_MATCH))
    COURSES = get_courses()
    MODEL = get_model()
    DB = ensure_database()
except FileNotFoundError as exc:
    st.error(f"**Setup required:** {exc}")
    st.stop()
except ValueError as exc:
    st.error(f"**Data problem:** {exc}")
    st.stop()
except ImportError as exc:
    st.error(f"**Missing package:** {exc}")
    st.stop()
except Exception as exc:  # e.g. the online database is unreachable or the URL is wrong
    st.error("**Could not connect to the database.** Check DATABASE_URL in the app's secrets "
             f"(Streamlit Cloud → Settings → Secrets).\n\nDetails: {type(exc).__name__}: {exc}")
    st.stop()

refresh_login()                 # the account always comes from the database
apply_pending_switch()          # before any widget is drawn
inject_theme(active_mode())     # role-based colours for this run
PAGES = {
    PAGE_HOME: page_home,
    PAGE_AI: page_recommender,
    PAGE_HUB: page_hub,
    PAGE_PROFILE: page_profile,
}
selected_page = render_sidebar()
render_mode_banner()
PAGES[selected_page]() 