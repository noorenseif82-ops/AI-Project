"""
TechBridge — Smart Academic Hub & AI Course Recommender (Streamlit app).

Run with::

    streamlit run app.py

Pages:
    * Home                  - overview, user counts and content counts
    * Smart Resources & AI  - model quality, skill/topic search, similar courses
    * Academic Hub          - summaries, videos, training directory, producer publishing
    * Profile               - progress charts, bookmarks, activity; producers also see their content

Icons are Google Material Symbols, rendered by Streamlit from ``:material/<name>:`` shortcodes.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from src import data_processor as dp
from src import eda_visualizer as eda
from src.ai_model import CourseRecommender

# =============================================================================
# Icons (Material Symbols) — one place, used everywhere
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
    "course": ":material/school:",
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
    "progress": ":material/insights:",
    "history": ":material/history:",
    "content": ":material/inventory_2:",
    "account_activity": ":material/notifications:",
    "Producer": ":material/edit_note:",
    "Consumer": ":material/person:",
}
INTERACTION_VERB = {"rating": "Rated", "comment": "Commented", "bookmark": "Bookmarked"}

LEVELS = ["All", "Beginner", "Intermediate", "Advanced", "Mixed"]
EXAMPLE_QUERIES = ["Python data structures", "Machine Learning", "SQL databases",
                   "Cybersecurity", "Cloud computing AWS"]

PAGE_HOME = f"{ICON['home']} Home"
PAGE_AI = f"{ICON['ai']} Smart Resources & AI"
PAGE_HUB = f"{ICON['hub']} Academic Hub"
PAGE_PROFILE = f"{ICON['profile']} Profile"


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
    return model.fit(get_courses())


@st.cache_resource(show_spinner=False)
def ensure_database() -> str:
    """Create/migrate tables and make sure the course catalog is synced into SQLite."""
    config = get_config()
    db = config["paths"]["db_path"]
    dp.init_db(db)
    with dp.get_connection(db) as conn:
        n = conn.execute("SELECT COUNT(*) FROM resources WHERE source='coursera'").fetchone()[0]
    if n == 0:
        dp.sync_courses_to_db(get_courses(), db)
    return db


@st.cache_data(show_spinner="Evaluating the model...")
def get_evaluation() -> dict[str, float]:
    """Offline evaluation metrics for the recommender."""
    return get_model().evaluate(get_config()["model"].get("evaluation_queries", []))


# =============================================================================
# Helpers
# =============================================================================

def current_user() -> Optional[dict[str, Any]]:
    """The logged-in user (``id``, ``username``, ``role``) or ``None``."""
    return st.session_state.get("user")


def _toggle_bookmark(resource_id: int) -> None:
    user = current_user()
    if user:
        now = dp.toggle_bookmark(DB, user["id"], resource_id)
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


def _is_dark_theme() -> bool:
    """Whether the viewer uses Streamlit's dark theme (so charts use their dark color steps)."""
    try:
        return st.context.theme.type == "dark"          # Streamlit >= 1.46
    except Exception:
        try:
            return st.get_option("theme.base") == "dark"
        except Exception:
            return False


def _chart(spec: dict[str, Any]) -> None:
    """Render an interactive Vega-Lite chart (hover for tooltips)."""
    st.vega_lite_chart(spec=spec, use_container_width=True)


def _section(icon: str, title: str, caption: str = "") -> None:
    """Consistent section heading with an optional one-line explanation."""
    st.markdown(f"#### {ICON[icon]} {title}")
    if caption:
        st.caption(caption)


# =============================================================================
# Sidebar: auth + navigation
# =============================================================================

def render_sidebar() -> str:
    """Draw the sidebar (branding, login/register, navigation) and return the selected page."""
    st.sidebar.markdown(f"## {ICON['brand']} TechBridge")
    st.sidebar.caption("Smart Academic Hub & AI Course Recommender")

    user = current_user()
    if user:
        st.sidebar.markdown(f"{ICON[user['role']]} **{user['username']}**  \n"
                            f"<small>{user['role']} account</small>", unsafe_allow_html=True)
        if st.sidebar.button(f"{ICON['logout']} Log out", use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()
    else:
        login_tab, register_tab = st.sidebar.tabs([f"{ICON['login']} Log in", f"{ICON['register']} Register"])
        with login_tab.form("login_form", clear_on_submit=False):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", use_container_width=True, type="primary"):
                found = dp.authenticate_user(DB, username, password)
                if found:
                    st.session_state["user"] = found
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
        with register_tab.form("register_form", clear_on_submit=False):
            new_email = st.text_input("Email", placeholder="name@example.com")
            new_user = st.text_input("Username", key="reg_username", placeholder="3-30 characters")
            new_pass = st.text_input("Password", type="password", key="reg_password",
                                     placeholder="At least 6 characters")
            confirm = st.text_input("Confirm password", type="password")
            role = st.radio(
                "Account type", CONFIG["app"].get("roles", ["Producer", "Consumer"]),
                captions=["Publish summaries, videos & trainings", "Learn, rate & bookmark content"],
            )
            if st.form_submit_button("Create account", use_container_width=True, type="primary"):
                if new_pass != confirm:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = dp.create_user(DB, new_user, new_email, new_pass, role)
                    (st.success if ok else st.error)(msg)

    st.sidebar.divider()
    return st.sidebar.radio(
        "Navigate", [PAGE_HOME, PAGE_AI, PAGE_HUB, PAGE_PROFILE], label_visibility="collapsed",
    )


# =============================================================================
# Shared UI components
# =============================================================================

def render_course_card(row: pd.Series, key_prefix: str) -> None:
    """Result card for a recommended course: title, provider, skills, rating, match score, link."""
    with st.container(border=True):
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
        meta.append(f"{_plural(int(res['bookmark_count']), 'bookmark')} · {_plural(int(res['comment_count']), 'comment')}")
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
                                     format_func=lambda v: "★" * v + "☆" * (5 - v), key=f"{key_prefix}_rt_{rid}")
            if c3.button(f"{ICON['save']} Save rating", key=f"{key_prefix}_rs_{rid}", use_container_width=True):
                dp.rate_resource(DB, user["id"], rid, stars)
                st.toast("Rating saved", icon=ICON["star"])
                st.rerun()
            with st.form(f"{key_prefix}_cf_{rid}", clear_on_submit=True):
                text = st.text_area("Add a comment", max_chars=2000, height=80)
                if st.form_submit_button(f"{ICON['send']} Post comment"):
                    if dp.add_comment(DB, user["id"], rid, text):
                        st.rerun()
                    else:
                        st.warning("Comment is empty.")

        comments = dp.get_comments(DB, int(res["id"]))
        if not comments.empty:
            st.markdown(f"**{ICON['comment']} Comments**")
            for c in comments.itertuples(index=False):
                st.markdown(f"**{c.username}** · <small>{c.created_at}</small>", unsafe_allow_html=True)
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
# Pages
# =============================================================================

def page_home() -> None:
    st.title(CONFIG["app"]["title"])
    st.write(
        "A centralized academic platform for Computer Science students: share study summaries "
        "and videos, browse a training directory, and get **AI-powered course recommendations** "
        "from a curated catalog of free CS / IT courses."
    )
    users = dp.count_users_by_role(DB)
    resources = dp.count_resources_by_type(DB)

    left, right = st.columns(2)
    with left.container(border=True):
        _section("profile", "Community")
        c1, c2, c3 = st.columns(3)
        c1.metric("Producers", users["Producer"])
        c2.metric("Consumers", users["Consumer"])
        c3.metric("CS courses", len(COURSES))
    with right.container(border=True):
        _section("hub", "Content")
        c4, c5, c6 = st.columns(3)
        c4.metric("Summaries", resources["Summary"])
        c5.metric("Videos", resources["Video"])
        c6.metric("Training directory", resources["Training"],
                  help="Trainings published by producers. The course catalog is counted in CS courses.")

    st.write("")
    a, b, c = st.columns(3)
    with a.container(border=True):
        st.markdown(f"#### {ICON['ai']} AI Recommender")
        st.write("Describe the skills you want to learn, or pick a course you liked, and get the five "
                 "most relevant courses with a match score.")
    with b.container(border=True):
        st.markdown(f"#### {ICON['hub']} Academic Hub")
        st.write("Producers publish summaries, videos and trainings. Consumers browse, rate, comment "
                 "and bookmark.")
    with c.container(border=True):
        st.markdown(f"#### {ICON['profile']} Profile")
        st.write("Track your progress with charts, and find your bookmarks and activity. Producers also "
                 "see their content and its engagement.")
    if not current_user():
        st.info("Create an account or log in from the sidebar to publish, rate and bookmark.",
                icon=ICON["login"])


def page_recommender() -> None:
    st.title("Smart Resources & AI Recommender")
    st.caption("Content-based recommendations: TF-IDF over course title + skills + level, "
               "ranked by cosine similarity.")

    # Model quality first, next to the catalog facts it is measured on.
    ev = get_evaluation()
    stats = eda.get_summary_stats(COURSES)
    quality_col, catalog_col = st.columns([2.2, 1])
    with quality_col.container(border=True):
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
    with catalog_col.container(border=True):
        _section("catalog", "Catalog", f"{len(COURSES)} Computer Science courses.")
        k1, k2 = st.columns(2)
        k1.metric("Providers", stats["providers"])
        k2.metric("Average rating", stats["avg_rating"] or "N/A")

    st.write("")
    default_n = int(CONFIG["model"].get("top_n", 5))
    skills_tab, similar_tab = st.tabs([f"{ICON['search']} Search by skills / topic",
                                       f"{ICON['similar']} Similar courses"])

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
            hint = (f"No {level.lower()} courses match “{query}”. Try “All” levels or broader terms."
                    if level != "All" else f"No courses match “{query}”. Try different or broader terms.")
            render_results(results, "skill", hint)

    with similar_tab:
        c1, c2 = st.columns([5, 1.2])
        title = c1.selectbox("Pick a course you liked", MODEL.titles, index=None,
                             placeholder="Start typing a course title…", key="similar_title")
        top_n_sim = c2.number_input("Results", 1, 10, default_n, key="similar_n")
        if not title:
            st.info("Choose a course to see the most similar ones.", icon=ICON["similar"])
        else:
            src = COURSES[COURSES["title"] == title].iloc[0]
            st.caption(f"Selected: **{src['title']}** · {src['provider']} · {src['level']}")
            render_results(MODEL.recommend_by_course(title, top_n=int(top_n_sim)), "similar",
                           "No sufficiently similar courses were found.")


def page_hub() -> None:
    st.title("Academic Hub")
    user = current_user()
    tabs = [f"{ICON['Summary']} Summaries", f"{ICON['Video']} Videos",
            f"{ICON['directory']} Training Directory"]
    if user and user["role"] == "Producer":
        tabs.append(f"{ICON['publish']} Publish")
    views = st.tabs(tabs)

    def browse(resource_types: list[str], key: str) -> None:
        s_col, l_col = st.columns([4, 1.4])
        search = s_col.text_input("Search", key=f"{key}_search", placeholder="Title, skill or keyword")
        level = l_col.selectbox("Level", LEVELS, key=f"{key}_level")
        items = dp.list_resources(DB, resource_types=resource_types, search=search, level=level)
        if items.empty:
            st.info("Nothing here yet." + (" Producers can add content from the Publish tab." if not search else ""))
        for _, res in items.iterrows():
            render_resource(res, key)

    with views[0]:
        browse(["Summary"], "sum")
    with views[1]:
        browse(["Video"], "vid")
    with views[2]:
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

    if user and user["role"] == "Producer":
        with views[3]:
            render_publish_form(user)


def render_publish_form(user: dict[str, Any]) -> None:
    """Producer form for publishing a Summary, Video or Training."""
    _section("publish", "Publish a resource")
    rtype = st.radio("Type", CONFIG["app"].get("resource_types", ["Summary", "Video", "Training"]),
                     horizontal=True, key="pub_type", format_func=lambda t: f"{ICON.get(t, '')} {t}")
    max_mb = float(CONFIG["app"].get("max_upload_mb", 5))
    with st.form("publish_form", clear_on_submit=True):
        title = st.text_input("Title *")
        description = st.text_area("Short description", height=80)
        c1, c2 = st.columns(2)
        skills = c1.text_input("Skills / topics (comma-separated)", placeholder="Python, Recursion, Big-O")
        level = c2.selectbox("Level", LEVELS[1:])
        content, video_url, url, provider, upload = "", "", "", "", None
        if rtype == "Summary":
            content = st.text_area("Summary content (Markdown supported)", height=220)
            upload = st.file_uploader("…or upload a .md / .txt file", type=["md", "txt"])
        elif rtype == "Video":
            video_url = st.text_input("Video URL * (YouTube, Vimeo or direct .mp4)")
        else:
            provider = st.text_input("Organizer / provider")
            url = st.text_input("Registration or info link")
        submitted = st.form_submit_button(f"{ICON['publish']} Publish", type="primary")

    if submitted:
        if upload is not None:
            if upload.size > max_mb * 1024 * 1024:
                st.error(f"File is larger than {max_mb:g} MB.")
                return
            content = upload.getvalue().decode("utf-8", errors="replace")
        for link in (video_url, url):
            if link and not link.strip().lower().startswith(("http://", "https://")):
                st.error("Links must start with http:// or https://")
                return
        ok, msg = dp.add_resource(
            DB, title=title, resource_type=rtype, created_by=user["id"], description=description,
            content=content, url=url, video_url=video_url, skills=skills, level=level, provider=provider,
        )
        if ok:
            st.success(f"{msg} Track it in Profile → My Content.")
        else:
            st.error(msg)


# ---- Profile ------------------------------------------------------------------

def render_profile_header(user: dict[str, Any], profile: dict[str, Any]) -> None:
    """Identity card: initials avatar, name, role, email and join date."""
    initials = html.escape(user["username"][:2].upper())
    name = html.escape(user["username"])
    email = html.escape(profile.get("email") or "No email on file")
    joined = html.escape(str(profile.get("created_at", ""))[:10])
    role = html.escape(user["role"])
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:18px;padding:6px 0 2px 0;">
          <div style="width:64px;height:64px;border-radius:50%;background:#257de0;color:#ffffff;
                      display:flex;align-items:center;justify-content:center;
                      font-size:24px;font-weight:700;flex-shrink:0;">{initials}</div>
          <div>
            <div style="font-size:1.6rem;font-weight:700;line-height:1.2;">{name}</div>
            <div style="opacity:0.75;font-size:0.92rem;margin-top:4px;">
              <span style="border:1px solid rgba(37,125,224,0.6);color:#338ced;border-radius:999px;
                           padding:1px 10px;font-weight:600;font-size:0.8rem;">{role}</span>
              &nbsp;&nbsp;{email}&nbsp;&nbsp;·&nbsp;&nbsp;Joined {joined}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_consumer_progress(interactions: pd.DataFrame) -> None:
    """Consumer "My Progress": interactions by type, engaged content breakdown, activity timeline."""
    if interactions.empty:
        st.info("Your progress charts will appear here once you start learning: rate, comment on or "
                "bookmark resources in the Academic Hub or the AI Recommender.", icon=ICON["progress"])
        return
    dark = _is_dark_theme()
    left, right = st.columns(2)
    with left.container(border=True):
        counts = eda.progress_interaction_counts(interactions)
        st.markdown("**My interactions**")
        st.caption(f"{_plural(int(counts['count'].sum()), 'interaction')} with "
                   f"{_plural(interactions['resource_id'].nunique(), 'different resource')}")
        _chart(eda.bar_spec(counts, "type", "count", order=eda.INTERACTION_ORDER,
                            value_title="Interactions", dark=dark))
    with right.container(border=True):
        st.markdown("**What I engage with**")
        group = st.radio("Group by", ["Content type", "Difficulty", "Topic"],
                         horizontal=True, key="prog_group", label_visibility="collapsed")
        by = {"Content type": "type", "Difficulty": "level", "Topic": "topic"}[group]
        breakdown = eda.progress_content_breakdown(interactions, by)
        if breakdown.empty or breakdown["count"].sum() == 0:
            st.info("The resources you engaged with have no topic tags yet.")
        else:
            _chart(eda.bar_spec(breakdown, "category", "count", value_title="Resources", dark=dark))
    with st.container(border=True):
        st.markdown("**Activity over time**")
        st.caption("Ratings, comments and bookmarks per day.")
        _chart(eda.timeline_spec(eda.progress_activity_timeline(interactions), stacked=True, dark=dark))


def render_producer_progress(mine: pd.DataFrame, received: pd.DataFrame) -> None:
    """Producer "My Progress": publishing output, audience engagement, activity over time."""
    if mine.empty:
        st.info("Your progress charts will appear here once you publish. Share your first summary, "
                "video or training from Academic Hub → Publish.", icon=ICON["progress"])
        return
    dark = _is_dark_theme()
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Published content**")
        st.caption(f"{_plural(len(mine), 'item')} published")
        _chart(eda.bar_spec(eda.progress_published_counts(mine), "type", "count",
                            value_title="Items published", dark=dark))
    with right.container(border=True):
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
            _chart(eda.stacked_bar_spec(eda.progress_engagement_breakdown(received, by), "category", dark=dark))
    with st.container(border=True):
        st.markdown("**Activity over time**")
        timeline_view = st.radio("Timeline", ["Engagement received", "Items published"], horizontal=True,
                                 key="prog_timeline", label_visibility="collapsed")
        if timeline_view == "Items published":
            _chart(eda.timeline_spec(eda.progress_publishing_timeline(mine), stacked=False,
                                     value_title="Items published", dark=dark))
        elif received.empty:
            st.info("Engagement over time will appear once students interact with your content.")
        else:
            _chart(eda.timeline_spec(eda.progress_activity_timeline(received), stacked=True, dark=dark))


def render_bookmarks(bookmarks: pd.DataFrame) -> None:
    """Compact list of saved resources with open / read and remove actions."""
    if bookmarks.empty:
        st.info("No bookmarks yet. Use the Bookmark button on any resource or AI recommendation.",
                icon=ICON["bookmark"])
        return
    st.caption(f"{_plural(len(bookmarks), 'saved resource')}")
    for _, res in bookmarks.iterrows():
        rid = int(res["id"])
        with st.container(border=True):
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


def render_activity(feed: pd.DataFrame, show_user: bool, empty_message: str) -> None:
    """Activity as a clean table, newest first."""
    if feed.empty:
        st.info(empty_message, icon=ICON["history"])
        return
    st.caption(f"{_plural(len(feed), 'interaction')}, newest first")
    st.dataframe(activity_table(feed, show_user), hide_index=True, use_container_width=True)


def page_profile() -> None:
    user = current_user()
    if not user:
        st.title("Profile")
        st.info("Log in or create an account from the sidebar to see your profile.", icon=ICON["login"])
        return
    profile = dp.get_user_profile(DB, user["id"]) or {}
    is_producer = user["role"] == "Producer"

    # 1) Identity
    render_profile_header(user, profile)
    if not profile.get("email"):
        with st.expander("Add an email address to your account", icon=ICON["profile"]):
            with st.form("add_email"):
                email = st.text_input("Email", placeholder="name@example.com")
                if st.form_submit_button(f"{ICON['save']} Save email"):
                    ok, msg = dp.update_user_email(DB, user["id"], email)
                    if ok:
                        st.rerun()
                    st.error(msg)

    # 2) Overview numbers
    activity = dp.get_user_activity(DB, user["id"])
    bookmarks = dp.get_user_bookmarks(DB, user["id"])
    ratings_given = int((activity["interaction_type"] == "rating").sum())
    comments_posted = int((activity["interaction_type"] == "comment").sum())
    st.write("")
    with st.container(border=True):
        if is_producer:
            mine = dp.list_resources(DB, created_by=user["id"])
            received = dp.get_interactions_on_user_content(DB, user["id"])
            rec_ratings = received.loc[received["interaction_type"] == "rating", "rating"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Published items", len(mine))
            m2.metric("Activity on my account", len(received),
                      help="Ratings, comments and bookmarks other members made on your content.")
            m3.metric("Avg rating received", f"{rec_ratings.mean():.1f} ★" if not rec_ratings.empty else "N/A")
            m4.metric("My bookmarks", len(bookmarks))
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Ratings given", ratings_given)
            m2.metric("Comments posted", comments_posted)
            m3.metric("Bookmarks", len(bookmarks))
            m4.metric("Resources explored", dp.get_user_interactions(DB, user["id"])["resource_id"].nunique())

    # 3) Sections — producers see their work first, then their personal library.
    st.write("")
    if is_producer:
        names = [f"{ICON['progress']} My Progress", f"{ICON['content']} My Content",
                 f"{ICON['account_activity']} Activity on my account",
                 f"{ICON['bookmark']} Bookmarks", f"{ICON['history']} My Activity"]
        t_progress, t_content, t_account, t_bookmarks, t_activity = st.tabs(names)
    else:
        names = [f"{ICON['progress']} My Progress", f"{ICON['bookmark']} Bookmarks",
                 f"{ICON['history']} My Activity"]
        t_progress, t_bookmarks, t_activity = st.tabs(names)

    with t_progress:
        if is_producer:
            render_producer_progress(mine, received)
        else:
            render_consumer_progress(dp.get_user_interactions(DB, user["id"]))
    with t_bookmarks:
        render_bookmarks(bookmarks)
    with t_activity:
        render_activity(activity, show_user=False,
                        empty_message="No ratings or comments yet. Explore the Academic Hub to get started.")

    if is_producer:
        with t_content:
            if mine.empty:
                st.info("You haven't published anything yet. Use Academic Hub → Publish.", icon=ICON["publish"])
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


# =============================================================================
# Entry point
# =============================================================================

st.set_page_config(page_title="TechBridge", page_icon=ICON["brand"], layout="wide")

try:
    CONFIG = get_config()
    COURSES = get_courses()
    MODEL = get_model()
    DB = ensure_database()
except FileNotFoundError as exc:
    st.error(f"**Setup required:** {exc}")
    st.stop()
except ValueError as exc:
    st.error(f"**Data problem:** {exc}")
    st.stop()

PAGES = {
    PAGE_HOME: page_home,
    PAGE_AI: page_recommender,
    PAGE_HUB: page_hub,
    PAGE_PROFILE: page_profile,
}
PAGES[render_sidebar()]() 