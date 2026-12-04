"""
Unit and integration tests for the TechBridge pipeline.

Run from the project root::

    pytest -v

Synthetic-data tests always run; tests on the real Coursera file are skipped
if ``data/raw/courses.csv`` is absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from any directory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import data_processor as dp
from src import eda_visualizer as eda
from src.ai_model import RESULT_COLUMNS, CourseRecommender

CONFIG = dp.load_config()
RAW_PATH = Path(CONFIG["paths"]["raw_data_path"])
needs_raw = pytest.mark.skipif(not RAW_PATH.exists(), reason="raw dataset not available")


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def raw_sample() -> pd.DataFrame:
    """Small raw-format frame mixing CS and non-CS courses, NaNs and duplicates."""
    rows = [
        # url, price, course_by, title, skills, ratings, reviews, level/type/duration
        ("u1", "Free", "Uni A", "Python Programming Basics", "Python Programming, Data Structures, Algorithms", 4.8, "(1.2k reviews)", "Beginner · Course · 1-3 Months"),
        ("u2", "Free", "Uni B", "Introduction to Machine Learning", "Machine Learning, Statistics, Python Programming", 4.7, "(35.5k reviews)", "Intermediate · Course · 1-4 Weeks"),
        ("u3", np.nan, "Uni C", "SQL for Data Science", "SQL, Databases, Data Analysis", np.nan, np.nan, "Beginner · Guided Project · Less Than 2 Hours"),
        ("u4", "Free", "Uni D", "The Science of Well-Being", "Personal Development, Resilience", 4.9, "(29 reviews)", "Mixed · Course · 1-3 Months"),
        ("u5", "Free", "Uni E", "Indigenous Canada", "Culture, Storytelling, Algorithms, Theoretical Computer Science", 4.8, "(20.8k reviews)", "Mixed · Course · 1-3 Months"),
        ("u6", "Free", "Uni F", "Cybersecurity for Everyone", np.nan, 4.6, "(500 reviews)", "Advanced · Course · 1-3 Months"),
        ("u7", "Free", "Uni G", "Financial Markets", "Finance, Banking", 4.8, "(24k reviews)", "Beginner · Course · 1-3 Months"),
        ("u8", "Free", "Uni H", "Initiation à la programmation (en C++)", "Computer Programming, C++", 4.5, "(80 reviews)", "Beginner · Course · 1-3 Months"),
        ("u1", "Free", "Uni A", "Python Programming Basics", "Python Programming, Data Structures, Algorithms", 4.8, "(1.2k reviews)", "Beginner · Course · 1-3 Months"),  # duplicate
        ("u9", "Free", "Uni I", np.nan, "Python", 4.0, "(10 reviews)", "Beginner · Course · 1-3 Months"),  # no title
    ]
    cols = ["url", "price", "course_by", "title", "skills", "ratings", "reviews", "level, type and duration"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def processed_sample(raw_sample: pd.DataFrame) -> pd.DataFrame:
    cleaned = dp.clean_data(raw_sample, CONFIG)
    return dp.build_combined_features(dp.filter_cs_courses(cleaned, CONFIG))


@pytest.fixture(scope="module")
def real_processed() -> pd.DataFrame:
    raw = dp.load_raw_data(RAW_PATH)
    return dp.build_combined_features(dp.filter_cs_courses(dp.clean_data(raw, CONFIG), CONFIG))


@pytest.fixture(scope="module")
def real_model(real_processed: pd.DataFrame) -> CourseRecommender:
    return CourseRecommender(max_features=CONFIG["model"]["max_features"]).fit(real_processed)


# -----------------------------------------------------------------------------
# Helpers & configuration
# -----------------------------------------------------------------------------

def test_config_paths_are_absolute():
    for key in ("raw_data_path", "processed_data_path", "db_path"):
        assert Path(CONFIG["paths"][key]).is_absolute()
    assert CONFIG["model"]["top_n"] == 5
    assert CONFIG["model"]["max_features"] == 5000


def test_missing_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        dp.load_config(tmp_path / "nope.yaml")


def test_missing_raw_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        dp.load_raw_data(tmp_path / "missing.csv")


@pytest.mark.parametrize("raw, expected", [
    ("(35.5k reviews)", 35_500), ("(29 reviews)", 29), ("(1.2M reviews)", 1_200_000),
    (np.nan, 0), (None, 0), ("no reviews", 0),
])
def test_parse_review_count(raw, expected):
    assert dp.parse_review_count(raw) == expected


def test_normalize_text_keeps_language_tokens():
    assert dp.normalize_text("Intro to C++ & C#!") == "intro to cplusplus csharp"
    assert dp.normalize_text(np.nan) == ""
    assert dp.normalize_text("Programación en Python") == "programación en python"


def test_split_level_type_duration():
    levels = CONFIG["preprocessing"]["valid_levels"]
    assert dp.split_level_type_duration("Advanced · Course · 3-6 Months", levels, "Mixed") == (
        "Advanced", "Course", "3-6 Months")
    assert dp.split_level_type_duration(np.nan, levels, "Mixed") == ("Mixed", "Unknown", "Unknown")


def test_keyword_matching_is_whole_word():
    assert dp.match_keywords("Intro to AI", ["ai"]) == ["ai"]
    assert dp.match_keywords("Ce que j'ai appris", ["ai"]) == []      # French "j'ai"
    assert dp.match_keywords("Maintenance basics", ["ai"]) == []


# -----------------------------------------------------------------------------
# Cleaning & filtering integrity
# -----------------------------------------------------------------------------

def test_clean_data_handles_nans_and_duplicates(raw_sample):
    cleaned = dp.clean_data(raw_sample, CONFIG)
    assert cleaned["url"].is_unique
    assert cleaned["title"].notna().all() and (cleaned["title"] != "").all()   # no-title row dropped
    assert len(cleaned) == 8
    for col in ("skills", "provider", "price", "level", "title_clean", "skills_clean"):
        assert cleaned[col].notna().all(), col
    assert set(cleaned["level"]) <= set(CONFIG["preprocessing"]["valid_levels"])
    assert cleaned.loc[cleaned["url"] == "u3", "num_reviews"].item() == 0
    assert pd.isna(cleaned.loc[cleaned["url"] == "u3", "rating"].item())     # not imputed


def test_filter_keeps_only_cs(processed_sample):
    titles = set(processed_sample["title"])
    assert {"Python Programming Basics", "Introduction to Machine Learning", "SQL for Data Science",
            "Cybersecurity for Everyone", "Initiation à la programmation (en C++)"} <= titles
    # Non-CS courses, including one with noisy CS skill tags, are removed.
    assert not titles & {"The Science of Well-Being", "Indigenous Canada", "Financial Markets"}


def test_combined_features_complete(processed_sample):
    assert processed_sample["combined_features"].notna().all()
    assert (processed_sample["combined_features"].str.len() > 0).all()
    row = processed_sample.set_index("title").loc["Python Programming Basics"]
    assert "python" in row["combined_features"] and "beginner" in row["combined_features"]
    assert list(processed_sample.columns) == dp.PROCESSED_COLUMNS
    assert processed_sample["course_id"].is_unique


@needs_raw
def test_real_dataset_only_cs_and_no_nulls(real_processed):
    assert 50 <= len(real_processed) <= 300
    assert real_processed["combined_features"].notna().all()
    assert (real_processed["combined_features"].str.strip() != "").all()
    assert real_processed["url"].is_unique
    assert all(dp.is_cs_course(r.title, r.skills, CONFIG) for r in real_processed.itertuples())
    assert "The Science of Well-Being" not in set(real_processed["title"])


@needs_raw
def test_export_roundtrip(real_processed, tmp_path):
    path = dp.export_processed(real_processed, tmp_path / "out" / "clean.csv")
    reloaded = dp.load_processed_data(path)
    assert len(reloaded) == len(real_processed)
    assert reloaded["combined_features"].notna().all()


# -----------------------------------------------------------------------------
# Recommender
# -----------------------------------------------------------------------------

@needs_raw
@pytest.mark.parametrize("query", ["Python data structures", "Machine Learning", "SQL databases"])
def test_recommend_by_skills_shape_and_validity(real_model, query):
    recs = real_model.recommend_by_skills(query, top_n=5)
    assert list(recs.columns) == RESULT_COLUMNS
    assert 0 < len(recs) <= 5
    assert recs["similarity"].between(0, 1).all()
    assert recs["match_score"].between(0, 100).all()
    assert recs["similarity"].is_monotonic_decreasing
    top_text = real_model.df.set_index("course_id").loc[recs.iloc[0]["course_id"], "combined_features"]
    assert query.split()[0].lower() in top_text            # best match actually mentions the topic


@needs_raw
def test_recommend_by_skills_level_filter(real_model):
    recs = real_model.recommend_by_skills("python", level_filter="Beginner", top_n=5)
    assert not recs.empty and (recs["level"] == "Beginner").all()
    assert len(real_model.recommend_by_skills("python", level_filter="All")) == 5


@needs_raw
def test_recommend_by_course_excludes_itself(real_model):
    title = "Programming Languages, Part A"
    recs = real_model.recommend_by_course(title, top_n=5)
    assert len(recs) == 5
    assert title not in set(recs["title"])
    assert "Programming Languages, Part B" in set(recs["title"])


@needs_raw
def test_recommend_by_course_fuzzy_and_case_insensitive(real_model):
    assert not real_model.recommend_by_course("programming languages, part a").empty
    assert not real_model.recommend_by_course("Cryptgraphy I").empty       # typo


@needs_raw
@pytest.mark.parametrize("bad", ["", "   ", None])
def test_empty_inputs_return_empty(real_model, bad):
    assert real_model.recommend_by_skills(bad).empty
    assert real_model.recommend_by_course(bad).empty


@needs_raw
def test_unknown_inputs_return_empty(real_model):
    assert real_model.recommend_by_course("zzzzqqqq nonexistent").empty
    assert real_model.recommend_by_skills("qwxyzv").empty


@needs_raw
def test_evaluate_metrics_in_range(real_model):
    ev = real_model.evaluate(["machine learning", "sql databases"])
    for key in ("avg_similarity", "avg_skill_overlap", "level_consistency", "catalog_coverage",
                "query_avg_similarity", "query_hit_rate"):
        assert 0.0 <= ev[key] <= 1.0, key
    assert ev["query_hit_rate"] > 0.5


def test_unfitted_and_empty_model_errors():
    with pytest.raises(RuntimeError):
        CourseRecommender().recommend_by_skills("python")
    with pytest.raises(ValueError):
        CourseRecommender().fit(pd.DataFrame())


# -----------------------------------------------------------------------------
# EDA
# -----------------------------------------------------------------------------

def test_eda_functions_return_figures(processed_sample):
    for fig in (eda.plot_level_distribution(processed_sample), eda.plot_top_providers(processed_sample),
                eda.plot_level_distribution(processed_sample.iloc[0:0]),
                eda.plot_top_providers(processed_sample.iloc[0:0])):
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_removed_catalog_charts_are_gone():
    for name in ("plot_top_skills", "plot_rating_distribution", "plot_ratings_and_providers", "count_skills"):
        assert not hasattr(eda, name), name
    assert eda.CATALOG_CHARTS == ("levels", "providers")


# -----------------------------------------------------------------------------
# SQLite layer
# -----------------------------------------------------------------------------

def test_database_roundtrip(processed_sample, tmp_path):
    db = tmp_path / "test.db"
    dp.init_db(db)
    assert dp.sync_courses_to_db(processed_sample, db) == len(processed_sample)
    dp.sync_courses_to_db(processed_sample, db)                           # idempotent
    assert len(dp.list_resources(db, resource_types=["Course"])) == len(processed_sample)

    ok, _ = dp.create_user(db, "alice", "alice@uni.edu", "secret123", "Producer")
    assert ok
    assert not dp.create_user(db, "ALICE", "x@uni.edu", "secret123", "Consumer")[0]   # usernames are case-insensitive
    assert not dp.create_user(db, "bo", "bo@uni.edu", "secret123", "Consumer")[0]      # too short
    dp.create_user(db, "bob", "bob@uni.edu", "hunter22", "Consumer")
    alice = dp.authenticate_user(db, "alice", "secret123")
    bob = dp.authenticate_user(db, "bob", "hunter22")
    assert alice["role"] == "Producer" and bob["role"] == "Consumer"
    assert dp.authenticate_user(db, "alice", "wrong") is None

    assert not dp.add_resource(db, title="", resource_type="Summary", created_by=alice["id"])[0]
    assert not dp.add_resource(db, title="Vid", resource_type="Video", created_by=alice["id"])[0]
    assert dp.add_resource(db, title="Recursion notes", resource_type="Summary", created_by=alice["id"],
                           content="# Recursion\nBase case first.", skills="Recursion")[0]
    rid = int(dp.list_resources(db, resource_types=["Summary"]).iloc[0]["id"])

    assert dp.toggle_bookmark(db, bob["id"], rid) is True
    assert dp.is_bookmarked(db, bob["id"], rid)
    dp.rate_resource(db, bob["id"], rid, 4)
    dp.rate_resource(db, bob["id"], rid, 5)                              # update, not duplicate
    assert dp.get_user_rating(db, bob["id"], rid) == 5
    with pytest.raises(ValueError):
        dp.rate_resource(db, bob["id"], rid, 9)
    assert dp.add_comment(db, bob["id"], rid, "Very clear, thanks!")
    assert not dp.add_comment(db, bob["id"], rid, "   ")

    row = dp.list_resources(db, resource_types=["Summary"]).iloc[0]
    assert (row["rating_count"], row["comment_count"], row["bookmark_count"]) == (1, 1, 1)
    assert row["user_rating"] == 5
    assert len(dp.get_user_bookmarks(db, bob["id"])) == 1
    assert dp.toggle_bookmark(db, bob["id"], rid) is False
    assert dp.get_user_bookmarks(db, bob["id"]).empty


def test_sync_prunes_stale_courses_but_keeps_engaged(processed_sample, tmp_path):
    db = tmp_path / "prune.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)
    dp.create_user(db, "carol", "carol@uni.edu", "secret123", "Consumer")
    carol = dp.authenticate_user(db, "carol", "secret123")
    first, second = processed_sample.iloc[0], processed_sample.iloc[1]
    dp.toggle_bookmark(db, carol["id"], dp.get_resource_id_by_url(db, first["url"]))
    dp.sync_courses_to_db(processed_sample.iloc[2:], db)                  # both dropped from catalog
    assert dp.get_resource_id_by_url(db, first["url"]) is not None        # bookmarked -> kept
    assert dp.get_resource_id_by_url(db, second["url"]) is None           # untouched -> pruned


# -----------------------------------------------------------------------------
# Registration with email, migration, profile & home counts
# -----------------------------------------------------------------------------

def test_registration_requires_valid_unique_email(tmp_path):
    db = tmp_path / "auth.db"
    dp.init_db(db)
    assert not dp.create_user(db, "dana", "not-an-email", "secret123", "Consumer")[0]
    assert not dp.create_user(db, "dana", "", "secret123", "Consumer")[0]
    ok, msg = dp.create_user(db, "dana", "Dana@Uni.edu", "secret123", "Consumer")
    assert ok, msg
    ok, msg = dp.create_user(db, "dana2", "dana@uni.EDU", "secret123", "Consumer")   # same email, other case
    assert not ok and "email" in msg.lower()
    ok, msg = dp.create_user(db, "Dana", "other@uni.edu", "secret123", "Consumer")   # same username
    assert not ok and "username" in msg.lower()
    user = dp.authenticate_user(db, "dana", "secret123")                              # login = username + password
    assert user and dp.get_user_profile(db, user["id"])["email"] == "dana@uni.edu"
    assert "password_hash" not in dp.get_user_profile(db, user["id"])


def test_init_db_migrates_old_database_without_email(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL, salt TEXT NOT NULL, role TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')));
        INSERT INTO users (username, password_hash, salt, role) VALUES ('legacy', 'x', '00', 'Consumer');
    """)
    conn.close()
    dp.init_db(db)
    dp.init_db(db)                                                  # running twice is safe
    legacy_id = 1
    assert dp.get_user_profile(db, legacy_id)["email"] is None    # old account kept
    assert dp.update_user_email(db, legacy_id, "legacy@uni.edu")[0]
    assert not dp.update_user_email(db, legacy_id, "bad")[0]
    assert dp.create_user(db, "newbie", "new@uni.edu", "secret123", "Producer")[0]
    assert not dp.create_user(db, "newbie2", "LEGACY@uni.edu", "secret123", "Producer")[0]


def test_home_counts_and_profile_activity(processed_sample, tmp_path):
    db = tmp_path / "profile.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)
    dp.create_user(db, "prod", "prod@uni.edu", "secret123", "Producer")
    dp.create_user(db, "cons", "cons@uni.edu", "secret123", "Consumer")
    dp.create_user(db, "cons2", "cons2@uni.edu", "secret123", "Consumer")
    prod = dp.authenticate_user(db, "prod", "secret123")
    cons = dp.authenticate_user(db, "cons", "secret123")
    assert dp.count_users_by_role(db) == {"Producer": 1, "Consumer": 2}

    dp.add_resource(db, title="Graphs", resource_type="Summary", created_by=prod["id"], content="BFS/DFS")
    dp.add_resource(db, title="Sorting", resource_type="Video", created_by=prod["id"],
                    video_url="https://www.youtube.com/watch?v=x")
    dp.add_resource(db, title="Hackathon", resource_type="Training", created_by=prod["id"])
    counts = dp.count_resources_by_type(db)
    assert (counts["Summary"], counts["Video"], counts["Training"]) == (1, 1, 1)
    assert counts["Course"] == len(processed_sample)

    mine = dp.list_resources(db, created_by=prod["id"])
    summary_id = int(mine.loc[mine["resource_type"] == "Summary", "id"].item())
    video_id = int(mine.loc[mine["resource_type"] == "Video", "id"].item())
    dp.rate_resource(db, cons["id"], summary_id, 5)
    dp.add_comment(db, cons["id"], video_id, "Nice video")
    dp.toggle_bookmark(db, cons["id"], video_id)

    activity = dp.get_user_activity(db, cons["id"])             # consumer's own ratings & comments
    assert set(activity["interaction_type"]) == {"rating", "comment"}
    assert set(activity["title"]) == {"Graphs", "Sorting"}

    received = dp.get_interactions_on_user_content(db, prod["id"])   # producer's feedback feed
    assert len(received) == 3 and set(received["username"]) == {"cons"}
    assert dp.get_interactions_on_user_content(db, cons["id"]).empty
    assert dp.get_user_activity(db, prod["id"]).empty


# -----------------------------------------------------------------------------
# Profile "My Progress" charts
# -----------------------------------------------------------------------------

def test_my_progress_consumer_and_producer(processed_sample, tmp_path):
    import json
    db = tmp_path / "progress.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)
    dp.create_user(db, "pro", "pro@uni.edu", "secret123", "Producer")
    dp.create_user(db, "stu", "stu@uni.edu", "secret123", "Consumer")
    pro = dp.authenticate_user(db, "pro", "secret123")
    stu = dp.authenticate_user(db, "stu", "secret123")

    # Empty states: new users produce empty / all-zero data, never errors.
    empty = dp.get_user_interactions(db, stu["id"])
    assert empty.empty
    assert eda.progress_interaction_counts(empty)["count"].sum() == 0
    for by in ("type", "level"):
        assert eda.progress_content_breakdown(empty, by).empty
    assert eda.progress_published_counts(dp.list_resources(db, created_by=pro["id"]))["count"].sum() == 0

    dp.add_resource(db, title="Graphs", resource_type="Summary", created_by=pro["id"],
                    content="BFS", level="Intermediate", skills="Graphs, Python")
    dp.add_resource(db, title="Sorting", resource_type="Video", created_by=pro["id"],
                    video_url="https://youtu.be/x", level="Beginner", skills="Algorithms")
    mine = dp.list_resources(db, created_by=pro["id"])
    sid = int(mine.loc[mine["title"] == "Graphs", "id"].item())
    vid = int(mine.loc[mine["title"] == "Sorting", "id"].item())
    course_id = dp.get_resource_id_by_url(db, processed_sample.iloc[0]["url"])
    dp.rate_resource(db, stu["id"], sid, 5)
    dp.add_comment(db, stu["id"], sid, "Great")
    dp.toggle_bookmark(db, stu["id"], vid)
    dp.toggle_bookmark(db, stu["id"], course_id)

    # Consumer charts
    inter = dp.get_user_interactions(db, stu["id"])
    counts = eda.progress_interaction_counts(inter).set_index("type")["count"]
    assert counts.to_dict() == {"Ratings": 1, "Comments": 1, "Bookmarks": 2}
    by_type = eda.progress_content_breakdown(inter, "type").set_index("category")["count"]
    assert by_type.to_dict() == {"Course": 1, "Summary": 1, "Video": 1}       # distinct resources
    by_level = eda.progress_content_breakdown(inter, "level")
    assert list(by_level["category"]) == eda.LEVEL_ORDER and by_level["count"].sum() == 3
    with pytest.raises(ValueError):                                   # "topic" grouping was removed
        eda.progress_content_breakdown(inter, "topic")

    # Producer charts
    published = eda.progress_published_counts(mine).set_index("type")["count"]
    assert published.to_dict() == {"Summaries": 1, "Videos": 1, "Training directory": 0}
    received = dp.get_interactions_on_user_content(db, pro["id"])
    per_type = eda.progress_engagement_breakdown(received, "type")
    assert per_type["count"].sum() == 3                                       # course bookmark excluded
    assert set(per_type["category"]) == {"Summaries", "Videos"}
    per_item = eda.progress_engagement_breakdown(received, "item")
    assert per_item.groupby("category")["count"].sum().to_dict() == {"Graphs": 2, "Sorting": 1}

    with pytest.raises(ValueError):
        eda.progress_content_breakdown(inter, "colour")

    # Interactive Plotly figures (skipped where Plotly is not installed).
    pytest.importorskip("plotly")
    counts_fig = eda.bar_figure(eda.progress_interaction_counts(inter), "type", "count",
                                order=eda.INTERACTION_ORDER, color=eda.PRODUCER_ACCENT)
    assert list(counts_fig.data[0].y) == eda.INTERACTION_ORDER
    assert list(counts_fig.data[0].x) == [1, 1, 2]
    assert counts_fig.data[0].marker.color == eda.PRODUCER_ACCENT
    stacked = eda.stacked_bar_figure(per_type, "category")
    assert [t.name for t in stacked.data] == eda.INTERACTION_ORDER
    assert [t.marker.color for t in stacked.data] == [eda.INTERACTION_COLORS[k] for k in eda.INTERACTION_ORDER]
    assert sum(sum(t.x) for t in stacked.data) == 3
    assert sum(counts_fig.data[0].x) == 4


# -----------------------------------------------------------------------------
# Item 2 - Validate step
# -----------------------------------------------------------------------------

def _statuses(report):
    return {c.name: c.status for c in report.checks}


@needs_raw
def test_validate_real_dataset_passes():
    raw = dp.load_raw_data(RAW_PATH)
    report = dp.validate_data(raw, CONFIG)
    assert report.passed and report.counts()["fail"] == 0
    assert {"Non-empty file", "Required columns", "Config values", "Rating range", "Duplicates",
            "Title and URL present", "Level values", "Missing values"} <= set(_statuses(report))
    assert report.stats["rows"] == len(raw)
    assert list(report.to_frame().columns) == ["name", "status", "detail"]


def test_validate_flags_problems_without_modifying_input(raw_sample):
    data = raw_sample.copy()
    data.loc[3, "ratings"] = 7.5                      # out of range (rows 0 and 8 stay exact duplicates)
    data["ratings"] = data["ratings"].astype(object)
    data.loc[5, "ratings"] = "great"                  # non-numeric
    data.loc[2, "level, type and duration"] = "Expert · Course · 1-3 Months"   # unknown level
    before = data.copy()
    report = dp.validate_data(data, CONFIG)
    status = _statuses(report)
    assert report.passed                               # warnings only, nothing blocking
    assert status["Rating range"] == "warn" and report.stats["ratings_invalid"] == 2
    assert status["Title and URL present"] == "warn" and report.stats["rows_missing_title_or_url"] == 1
    assert status["Duplicates"] == "warn" and report.stats["duplicate_rows"] == 1
    assert status["Level values"] == "warn" and report.stats["unknown_levels"] == 1
    pd.testing.assert_frame_equal(data, before)        # validation never changes the data


def test_validate_blocking_failures(raw_sample):
    empty = dp.validate_data(pd.DataFrame(), CONFIG)
    assert not empty.passed and _statuses(empty)["Non-empty file"] == "fail"
    with pytest.raises(ValueError, match="validation failed"):
        empty.raise_if_failed()

    no_title = dp.validate_data(raw_sample.drop(columns=["title"]), CONFIG)
    assert _statuses(no_title)["Required columns"] == "fail"

    import copy
    bad_cfg = copy.deepcopy(CONFIG)
    bad_cfg["model"]["top_n"] = 0
    bad_cfg["cs_filter"]["min_cs_skill_ratio"] = 1.5
    bad = dp.validate_data(raw_sample, bad_cfg)
    assert _statuses(bad)["Config values"] == "fail"
    assert "model.top_n" in " ".join(bad.errors) and "min_cs_skill_ratio" in " ".join(bad.errors)


def test_empty_file_stops_pipeline_with_clear_message(tmp_path):
    import copy
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert dp.load_raw_data(empty).empty
    cfg = copy.deepcopy(CONFIG)
    cfg["paths"]["raw_data_path"] = str(empty)
    with pytest.raises(ValueError, match="Non-empty file"):
        dp.process_dataset(cfg, export=False)


# -----------------------------------------------------------------------------
# Item 3 - Summary step
# -----------------------------------------------------------------------------

def test_cleaning_stats_are_recorded(raw_sample):
    cleaned = dp.clean_data(raw_sample, CONFIG)
    stats = cleaned.attrs["cleaning_stats"]
    assert stats["rows_in"] == 10 and stats["rows_out"] == 8
    assert stats["dropped_missing_title_or_url"] == 1 and stats["duplicates_removed"] == 1
    assert stats["missing_skills_filled"] == 1


def test_summarize_pipeline_on_sample(raw_sample):
    report = dp.validate_data(raw_sample, CONFIG)
    cleaned = dp.clean_data(raw_sample, CONFIG)
    cs_only = dp.filter_cs_courses(cleaned, CONFIG)
    processed = dp.build_combined_features(cs_only)
    summary = dp.summarize_pipeline(raw_sample, report, cleaned, cs_only, processed)
    stages = {s["stage"]: s for s in summary["stages"]}
    assert list(stages) == ["Load", "Validate", "Clean", "Filter (CS only)", "Transform", "Export"]
    assert stages["Load"]["rows"] == 10 and stages["Clean"]["rows"] == 8 and stages["Clean"]["change"] == -2
    assert stages["Filter (CS only)"]["rows"] == len(processed) == 5
    assert summary["rows_loaded"] == 10 and summary["rows_exported"] == 5
    assert "10 rows loaded -> 5 CS courses exported" in summary["text"]


@needs_raw
def test_process_dataset_exports_summary_json(tmp_path):
    import copy, json
    cfg = copy.deepcopy(CONFIG)
    cfg["paths"]["processed_data_path"] = str(tmp_path / "clean.csv")
    cfg["paths"]["summary_path"] = str(tmp_path / "summary.json")
    processed, summary = dp.process_dataset(cfg, export=True)
    assert (tmp_path / "clean.csv").exists()
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved["rows_loaded"] == 988 and saved["rows_exported"] == len(processed) == 93
    assert saved["validation"]["passed"] is True
    assert [s["rows"] for s in saved["stages"]][:4] == [988, 988, 988, 93]
    assert summary["stages"][-1]["details"] == "saved to clean.csv"


# -----------------------------------------------------------------------------
# Item 4 - Logging
# -----------------------------------------------------------------------------

def test_setup_logging_prints_formatted_messages_once(capsys):
    import logging
    dp.setup_logging("INFO", logger_names=("techbridge_test",))
    dp.setup_logging("INFO", logger_names=("techbridge_test",))       # Streamlit re-runs: no duplicates
    log = logging.getLogger("techbridge_test.app")
    log.info("hello from the test")
    err = capsys.readouterr().err
    assert err.count("hello from the test") == 1
    assert "| INFO     | techbridge_test.app | hello from the test" in err
    assert len([h for h in logging.getLogger("techbridge_test").handlers
                if getattr(h, "_techbridge_handler", False)]) == 1


# -----------------------------------------------------------------------------
# Item 1 - Catalog charts in the app
# -----------------------------------------------------------------------------

@needs_raw
@pytest.mark.parametrize("dark", [False, True])
def test_catalog_charts_render_to_png(real_processed, dark):
    for chart in eda.CATALOG_CHARTS:
        png = eda.figure_to_png(eda.catalog_figure(chart, real_processed, CONFIG, dark), dpi=60)
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 1000
    with pytest.raises(ValueError):
        eda.catalog_figure("pie", real_processed, CONFIG)


# -----------------------------------------------------------------------------
# Item 5 - Limitations & qualitative error analysis
# -----------------------------------------------------------------------------

@needs_raw
def test_error_analysis_cases_match_live_model(real_model):
    cases = {c["query"]: c for c in CONFIG["model"]["error_analysis_cases"]}
    assert {"web development javascript", "ethical hacking"} <= set(cases)
    for case in cases.values():
        assert case["intent"] and case["observation"] and case["cause"]

    web = real_model.recommend_by_skills("web development javascript", top_n=3)
    assert "Wix" in web.iloc[0]["title"]                       # keyword overlap, not JS intent
    assert not real_model.df["combined_features"].str.contains("javascript").any()
    beginners = real_model.recommend_by_skills("python for absolute beginners", top_n=3)
    assert "Bioinformatics" in beginners.iloc[0]["title"]
    assert real_model.recommend_by_skills("ethical hacking").empty
    assert real_model.recommend_by_skills("aprendizaje automático").empty
    assert real_model.recommend_by_skills("neural nets", top_n=1).iloc[0]["match_score"] < 30


# -----------------------------------------------------------------------------
# Contextual search feedback (limitations shown when they matter)
# -----------------------------------------------------------------------------

@needs_raw
def test_analyze_query_explains_unknown_words_and_typos(real_model):
    web = real_model.analyze_query("web development javascript")
    assert web["known"] == ["web", "development"] and web["unknown"] == ["javascript"]
    typo = real_model.analyze_query("pyhton machne learning")
    assert typo["suggestions"] == {"pyhton": "python", "machne": "machine"}
    assert real_model.analyze_query("ethical hacking")["known"] == []
    beginners = real_model.analyze_query("python for absolute beginners")
    assert "for" not in beginners["terms"]                      # stop words are ignored, not "unknown"
    assert real_model.analyze_query("the of and")["terms"] == []
    assert real_model.analyze_query("")["terms"] == []
    assert real_model.analyze_query(None)["unknown"] == []


def test_clean_details_mention_only_what_happened():
    assert dp._clean_details({"missing_skills_filled": 3}) == "no rows removed; filled 3 missing skills"
    text = dp._clean_details({"dropped_missing_title_or_url": 1, "duplicates_removed": 2,
                              "missing_ratings_kept_empty": 4})
    assert text == "removed 1 without title/URL and 2 duplicates; 4 missing ratings left empty"


# -----------------------------------------------------------------------------
# Similar courses: live text search
# -----------------------------------------------------------------------------

@needs_raw
def test_search_courses_partial_case_insensitive(real_model):
    exact = real_model.search_courses("Programming Languages, Part A")
    assert exact.iloc[0]["title"] == "Programming Languages, Part A" and exact.iloc[0]["match"] == "title"
    partial = real_model.search_courses("PROGRAMMING languages")
    assert {"Programming Languages, Part A", "Programming Languages, Part B"} <= set(partial["title"])
    words = real_model.search_courses("part a")                   # every word appears in the title
    assert words.iloc[0]["title"] == "Programming Languages, Part A"
    assert "Cryptography I" in set(real_model.search_courses("crypto")["title"])
    assert len(real_model.search_courses("python", limit=3)) == 3
    assert list(real_model.search_courses("crypto").columns) == ["course_id", "title", "provider", "level", "match"]


@needs_raw
def test_search_courses_fallbacks(real_model):
    typo = real_model.search_courses("cryptgraphy")
    assert typo.iloc[0]["title"] == "Cryptography I" and typo.iloc[0]["match"] == "spelling"
    content = real_model.search_courses("neural networks deep")
    assert not content.empty and set(content["match"]) == {"content"}
    assert real_model.search_courses("qwxyz").empty
    assert real_model.search_courses("   ").empty and real_model.search_courses(None).empty
    # The chosen course feeds straight into the similar-course recommender.
    chosen = real_model.search_courses("part a").iloc[0]["title"]
    assert "Programming Languages, Part B" in set(real_model.recommend_by_course(chosen)["title"])


# -----------------------------------------------------------------------------
# Dual roles: one account can be Consumer and Producer
# -----------------------------------------------------------------------------

def test_one_account_has_both_roles(processed_sample, tmp_path):
    db = tmp_path / "roles.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)
    ok, _ = dp.create_user(db, "sam", "sam@uni.edu", "secret123")          # no role needed
    assert ok
    sam = dp.authenticate_user(db, "sam", "secret123")
    assert sam["role"] == "Consumer"                                        # starts in Consumer mode
    assert dp.count_community(db) == {"members": 1, "producers": 0, "consumers": 0}

    # As a Consumer: bookmark a course.
    course_id = dp.get_resource_id_by_url(db, processed_sample.iloc[0]["url"])
    dp.toggle_bookmark(db, sam["id"], course_id)
    # Switch to Producer and share notes with the SAME account.
    dp.set_user_mode(db, sam["id"], "Producer")
    assert dp.authenticate_user(db, "sam", "secret123")["role"] == "Producer"   # remembered for next login
    ok, _ = dp.add_resource(db, title="My OOP notes", resource_type="Summary", created_by=sam["id"],
                            content="Classes and objects")
    assert ok
    assert dp.count_community(db) == {"members": 1, "producers": 1, "consumers": 1}   # both at once
    assert len(dp.get_user_bookmarks(db, sam["id"])) == 1                   # learning data kept
    assert len(dp.list_resources(db, created_by=sam["id"])) == 1            # contribution recorded
    with pytest.raises(ValueError):
        dp.set_user_mode(db, sam["id"], "Admin")


def test_activity_over_time_is_removed():
    for name in ("timeline_figure", "progress_activity_timeline", "progress_publishing_timeline"):
        assert not hasattr(eda, name), name


def test_plotly_charts_render_cleanly():
    """Regression tests for the profile chart fixes."""
    pytest.importorskip("plotly")
    counts = pd.DataFrame({"type": ["Ratings", "Comments", "Bookmarks"], "count": [7, 0, 2]})
    bars = eda.bar_figure(counts, "type", "count", order=eda.INTERACTION_ORDER)
    assert list(bars.data[0].x) == [7, 0, 2]
    assert bars.layout.xaxis.range[1] > 7                         # room for the "7" label
    assert eda.bar_figure(counts.assign(count=[2, 1, 0]), "type", "count").layout.xaxis.dtick == 1  # no "0,1,1,2"

    # Two published items with the same title are combined instead of crashing.
    dup = pd.DataFrame({"category": ["Notes", "Notes"], "type": ["Ratings", "Ratings"], "count": [1, 2]})
    stacked = eda.stacked_bar_figure(dup, "category")
    assert list(stacked.data[0].y) == ["Notes"] and list(stacked.data[0].x) == [3]



# -----------------------------------------------------------------------------
# History tabs (activity log per mode)
# -----------------------------------------------------------------------------

def test_history_log_per_mode(processed_sample, tmp_path):
    db = tmp_path / "history.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)
    dp.create_user(db, "noor", "noor@uni.edu", "secret123")
    noor = dp.authenticate_user(db, "noor", "secret123")
    course = dp.get_resource_id_by_url(db, processed_sample.iloc[0]["url"])

    # Consumer mode: explore, review and interact.
    dp.log_activity(db, noor["id"], "Consumer", "searched", details="“python” → 5 results")
    dp.log_activity(db, noor["id"], "Consumer", "looked_up_similar", course)
    dp.toggle_bookmark(db, noor["id"], course)
    dp.log_activity(db, noor["id"], "Consumer", "bookmarked", course)
    dp.toggle_bookmark(db, noor["id"], course)
    dp.log_activity(db, noor["id"], "Consumer", "removed_bookmark", course)
    # Producer mode: publish.
    dp.add_resource(db, title="Recursion notes", resource_type="Summary", created_by=noor["id"], content="x")
    new_id = dp.get_latest_resource_id(db, noor["id"])
    dp.log_activity(db, noor["id"], "Producer", "published", new_id, "Summary")

    consumer = dp.get_activity_log(db, noor["id"], "Consumer")
    producer = dp.get_activity_log(db, noor["id"], "Producer")
    assert list(consumer["action"]) == ["removed_bookmark", "bookmarked", "looked_up_similar", "searched"]  # newest first
    assert consumer.iloc[0]["action_label"] == "Removed bookmark"
    assert consumer.iloc[0]["item_title"] == processed_sample.iloc[0]["title"]     # title snapshot
    assert dp.get_user_bookmarks(db, noor["id"]).empty                              # gone from bookmarks...
    assert "removed_bookmark" in set(consumer["action"])                            # ...but kept in history
    assert list(producer["action"]) == ["published"] and producer.iloc[0]["item_title"] == "Recursion notes"
    assert len(dp.get_activity_log(db, noor["id"])) == 5                           # both modes together

    with pytest.raises(ValueError):
        dp.log_activity(db, noor["id"], "Admin", "searched")
    with pytest.raises(ValueError):
        dp.log_activity(db, noor["id"], "Consumer", "deleted_everything")


def test_history_backfills_actions_from_before_the_log(processed_sample, tmp_path):
    db = tmp_path / "old_history.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)
    dp.create_user(db, "omar", "omar@uni.edu", "secret123")
    omar = dp.authenticate_user(db, "omar", "secret123")
    course = dp.get_resource_id_by_url(db, processed_sample.iloc[0]["url"])
    dp.rate_resource(db, omar["id"], course, 4)
    dp.add_comment(db, omar["id"], course, "Helpful")
    dp.add_resource(db, title="Old notes", resource_type="Summary", created_by=omar["id"], content="x")
    with dp.get_connection(db) as conn:                 # simulate a database from before the history log
        conn.execute("DELETE FROM activity_log")
    dp.init_db(db)                                      # next app start copies earlier actions
    consumer = dp.get_activity_log(db, omar["id"], "Consumer")
    assert set(consumer["action"]) == {"rated", "commented"}
    assert "4 / 5" in set(consumer["details"]) and "Helpful" in set(consumer["details"])
    assert list(dp.get_activity_log(db, omar["id"], "Producer")["item_title"]) == ["Old notes"]
    dp.init_db(db)                                      # never duplicated
    assert len(dp.get_activity_log(db, omar["id"])) == 3


# -----------------------------------------------------------------------------
# PDF uploads for summaries (src/document_reader.py)
# -----------------------------------------------------------------------------

from src import document_reader as docs  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024


def make_pdf(pages: list[str], title: str | None = None) -> bytes:
    """Build a small, valid PDF in memory: one line of text per page ("" = blank page)."""
    objects: list[bytes] = []

    def add(body: str) -> int:
        objects.append(body.encode("latin-1"))
        return len(objects)

    font = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    pages_obj_id = len(objects) + 2 * len(pages) + 1           # reserved id for /Pages
    for text in pages:
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET" if text else ""
        content = add(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        page_ids.append(add(f"<< /Type /Page /Parent {pages_obj_id} 0 R /MediaBox [0 0 612 792] "
                            f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {content} 0 R >>"))
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    assert add(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>") == pages_obj_id
    catalog = add(f"<< /Type /Catalog /Pages {pages_obj_id} 0 R >>")
    info = add(f"<< /Title ({title}) >>") if title else None

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    trailer = f"<< /Size {len(objects) + 1} /Root {catalog} 0 R" + (f" /Info {info} 0 R" if info else "") + " >>"
    out += f"trailer\n{trailer}\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def encrypt_pdf(data: bytes, user_password: str) -> bytes:
    import io
    from pypdf import PdfWriter
    writer = PdfWriter(clone_from=io.BytesIO(data))
    writer.encrypt(user_password=user_password, owner_password="owner-secret")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_text_is_extracted():
    pytest.importorskip("pypdf")
    doc = docs.read_upload("Big-O Notes.PDF", make_pdf(["Big-O notation and merge sort"], title="Big-O Cheat Sheet"),
                           MAX_BYTES)
    assert doc.source_type == "pdf" and doc.pages == 1 and doc.pages_with_text == 1
    assert "merge sort" in doc.text and doc.title == "Big-O Cheat Sheet" and doc.warnings == []


def test_pdf_multi_page_skips_pages_without_text():
    pytest.importorskip("pypdf")
    doc = docs.read_upload("notes.pdf", make_pdf(["Recursion basics", "", "Base cases"]), MAX_BYTES)
    assert doc.pages == 3 and doc.pages_with_text == 2
    assert "**Page 1**" in doc.text and "**Page 3**" in doc.text and "Base cases" in doc.text
    assert any("1 of 3 pages had no selectable text" in w for w in doc.warnings)
    assert doc.title is None


def test_pdf_page_limit_is_respected():
    pytest.importorskip("pypdf")
    doc = docs.read_upload("long.pdf", make_pdf([f"Topic {i}" for i in range(5)]), MAX_BYTES, max_pdf_pages=2)
    assert doc.pages_with_text == 2 and "Topic 4" not in doc.text
    assert any("Only the first 2 of 5 pages" in w for w in doc.warnings)


def test_pdf_without_text_is_a_friendly_warning():
    pytest.importorskip("pypdf")
    with pytest.raises(docs.UploadError) as err:
        docs.read_upload("scan.pdf", make_pdf(["", ""]), MAX_BYTES)
    assert err.value.reason == "no_text" and err.value.level == "warning"
    assert "scanned" in str(err.value)


def test_password_protected_pdf_is_rejected_but_owner_only_lock_is_fine():
    pytest.importorskip("pypdf")
    original = make_pdf(["Secret notes"])
    with pytest.raises(docs.UploadError) as err:
        docs.read_upload("locked.pdf", encrypt_pdf(original, user_password="pw123"), MAX_BYTES)
    assert err.value.reason == "encrypted" and "password" in str(err.value)
    opened = docs.read_upload("owner_only.pdf", encrypt_pdf(original, user_password=""), MAX_BYTES)
    assert "Secret notes" in opened.text


@pytest.mark.parametrize("name, data, reason", [
    ("broken.pdf", make_pdf(["Hello"])[:120] + b"\x00garbage" * 40, "corrupted"),
    ("fake.pdf", b"just some text pretending to be a PDF", "not_pdf"),
    ("empty.pdf", b"", "empty_file"),
    ("slides.pptx", b"PK\x03\x04", "unsupported"),
    ("huge.pdf", b"%PDF-1.4" + b"0" * 2048, "too_large"),
])
def test_invalid_uploads_raise_clear_errors(name, data, reason):
    pytest.importorskip("pypdf")
    with pytest.raises(docs.UploadError) as err:
        docs.read_upload(name, data, max_bytes=1024 if reason == "too_large" else MAX_BYTES)
    assert err.value.reason == reason and err.value.level == "error"
    assert str(err.value) and "Traceback" not in str(err.value)


def test_text_uploads_still_work():
    doc = docs.read_upload("notes.md", "﻿# Héllo\n\n\n\nworld".encode("utf-8"), MAX_BYTES)
    assert doc.text == "# Héllo\n\nworld" and doc.source_type == "md"
    with pytest.raises(docs.UploadError) as err:
        docs.read_upload("blank.txt", b"   \n\n ", MAX_BYTES)
    assert err.value.reason == "empty_text" and err.value.level == "warning"
    assert docs.SUPPORTED_EXTENSIONS == ("md", "txt", "pdf")


# -----------------------------------------------------------------------------
# Multi-user / multi-device: everything lives in the database
# -----------------------------------------------------------------------------

def test_two_devices_share_one_database(processed_sample, tmp_path):
    """Device A and device B are separate sessions that only share the database file."""
    db = tmp_path / "shared.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)

    # Device A: register and publish (no state is passed to device B except the database).
    assert dp.create_user(db, "amal", "amal@uni.edu", "secret123")[0]
    amal_on_a = dp.authenticate_user(db, "amal", "secret123")
    dp.set_user_mode(db, amal_on_a["id"], "Producer")
    assert dp.add_resource(db, title="Graph theory notes", resource_type="Summary",
                           created_by=amal_on_a["id"], content="BFS / DFS")[0]

    # Device B: a different member registers and logs in; the same account also logs in here.
    assert dp.create_user(db, "badr", "badr@uni.edu", "secret123")[0]
    badr = dp.authenticate_user(db, "badr", "secret123")
    amal_on_b = dp.authenticate_user(db, "amal", "secret123")
    assert amal_on_b["id"] == amal_on_a["id"] and amal_on_b["role"] == "Producer"   # mode saved in DB

    # B sees A's published note immediately and can interact with it.
    note = dp.list_resources(db, resource_types=["Summary"])
    assert list(note["title"]) == ["Graph theory notes"] and note.iloc[0]["author"] == "amal"
    dp.rate_resource(db, badr["id"], int(note.iloc[0]["id"]), 5)

    # Both devices compute the same, exact counts from the tables.
    assert dp.count_community(db) == {"members": 2, "producers": 1, "consumers": 1}
    assert dp.count_resources_by_type(db)["Summary"] == 1
    # A sees B's rating on A's content.
    received = dp.get_interactions_on_user_content(db, amal_on_a["id"])
    assert list(received["username"]) == ["badr"]


def test_counts_follow_the_tables_exactly(processed_sample, tmp_path):
    db = tmp_path / "counts.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)
    course = dp.get_resource_id_by_url(db, processed_sample.iloc[0]["url"])
    ids = []
    for i in range(4):
        dp.create_user(db, f"user{i}", f"user{i}@uni.edu", "secret123")
        ids.append(dp.authenticate_user(db, f"user{i}", "secret123")["id"])
    dp.add_resource(db, title="A", resource_type="Summary", created_by=ids[0], content="x")
    dp.add_resource(db, title="B", resource_type="Training", created_by=ids[0])        # same producer twice
    dp.add_resource(db, title="C", resource_type="Video", created_by=ids[1], video_url="https://youtu.be/x")
    dp.toggle_bookmark(db, ids[1], course)                                              # producer AND consumer
    dp.add_comment(db, ids[2], course, "hi")
    dp.add_comment(db, ids[2], course, "again")                                         # counted once
    assert dp.count_community(db) == {"members": 4, "producers": 2, "consumers": 2}
    dp.toggle_bookmark(db, ids[1], course)                                              # bookmark removed
    assert dp.count_community(db)["consumers"] == 1


def test_login_is_revalidated_from_the_database(tmp_path):
    db = tmp_path / "revalidate.db"
    dp.init_db(db)
    dp.create_user(db, "huda", "huda@uni.edu", "secret123")
    huda = dp.authenticate_user(db, "huda", "secret123")
    assert dp.get_user(db, huda["id"]) == {"id": huda["id"], "username": "huda", "role": "Consumer"}
    dp.set_user_mode(db, huda["id"], "Producer")                     # changed on another device
    assert dp.get_user(db, huda["id"])["role"] == "Producer"
    with dp.get_connection(db) as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (huda["id"],))
    assert dp.get_user(db, huda["id"]) is None                       # app logs this session out


def test_sqlite_uses_wal_and_survives_concurrent_writers(processed_sample, tmp_path):
    """Many members writing at the same moment must not fail with 'database is locked'."""
    import sqlite3
    import threading
    db = tmp_path / "busy.db"
    dp.init_db(db)
    dp.sync_courses_to_db(processed_sample, db)
    assert sqlite3.connect(db).execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    course = dp.get_resource_id_by_url(db, processed_sample.iloc[0]["url"])
    users = []
    for i in range(8):
        dp.create_user(db, f"writer{i}", f"writer{i}@uni.edu", "secret123")
        users.append(dp.authenticate_user(db, f"writer{i}", "secret123")["id"])
    errors: list[Exception] = []

    def work(uid: int) -> None:
        try:
            for n in range(15):
                dp.add_comment(db, uid, course, f"comment {n}")
                dp.log_activity(db, uid, "Consumer", "commented", course, f"comment {n}")
                dp.count_community(db)
        except Exception as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(u,)) for u in users]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(dp.get_comments(db, course)) == 8 * 15
    assert dp.count_community(db)["consumers"] == 8 