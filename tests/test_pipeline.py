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
    kws = CONFIG["cs_filter"]["skill_keywords"]
    for fig in (eda.plot_level_distribution(processed_sample), eda.plot_top_skills(processed_sample, 10, kws),
                eda.plot_rating_distribution(processed_sample), eda.plot_top_providers(processed_sample),
                eda.plot_ratings_and_providers(processed_sample),
                eda.plot_level_distribution(processed_sample.iloc[0:0])):
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
    assert "Personal Development" not in eda.count_skills(processed_sample, kws).index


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
    for by in ("type", "level", "topic"):
        assert eda.progress_content_breakdown(empty, by).empty
    assert eda.progress_activity_timeline(empty).empty
    assert eda.progress_publishing_timeline(dp.list_resources(db, created_by=pro["id"])).empty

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
    assert "Graphs" in set(eda.progress_content_breakdown(inter, "topic")["category"])
    timeline = eda.progress_activity_timeline(inter)
    assert timeline["count"].sum() == 4 and set(timeline["type"]) <= set(eda.INTERACTION_ORDER)

    # Producer charts
    published = eda.progress_published_counts(mine).set_index("type")["count"]
    assert published.to_dict() == {"Summaries": 1, "Videos": 1, "Training directory": 0}
    received = dp.get_interactions_on_user_content(db, pro["id"])
    per_type = eda.progress_engagement_breakdown(received, "type")
    assert per_type["count"].sum() == 3                                       # course bookmark excluded
    assert set(per_type["category"]) == {"Summaries", "Videos"}
    per_item = eda.progress_engagement_breakdown(received, "item")
    assert per_item.groupby("category")["count"].sum().to_dict() == {"Graphs": 2, "Sorting": 1}
    assert eda.progress_publishing_timeline(mine)["count"].sum() == 2

    # Every chart spec is strict JSON (no NaN) and keeps a fixed color per interaction type.
    specs = [eda.bar_spec(eda.progress_interaction_counts(inter), "type", "count"),
             eda.bar_spec(by_level, "category", "count", dark=True),
             eda.stacked_bar_spec(per_type, "category"), eda.stacked_bar_spec(per_item, "category", dark=True),
             eda.timeline_spec(timeline), eda.timeline_spec(eda.progress_publishing_timeline(mine), stacked=False)]
    for spec in specs:
        json.dumps(spec, allow_nan=False)
    assert specs[2]["encoding"]["color"]["scale"]["domain"] == eda.INTERACTION_ORDER
    with pytest.raises(ValueError):
        eda.progress_content_breakdown(inter, "colour") 