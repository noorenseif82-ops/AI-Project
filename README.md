# 🎓 TechBridge — Smart Academic Hub & AI Course Recommender

TechBridge is a centralized academic platform for Computer Science students. It combines a
**role-based academic hub** (study summaries, embedded videos, a training directory, ratings,
comments and bookmarks, stored in SQLite) with an **NLP content-based recommender** that suggests
the 5 most relevant free CS / IT courses for a skill query or a course the student liked.

Built with Python, Streamlit, SQLite, pandas and scikit-learn.

---

## ✨ Features

| Page | What it does |
|---|---|
| **Home** | Overview plus live counts in two panels: *Community* (Producers, Consumers, CS courses) and *Content* (Summaries, Videos, Training directory items). |
| **Smart Resources & AI** | Opens with **Recommendation model quality** (average similarity, skill overlap, catalog coverage, query hit rate) next to catalog facts (providers, average rating). Then **Search by skills / topic** or **Similar courses** → top-N courses with a **Match Score (%)**, difficulty filter, provider, skills, rating, a direct link and a Bookmark button. |
| **Academic Hub** | Summaries, Videos and Training Directory (community trainings + the full CS course catalog). Everyone can browse; logged-in users rate (1–5 ★), comment and bookmark. **Producers** also get **Publish** for Markdown summaries (typed or uploaded `.md`/`.txt`), videos (YouTube/Vimeo/MP4) and trainings. |
| **Profile** | A clear three-part layout: **(1) identity card** (initials avatar, username, role badge, email, join date); **(2) overview numbers** — Consumers: ratings given, comments posted, bookmarks, resources explored; Producers: published items, *Activity on my account*, average rating received, bookmarks; **(3) sections** — *My Progress* (interactive role-specific charts: Consumers see interactions by type, content engaged with by type / difficulty / topic and activity over time; Producers see published items by type, audience engagement per content type or item, and engagement or publishing over time), *Bookmarks* (compact list with Open / Read / Remove) and *My Activity* (table of your ratings and comments). Producers also get *My Content* and *Activity on my account* (who rated, commented on or bookmarked their content). Friendly empty states guide new users. |
| **Auth** | **Register** with email, username and password (plus account type: Producer or Consumer). **Log in** with username and password. Usernames and emails are unique (case-insensitive); passwords are salted and hashed with PBKDF2-SHA256. |

The interface uses Google **Material Symbols** icons (rendered natively by Streamlit with
`:material/<name>:` shortcodes) for a clean, consistent look; this needs Streamlit 1.40 or newer.

---

## 🗂️ Project structure

```
AI-Project/
├── data/
│   ├── raw/courses.csv                # Coursera Free Courses dataset (input)
│   ├── processed/cleaned_courses.csv  # CS-only, cleaned output of the pipeline
│   └── techbridge.db                  # SQLite DB (created automatically)
├── src/
│   ├── __init__.py
│   ├── data_processor.py   # config, cleaning, CS filter, features, export, SQLite layer
│   ├── eda_visualizer.py   # reusable Matplotlib/Seaborn figure functions
│   └── ai_model.py         # TF-IDF + cosine-similarity recommender & evaluation
├── tests/
│   └── test_pipeline.py    # pytest suite (cleaning, filtering, model, EDA, database)
├── app.py                  # Streamlit multi-page application
├── config.yaml             # all paths, filter keywords, model & app settings
├── requirements.txt
└── README.md
```

---

## 🏗️ Architecture

```
 data/raw/courses.csv
        │
        ▼
 ┌──────────────────────── src/data_processor.py ────────────────────────┐
 │ load → rename columns → split "level · type · duration"               │
 │ → parse "(35.5k reviews)" → handle NaN → drop duplicates              │
 │ → normalize text → CS filter → combined_features (title+skills+level) │
 └───────────────┬───────────────────────────────────┬───────────────────┘
                 ▼                                   ▼
 data/processed/cleaned_courses.csv        SQLite: users · resources · interactions
                 │                                   ▲
                 ▼                                   │
 src/ai_model.py (TF-IDF + cosine)          app.py (Streamlit) ◄── src/eda_visualizer.py
```

### Data cleaning

* Columns are renamed through the `columns` map in `config.yaml`
  (`course_by → provider`, `ratings → rating`, …).
* `"Beginner · Course · 1-3 Months"` is split into `level`, `course_type` and `duration`.
* Rows without a title or URL are dropped; duplicates are removed by row, URL, and title + provider.
* Missing skills → empty string, missing price → `Unknown`, missing review count → 0.
  **Missing ratings stay empty on purpose** (shown as "N/A"): inventing a rating would mislead students.
* Text is lowercased and stripped of special characters; `c++`, `c#` and `.net` are protected
  as `cplusplus`, `csharp`, `dotnet` so they survive tokenization. Non-Latin titles are kept.

### Computer Science filter

Coursera's skill tags are noisy — *Indigenous Canada* is tagged "Algorithms" and
"Theoretical Computer Science" — so the **title is the primary signal**. A course is kept when:

1. its title contains a CS keyword (whole-word match, multilingual: *programación*,
   *programmation*, *inteligencia artificial*, …), **or**
2. at least 4 of its skill tags are CS skills **and** they make up ≥ 55 % of its tags.

Both keyword lists and thresholds live in `config.yaml` under `cs_filter`. On the bundled dataset
the filter keeps **93 of 988** courses.

### Recommendation engine

* `TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2), sublinear_tf=True)`
  fitted on `combined_features` (the title is repeated once so it outweighs long tag lists).
* `recommend_by_course(title, top_n=5)` — finds the course (exact → substring → fuzzy match,
  so typos like *"Cryptgraphy I"* work), ranks every other course by cosine similarity.
* `recommend_by_skills(query, level_filter=None, top_n=5)` — vectorizes the free-text query and
  ranks courses, optionally restricted to one level.
* Empty, unknown or out-of-vocabulary input returns an empty result instead of an error.
* `evaluate()` reports content-based quality proxies (there are no user-click labels):

| Metric (bundled data) | Value | Meaning |
|---|---|---|
| Average similarity (top-5) | 0.21 | mean cosine score of course→course recommendations |
| Average skill overlap | 0.28 | Jaccard overlap of skill tags between a course and its recommendations |
| Level consistency | 0.45 | share of recommendations at the same level as the source course |
| Catalog coverage | 0.97 | share of courses that appear in at least one recommendation list |
| Query keyword hit rate | 1.00 | share of results for test queries that contain a query term |

### Database schema

| Table | Key columns |
|---|---|
| `users` | `username` and `email` (both unique, case-insensitive), `password_hash`, `salt`, `role` ∈ {Producer, Consumer}, `created_at` |
| `resources` | `resource_type` ∈ {Course, Summary, Video, Training}, `title`, `content`, `url` (unique), `video_url`, `skills`, `level`, `rating`, `source` ∈ {coursera, user}, `created_by` |
| `interactions` | `user_id`, `resource_id`, `interaction_type` ∈ {rating, comment, bookmark}, `rating` (1–5), `comment` — one rating and one bookmark per user per resource |

Databases created by an earlier version are **migrated automatically** on startup (the
`email` column is added; existing accounts and content are kept). Older accounts without an
email can add one from their Profile page.

Courses are **upserted by URL**, so re-running the pipeline keeps their IDs and all user
ratings/bookmarks. Courses that no longer pass the filter are removed unless someone has
already interacted with them.

---

## 🚀 Setup & run

Requires Python 3.10+.

```bash
cd AI-Project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Build the cleaned CS dataset and the SQLite database
python -m src.data_processor

# 2) (optional) Try the recommender and see evaluation metrics in the terminal
python -m src.ai_model

# 3) Launch the web app
streamlit run app.py
```

The app also runs the pipeline automatically on first launch if `cleaned_courses.csv` is missing.

### Tests

```bash
pytest -v
```

36 tests cover cleaning (NaNs, duplicates, review parsing, level parsing), CS-filter integrity
(only CS rows remain, no nulls in `combined_features`), recommendation shape, ordering, level
filtering, edge cases (empty / unknown / misspelled input), evaluation ranges, EDA figures, and
the SQLite layer (email registration and login, database migration, publishing validation,
ratings, comments, bookmarks, profile activity, My Progress chart data and specs, home counts, sync pruning).

---

## ⚙️ Configuration

Everything is in `config.yaml`; no paths are hardcoded.

| Key | Purpose |
|---|---|
| `paths.raw_data_path` / `processed_data_path` / `db_path` | file locations (relative to `config.yaml`) |
| `columns` | raw → internal column mapping |
| `cs_filter.*` | title/skill keyword lists and skills-only thresholds |
| `model.top_n`, `model.max_features`, `model.ngram_range`, `model.min_similarity` | recommender parameters |
| `model.evaluation_queries` | queries used by `evaluate()` and the Model quality tab |
| `app.*` | page title, roles, resource types, upload size limit, chart sizes |

After changing `cs_filter`, re-run `python -m src.data_processor`, then restart Streamlit
(or use **Clear cache** from its menu).

---

## 🔭 Possible extensions

* Hybrid recommendations that blend TF-IDF similarity with community ratings and bookmarks.
* Sentence-embedding models (e.g. multilingual MiniLM) for better matching of non-English titles.
* Splitting the SQLite layer into its own `src/database.py` module as the hub grows. 