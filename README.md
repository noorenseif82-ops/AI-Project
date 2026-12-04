# 🎓 TechBridge — Smart Academic Hub & AI Course Recommender

TechBridge is a centralized academic platform for Computer Science students. It combines a
**academic hub where every member can both learn and share** (study summaries, embedded videos, a training directory, ratings,
comments and bookmarks, stored in SQLite or a shared PostgreSQL database) with an **NLP content-based recommender** that suggests
the 5 most relevant free CS / IT courses for a skill query or a course the student liked.

Built with Python, Streamlit, SQLite, pandas and scikit-learn.

---

## 🎯 Problem Definition

### Target users
- **Learners** — Computer Science students and early-career people looking for focused CS / AI /
  IT courses without wading through broad, multi-domain course catalogs (*Consumer* accounts:
  search, rate, comment, bookmark and track their progress).
- **Contributors** — students, tutors or teaching assistants who share study summaries, videos and
  training opportunities with the community (*Producer* accounts: publish content and follow its
  engagement).

### Problem
- Finding relevant CS / AI courses on large platforms is time-consuming: search results mix
  unrelated domains, and course tags are noisy or overly broad.
- Learners struggle to narrow options by topic, skill and level, and lack one place that combines
  course discovery, peer study material and personal progress tracking.

### Objectives
- Provide a curated catalog of **93 Computer Science courses** (filtered from 988 free Coursera
  courses) with AI-based recommendations from free-text skill queries or a course the learner liked.
- Make the data workflow transparent: **Load → Validate → Clean → Filter → Transform → Export →
  Summary**, with catalog insights shown in the app.
- Let learners track their progress and let contributors see how their content is used.
- Be honest about what the recommender does well and where keyword matching fails
  (limitations and qualitative error analysis).

### Inputs and outputs
- **Inputs:**
  - Free-text skill / topic queries, a difficulty filter, or a course chosen from the catalog.
  - User interactions: ratings, comments and bookmarks; content published by Producers.
  - The source dataset (*Coursera Free Courses Dataset*, 988 rows x 8 columns) and `config.yaml`.
- **Outputs:**
  - The top-N matching courses, each with a **match score (%)**, provider, level, skills, rating and link.
  - A cleaned, CS-only dataset (`cleaned_courses.csv`, 93 courses), a validation report and a
    pipeline summary (`pipeline_summary.json`).
  - Catalog charts, per-user progress charts (calculated from interactions), model-quality
    metrics, and documented limitations with error examples.

### Why AI fits
- Learners describe what they want in their own words and skill keywords (e.g.
  `"machine learning python"`), not exact course titles.
- Representing each course's **title, skill tags and level** as TF-IDF vectors and ranking by
  cosine similarity gives automatic, consistent relevance scores across the whole catalog — faster
  and more consistent than manual browsing — and also powers "find courses similar to this one".

### Comparison with existing solutions

| Platform | Strengths | Limitations compared with TechBridge |
|---|---|---|
| **Coursera search** | Huge catalog, university / partner branding, enrolment and certificates in one place | Broad multi-domain results and noisy tags; no curated CS subset, no peer study material, no transparency about how results are ranked |
| **Class Central** | Aggregates courses from many providers, strong reviews and catalog breadth | General-purpose aggregator, not a CS-focused recommender with progress tracking and a shared study hub |
| **LinkedIn Learning** | Career-aligned learning paths, professional framing, integrated video | Subscription-based; broad business / soft-skill mix rather than free CS courses matched to a learner's own query |

---

## 📊 Dataset

- **Dataset:** *Coursera Free Courses Dataset* by **yasirabdaali** on Kaggle — 988 rows, 8 columns
  (`url`, `price`, `course_by`, `title`, `skills`, `ratings`, `reviews`, `level, type and duration`).
- **URL:** https://www.kaggle.com/datasets/yasirabdaali/coursera-free-courses-dataset
  > **TODO before submission:** open this link and confirm it is the exact page.
- **License:** **TODO** — copy the license name exactly as shown in the *License* field on the
  Kaggle page.
- **File in this repository:** `data/raw/courses.csv` (renamed from the downloaded `coursera.csv`).
- **Privacy:** the dataset contains only public course information. User accounts created in the app
  are stored in a local database file that is git-ignored, so no personal data is uploaded.

### Dataset limitations
- **Small after filtering:** only 93 of the 988 courses are Computer Science, so niche topics have
  little or no coverage (there is no dedicated JavaScript course; only 2 courses are Advanced).
- **Noisy, incomplete metadata:** skill tags are inconsistent (unrelated courses carry CS tags),
  182 courses have no skills, 42 have no rating and 32 have no price.
- **Static snapshot:** courses, prices and ratings may have changed since the data was collected.
- **No user-relevance labels:** there are no clicks or enrolments to evaluate against, so the model
  is evaluated with offline proxy metrics.

---

## ✨ Features

| Page | What it does |
|---|---|
| **Home** | Overview plus live counts in two panels: *Community* (Members, Producers = members who shared something, Consumers = members who rated, commented or bookmarked, CS courses — one person can count as both) and *Content* (Summaries, Videos, Training directory items). |
| **Smart Resources & AI** | Opens with **Recommendation model quality** (average similarity, skill overlap, catalog coverage, query hit rate) next to catalog facts (providers, average rating). Tabs: **Search by skills / topic** → top-N courses with a **Match Score (%)**, difficulty filter, provider, skills, rating, a direct link and a Bookmark button; **Similar courses** → a live **text search** (any part of a title or a keyword, case-insensitive; falls back to the closest title by spelling, then the closest course by content) followed by the most similar courses; **Catalog insights** → the difficulty-level and top-provider charts (no login needed) and a collapsed *How this catalog was built* section with the pipeline summary and validation report. **Contextual search notices** explain limitations exactly when they affect a search: words that appear in no course (e.g. "javascript"), likely typos with a one-click *Did you mean…?*, no results, weak matches (best match below 25 %), or a difficulty filter that hides results. |
| **Academic Hub** | Summaries, Videos and Training Directory (community trainings + the full CS course catalog). Everyone can browse; logged-in users rate (1–5 ★), comment and bookmark. The **Publish** tab exists **only in Producer mode** (the form re-checks the mode when submitted). Summaries can be typed (Markdown) or uploaded as **PDF**, `.md` or `.txt` (up to 10 MB): PDF text is extracted page by page with `pypdf`, the PDF title fills in an empty title field, and scanned/image-only, password-protected, damaged, empty or unsupported files get a clear message instead of an error. |
| **Profile** | **Shows only the active mode.** Header with initials avatar and both role badges (active one highlighted). **Consumer mode:** *My learning* metrics (ratings, comments, bookmarks, resources explored) and tabs *My Progress* (interactions by type; what I engage with by content type or difficulty), *Bookmarks* and **History**. **Producer mode:** *My publishing* metrics (published items, *Activity on my account*, average rating received) and tabs *My Progress* (published content by type; audience engagement per content type or item), *My Content*, *Activity on my account* and **History**. **History** is a full, searchable log of everything done in that mode — searches, similar-course look-ups, ratings, comments, bookmarks added and removed, publications — with a CSV download; it is stored in the `activity_log` table, and actions from before the log existed are copied in automatically. Charts are interactive **Plotly** figures read straight from the database (nothing cached) and refresh every 15 s (`app.profile_refresh_seconds`). |
| **Auth & roles** | **Register** with email, username and password; **log in** with username and password. Every account can act as a **Consumer** (browsing & learning) and a **Producer** (publishing) — no second account needed. Switch with the *Active mode* control in the sidebar; publishing is only possible in Producer mode. The active mode is kept in `st.session_state`, recolours the interface instantly and is remembered for the next login. Usernames and emails are unique (case-insensitive); passwords are salted and hashed with PBKDF2-SHA256. |

The interface uses Google **Material Symbols** icons (rendered natively by Streamlit with
`:material/<name>:` shortcodes) for a clean, consistent look; this needs Streamlit 1.40 or newer.

---

## 🗂️ Project structure

```
AI-Project/
├── data/
│   ├── raw/courses.csv                # Coursera Free Courses dataset (input)
│   ├── processed/cleaned_courses.csv  # CS-only, cleaned output of the pipeline
│   ├── processed/pipeline_summary.json # Summary step: row counts per stage + validation report
│   └── techbridge.db                  # SQLite DB (created automatically)
├── src/
│   ├── __init__.py
│   ├── data_processor.py   # config, cleaning, CS filter, features, export, SQLite layer
│   ├── document_reader.py  # reads uploaded summaries: PDF (pypdf), .md, .txt + friendly errors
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
 │ Load → Validate → Clean → Filter (CS only) → Transform → Export       │
 │ → Summary (row counts per stage → pipeline_summary.json)              │
 └───────────────┬───────────────────────────────────┬───────────────────┘
                 ▼                                   ▼
 data/processed/cleaned_courses.csv        SQLite / PostgreSQL: users · resources · interactions
                 │                                   ▲
                 ▼                                   │
 src/ai_model.py (TF-IDF + cosine)          app.py (Streamlit) ◄── src/eda_visualizer.py
```

### Data processing workflow

`process_dataset()` runs every step in order; `run_pipeline()` adds the database sync.

| Step | Function | What it does (bundled data) |
|---|---|---|
| 1. Load | `load_raw_data` | Reads `courses.csv` — 988 rows × 8 columns |
| 2. Validate | `validate_data` | Structured report of checks: non-empty file, required columns, config values, rating range (0–5), title/URL present, duplicates, level values, missing values. **fail** stops the pipeline with a clear message; **warn** items are fixed by cleaning. Bundled data: 8 passed, 0 warnings |
| 3. Clean | `clean_data` | Missing values, duplicates, text normalisation (details below). Bundled data: 0 rows dropped, 182 missing skills and 32 prices filled, 42 missing ratings kept empty |
| 4. Filter | `filter_cs_courses` | Keeps Computer Science / IT courses: 988 → 93 |
| 5. Transform | `build_combined_features` | Adds `combined_features` (title ×2 + skills + level) for TF-IDF |
| 6. Export | `export_processed` | Writes `data/processed/cleaned_courses.csv` |
| 7. Summary | `summarize_pipeline` | Row counts and changes per stage, validation report and dataset profile → `data/processed/pipeline_summary.json`, printed in the terminal and shown in the app (Smart Resources → Catalog insights → *How this catalog was built*) |

Explore / Visualize: `src/eda_visualizer.py` produces the catalog charts (courses by difficulty
level and top providers, Matplotlib/Seaborn), shown in Smart Resources → **Catalog insights**, and
the interactive Plotly charts of the Profile's *My Progress* tab.

### Look and feel

A calm, academic palette (`.streamlit/config.toml`): off-white background `#F8FAFC`, soft-mist
sidebar `#EFF4F8`, charcoal text `#1E293B`. `app.py` injects CSS for cards, tabs, buttons, metrics
and role badges (subtle borders, soft shadows, rounded corners), and switches the accent colour
with the active mode: **Consumer = slate blue `#3B6E8C`**, **Producer = deep green `#2D6A4F`**.
Chart colours for interaction types are fixed everywhere (ratings `#2E6E9E`, comments `#C27A2C`,
bookmarks `#2F8F6F`) and were checked for colour-blind separation.

### Logging

`setup_logging()` (called at the start of `app.py` and by `python -m src.data_processor`) prints
timestamped messages from the app (`techbridge.app`) and every `src/` module, e.g.

```
2026-12-03 19:22:33 | INFO     | techbridge.app | Recommendation model ready: 93 courses, 1494 TF-IDF terms
2026-12-03 19:22:33 | INFO     | src.data_processor | Validation passed ({'pass': 8, 'warn': 0, 'fail': 0})
```

The level is set in `config.yaml` (`logging.level`). Passwords and emails are never logged.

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
| `users` | `username` and `email` (both unique, case-insensitive), `password_hash`, `salt`, `role` = last active mode ∈ {Consumer, Producer} (every account can use both), `created_at` |
| `resources` | `resource_type` ∈ {Course, Summary, Video, Training}, `title`, `content`, `url` (unique), `video_url`, `skills`, `level`, `rating`, `source` ∈ {coursera, user}, `created_by` |
| `interactions` | `user_id`, `resource_id`, `interaction_type` ∈ {rating, comment, bookmark}, `rating` (1–5), `comment` — one rating and one bookmark per user per resource |
| `activity_log` | `user_id`, `mode` ∈ {Consumer, Producer}, `action` (searched, looked_up_similar, rated, commented, bookmarked, removed_bookmark, published), `resource_id`, `item_title` / `item_type` (snapshot), `details`, `created_at` — the per-mode History |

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

### Example inputs and expected behaviour

Results from the current model (top result and match score). Try them in Smart Resources & AI.

| Input | Expected behaviour |
|---|---|
| `python machine learning` | Machine-learning courses first, e.g. *Introduction to Embedded Machine Learning* (~43%), then *Introduction to Machine Learning on AWS* |
| `cybersecurity` | *Cybersecurity for Everyone* first (~34%) |
| Similar courses → *Programming Languages, Part A* | *Programming Languages, Part B* (~67%) and *Part C* (~59%) at the top |
| `python` with Difficulty = Beginner | Only Beginner-level courses are returned |
| `web development javascript` | **Known error:** *Develop a Company Website with Wix* first (~38%). The catalog has no JavaScript course, so the shared tag "Web Development" decides — see Limitations |
| `data structures algorithms` | **Weak result:** data-processing courses (~22%) rank first instead of algorithms courses, because "data" is matched more strongly than the intent |
| Empty search box | No search runs; the app shows "Type a skill or topic above, or try one of the examples." |
| Gibberish or unknown words (e.g. `qwxyz`, `quantum underwater basket weaving`) | No results; the app shows "No courses match … Try different or broader terms." |
| Unknown or misspelled course title (e.g. `Cryptgraphy I`) | Fuzzy matching still finds *Cryptography I*; a title with no close match returns no results |
| Wrong password, invalid email, mismatched passwords, empty title on Publish | A clear error message; nothing is saved |

### Tests

```bash
pytest -v
```

72 tests cover cleaning (NaNs, duplicates, review parsing, level parsing), CS-filter integrity
(only CS rows remain, no nulls in `combined_features`), recommendation shape, ordering, level
filtering, edge cases (empty / unknown / misspelled input), evaluation ranges, EDA figures, and
the SQLite layer (email registration and login, database migration, publishing validation,
ratings, comments, bookmarks, profile activity, My Progress chart data and specs, home counts, sync pruning),
the Validate step (passes on real data, flags bad ratings / duplicates / unknown levels, blocks on empty
files, missing columns and invalid config), the Summary step (stage counts, JSON export), logging,
catalog chart rendering, the live error-analysis examples, the similar-course text search,
dual roles (one account as Consumer and Producer) the Plotly profile charts and their rendering fixes (skipped if Plotly is missing), and the per-mode History
log (logging, ordering, mode separation, backfill of earlier actions), and PDF uploads (text extraction,
multi-page and page limits, scanned/empty PDFs, password-protected, damaged, fake, empty, oversized and
unsupported files), and multi-user behaviour (two devices sharing one database, exact counts, login
revalidation, WAL and 8 concurrent writers).

---

## ⚠️ Limitations & error analysis

In the app, learners see only the part that helps them, at the moment it matters: a short notice under
the search results when a query contains words the catalog does not know, likely typos, returns nothing,
or only weak matches. The full list below is documentation for the report and reviewers.

**Limitations**
* **Lexical matching, not meaning:** TF-IDF compares words, not intent; synonyms and generic words mislead it.
* **Small catalog:** 93 CS courses (from 988 free Coursera courses); no dedicated JavaScript course; only 2 Advanced courses.
* **Noisy Coursera tags:** unrelated courses carry CS tags; 182 raw courses have no skills at all.
* **No real user feedback:** quality is measured with offline proxies (similarity, skill overlap, coverage), not clicks or enrolments; Hub ratings are not yet used by the model.
* **Language coverage:** no cross-language matching; English stop words and vocabulary dominate.

**Qualitative error analysis** (cases defined in `config.yaml` → `model.error_analysis_cases`, verified by tests)

| Query | Intended | What the model returns | Why |
|---|---|---|---|
| `web development javascript` | JavaScript programming | "Develop a Company Website with Wix" (no-code builder) first | Shares the tag "Web Development"; "javascript" is not in the catalog |
| `python for absolute beginners` | General intro to Python | "Bioinformatics for Beginners" first | The generic word "beginners" outweighs "python" |
| `neural nets` | Neural networks / deep learning | Weak matches, not a deep-learning course | "nets" is not in the vocabulary (no synonyms) |
| `ethical hacking` | Cybersecurity courses | No results | Neither word appears in titles or tags |
| `aprendizaje automático` | Machine learning (Spanish) | No results | No cross-language matching |
| `data structures algorithms` | Algorithms & data-structures courses | Data-processing courses first (~22%) | The common word "data" dominates; intent is lost |

---

## 👥 Data, multi-user and multi-device

* **Everything lives in the database:** accounts and password hashes, published resources, ratings,
  comments, bookmarks, history, and every count shown in the app. Counts are computed with SQL
  (`COUNT(DISTINCT …)`) on each page load and are never cached or hardcoded.
* **`st.session_state` only remembers which account is logged in on this browser tab** and screen
  settings (active mode, page, search text). The account is re-read from the database on every run,
  so a change made on another device is picked up and a deleted account is logged out.
* **Publishing commits immediately.** Home counts and Profile charts refresh automatically every
  15 s; the Academic Hub has a *Refresh* button.
* **SQLite is tuned for several users at once:** write-ahead logging (WAL) lets people browse while
  someone publishes, and writers wait up to 30 s instead of failing with "database is locked"
  (tested with 8 simultaneous writers).

**Important — one database per server.** Everyone who opens the *same running app* (its Local or
Network URL) shares one database. Two computers that each run `streamlit run app.py` have **two
separate databases** that never sync. For shared data across computers, either run the app on one
computer and let others open its **Network URL** (same Wi-Fi), or deploy online with a shared
PostgreSQL database (`DATABASE_URL`, next section). The database in use is written to the terminal log
when the app starts (e.g. `Database ready: Local SQLite file (techbridge.db)`).

---

## 🌐 Deploy online (shared data for everyone)

Locally the app stores data in `data/techbridge.db` (SQLite), so every laptop has its own users and
content. For a hosted version that everyone shares, the app switches to **PostgreSQL** automatically
whenever a `DATABASE_URL` setting exists. No code changes are needed.

| Piece | Service (free tier) | Role |
|---|---|---|
| App hosting | [Streamlit Community Cloud](https://share.streamlit.io) | Runs `app.py` from your GitHub repo |
| Database | [Neon](https://neon.tech) (serverless PostgreSQL) | Stores users, content, ratings, comments, bookmarks |

1. **Neon** → create a project → copy the connection string
   (`postgresql://USER:PASSWORD@HOST/neondb?sslmode=require`).
2. **GitHub** → push the project (the `.gitignore` keeps `.venv`, caches, the local database and
   `secrets.toml` out of the repo).
3. **Streamlit Community Cloud** → *Create app* → choose the repo, branch `main`, main file `app.py`
   → *Advanced settings* → Python 3.12 and, under **Secrets**:
   ```toml
   DATABASE_URL = "postgresql://USER:PASSWORD@HOST/neondb?sslmode=require"
   ```
   → **Deploy**. On first start the app creates the tables and loads the 93 courses.

The terminal log shows which database is in use when the app starts ("Shared PostgreSQL database" or "Local SQLite file").

**Use the shared database from a laptop too:** copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml`, paste the same `DATABASE_URL`, and restart Streamlit.

**Never commit the connection string** — it contains the database password.

---

## ⚙️ Configuration

Everything is in `config.yaml`; no paths are hardcoded.

| Key | Purpose |
|---|---|
| `paths.raw_data_path` / `processed_data_path` / `db_path` | file locations (relative to `config.yaml`); `db_path` is the local SQLite file used when no `DATABASE_URL` is set |
| `columns` | raw → internal column mapping |
| `cs_filter.*` | title/skill keyword lists and skills-only thresholds |
| `model.top_n`, `model.max_features`, `model.ngram_range`, `model.min_similarity` | recommender parameters |
| `model.evaluation_queries` | queries used by `evaluate()` and the Model quality tab |
| `app.*` | page title, resource types, upload size limit (`max_upload_mb`), PDF page limit (`max_pdf_pages`), providers chart size, profile refresh interval |

After changing `cs_filter`, re-run `python -m src.data_processor`, then restart Streamlit
(or use **Clear cache** from its menu).

---

## 🔭 Possible extensions

* Hybrid recommendations that blend TF-IDF similarity with community ratings and bookmarks.
* Sentence-embedding models (e.g. multilingual MiniLM) for better matching of non-English titles.
* Splitting the SQLite layer into its own `src/database.py` module as the hub grows. 