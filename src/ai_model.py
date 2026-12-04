"""
Content-based course recommender for TechBridge.

A ``TfidfVectorizer(stop_words='english')`` is fit on the ``combined_features``
column (title + skills + level) of the CS-only catalog. Recommendations are
ranked by cosine similarity, either against another course
(``recommend_by_course``) or against a free-text skill/topic query
(``recommend_by_skills``). ``evaluate`` reports average similarity, skill
overlap, level consistency, catalog coverage and query keyword hit rate.

Example::

    from src.ai_model import CourseRecommender
    rec = CourseRecommender.from_config()
    rec.recommend_by_skills("python data structures", level_filter="Beginner")
"""

from __future__ import annotations

import difflib
import logging
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_processor import load_config, load_processed_data, normalize_text, setup_logging

logger = logging.getLogger("src.ai_model")

SEARCH_COLUMNS = ["course_id", "title", "provider", "level", "match"]

RESULT_COLUMNS = ["course_id", "title", "provider", "skills", "level", "rating",
                  "num_reviews", "url", "similarity", "match_score"]


class CourseRecommender:
    """TF-IDF + cosine-similarity recommender over the CS course catalog."""

    def __init__(
        self,
        max_features: int = 5000,
        top_n: int = 5,
        ngram_range: tuple[int, int] = (1, 2),
        min_similarity: float = 0.01,
    ) -> None:
        self.top_n = top_n
        self.min_similarity = min_similarity
        self.vectorizer = TfidfVectorizer(
            stop_words="english", max_features=max_features, ngram_range=tuple(ngram_range),
            sublinear_tf=True,
        )
        self.df: Optional[pd.DataFrame] = None
        self.tfidf_matrix = None

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_config(cls, config: dict[str, Any] | None = None) -> "CourseRecommender":
        """Build and fit a recommender from ``config.yaml`` and the processed dataset."""
        config = config or load_config()
        m = config.get("model", {})
        model = cls(
            max_features=m.get("max_features", 5000),
            top_n=m.get("top_n", 5),
            ngram_range=tuple(m.get("ngram_range", (1, 2))),
            min_similarity=m.get("min_similarity", 0.01),
        )
        return model.fit(load_processed_data(config["paths"]["processed_data_path"]))

    def fit(self, df: pd.DataFrame) -> "CourseRecommender":
        """Fit TF-IDF on ``combined_features``.

        Raises:
            ValueError: If the DataFrame is empty or lacks ``combined_features``.
        """
        if df is None or df.empty:
            raise ValueError("Cannot fit the recommender on an empty dataset.")
        if "combined_features" not in df.columns:
            raise ValueError("DataFrame must contain a 'combined_features' column.")
        self.df = df.reset_index(drop=True).copy()
        self.df["combined_features"] = self.df["combined_features"].fillna("").astype(str)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["combined_features"])
        logger.info("Fitted TF-IDF: %d courses x %d terms", *self.tfidf_matrix.shape)
        return self

    def _require_fitted(self) -> None:
        if self.df is None or self.tfidf_matrix is None:
            raise RuntimeError("Recommender is not fitted. Call fit() or from_config() first.")

    @property
    def titles(self) -> list[str]:
        """All course titles, sorted, for dropdowns."""
        self._require_fitted()
        return sorted(self.df["title"].tolist(), key=str.lower)

    # ---------------------------------------------------------------- helpers
    def find_course_index(self, course_title: str) -> Optional[int]:
        """Resolve a title to a row index: exact (case-insensitive) -> substring -> fuzzy match."""
        self._require_fitted()
        query = (course_title or "").strip().lower()
        if not query:
            return None
        lowered = self.df["title"].str.lower()
        exact = np.flatnonzero(lowered.to_numpy() == query)
        if exact.size:
            return int(exact[0])
        partial = np.flatnonzero(lowered.str.contains(query, regex=False).to_numpy())
        if partial.size:
            return int(partial[0])
        close = difflib.get_close_matches(query, lowered.tolist(), n=1, cutoff=0.6)
        return int(lowered.tolist().index(close[0])) if close else None

    def search_courses(self, text: str, limit: int = 5) -> pd.DataFrame:
        """Find catalog courses for free text typed by the user (used by "Similar courses").

        Tries, in order:
          1. ``title``    - case-insensitive partial title match: the whole text, or every word
                            of it, appears in the title (exact > starts-with > contains)
          2. ``spelling`` - titles that are close by spelling (typos)
          3. ``content``  - the closest courses by TF-IDF content similarity

        Returns:
            Up to ``limit`` candidates with a ``match`` column naming the strategy used;
            empty when the text is blank or nothing is related.
        """
        self._require_fitted()
        query = (text or "").strip().lower()
        if not query:
            return pd.DataFrame(columns=SEARCH_COLUMNS)
        lowered = self.df["title"].str.lower().tolist()
        words = [w for w in re.split(r"[^\w+#]+", query) if w]

        def title_rank(title: str) -> int:
            if title == query:
                return 0
            if title.startswith(query):
                return 1
            return 2 if query in title else 3

        hits = [i for i, t in enumerate(lowered)
                if query in t or (words and all(w in t for w in words))]
        if hits:
            hits.sort(key=lambda i: (title_rank(lowered[i]), len(lowered[i]), lowered[i]))
            found, how = self.df.iloc[hits[:limit]], "title"
        else:
            close = difflib.get_close_matches(query, lowered, n=limit, cutoff=0.6)
            if close:
                found, how = self.df.iloc[[lowered.index(c) for c in close]], "spelling"
            else:
                recs = self.recommend_by_skills(text, top_n=limit)
                if recs.empty:
                    return pd.DataFrame(columns=SEARCH_COLUMNS)
                found = self.df.set_index("course_id").loc[recs["course_id"]].reset_index()
                how = "content"
        return found.assign(match=how)[SEARCH_COLUMNS].reset_index(drop=True)

    def _rank(
        self,
        scores: np.ndarray,
        top_n: int,
        exclude_index: Optional[int] = None,
        level_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """Turn a similarity vector into a sorted results DataFrame."""
        candidates = pd.Series(scores, index=self.df.index)
        if exclude_index is not None:
            candidates = candidates.drop(index=exclude_index)
        if level_filter and level_filter.lower() not in ("all", "any"):
            mask = self.df.loc[candidates.index, "level"].str.lower() == level_filter.lower()
            candidates = candidates[mask]
        candidates = candidates[candidates >= self.min_similarity]
        top = candidates.sort_values(ascending=False, kind="stable").head(max(int(top_n), 0))
        if top.empty:
            return pd.DataFrame(columns=RESULT_COLUMNS)
        result = self.df.loc[top.index].copy()
        result["similarity"] = top.values.round(4)
        result["match_score"] = (top.values * 100).round(1)
        return result[RESULT_COLUMNS].reset_index(drop=True)

    # -------------------------------------------------------- recommendations
    def recommend_by_course(self, course_title: str, top_n: Optional[int] = None) -> pd.DataFrame:
        """Courses most similar to ``course_title`` (excluding itself), with Match Score (%).

        Unknown or empty titles return an empty DataFrame instead of raising.
        """
        self._require_fitted()
        idx = self.find_course_index(course_title)
        if idx is None:
            logger.info("Course not found: %r", course_title)
            return pd.DataFrame(columns=RESULT_COLUMNS)
        scores = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).ravel()
        return self._rank(scores, top_n or self.top_n, exclude_index=idx)

    def recommend_by_skills(
        self, query: str, level_filter: Optional[str] = None, top_n: Optional[int] = None
    ) -> pd.DataFrame:
        """Courses matching a free-text skill/topic query, e.g. ``"SQL databases"``.

        Args:
            query: Skills or topics typed by the student.
            level_filter: ``Beginner`` / ``Intermediate`` / ``Advanced`` / ``Mixed``;
                ``None`` or ``"All"`` disables the filter.
            top_n: Number of results (defaults to the configured ``top_n``).

        Returns:
            Ranked results; empty if the query is blank or shares no vocabulary with the catalog.
        """
        self._require_fitted()
        cleaned = normalize_text(query)
        if not cleaned:
            return pd.DataFrame(columns=RESULT_COLUMNS)
        query_vec = self.vectorizer.transform([cleaned])
        if query_vec.nnz == 0:
            logger.info("Query has no known terms: %r", query)
            return pd.DataFrame(columns=RESULT_COLUMNS)
        scores = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
        return self._rank(scores, top_n or self.top_n, level_filter=level_filter)

    # ------------------------------------------------------- query feedback
    def analyze_query(self, query: str) -> dict[str, Any]:
        """Explain how a free-text query relates to the catalog vocabulary (for user feedback).

        Returns:
            ``terms`` - meaningful words in the query (stop words removed),
            ``known`` - words that appear in at least one course,
            ``unknown`` - words that appear in no course (the model ignores them),
            ``suggestions`` - closest catalog word for each unknown word, when one is close
            enough to be a likely typo (e.g. ``"pyhton" -> "python"``).
        """
        self._require_fitted()
        cleaned = normalize_text(query)
        if not cleaned:
            return {"terms": [], "known": [], "unknown": [], "suggestions": {}}
        analyzer = self.vectorizer.build_analyzer()
        terms = list(dict.fromkeys(t for t in analyzer(cleaned) if " " not in t))   # unigrams, in order
        vocabulary = self.vectorizer.vocabulary_
        known = [t for t in terms if t in vocabulary]
        unknown = [t for t in terms if t not in vocabulary]
        words = [w for w in vocabulary if " " not in w]
        suggestions = {}
        for term in unknown:
            close = difflib.get_close_matches(term, words, n=1, cutoff=0.8)
            if close:
                suggestions[term] = close[0]
        return {"terms": terms, "known": known, "unknown": unknown, "suggestions": suggestions}

    # ------------------------------------------------------------- evaluation
    @staticmethod
    def _skill_set(skills: str) -> set[str]:
        return {s.strip().lower() for s in str(skills).split(",") if s.strip()}

    def evaluate(self, queries: Optional[list[str]] = None, top_n: Optional[int] = None) -> dict[str, float]:
        """Offline quality metrics (there are no user-click labels, so these are content proxies).

        * ``avg_similarity`` - mean cosine score of course-to-course recommendations
        * ``avg_skill_overlap`` - mean Jaccard overlap between a course's skill tags and
          each recommended course's tags (courses without tags are skipped)
        * ``level_consistency`` - share of recommendations at the same level as the source
        * ``catalog_coverage`` - share of the catalog that appears in at least one list
        * ``query_avg_similarity`` / ``query_hit_rate`` - for the test queries, mean score and
          the share of results containing at least one query term
        """
        self._require_fitted()
        n = top_n or self.top_n
        sims, overlaps, same_level, recommended = [], [], [], set()
        full = cosine_similarity(self.tfidf_matrix)
        for idx in range(len(self.df)):
            recs = self._rank(full[idx], n, exclude_index=idx)
            if recs.empty:
                continue
            sims.extend(recs["similarity"].tolist())
            src = self.df.iloc[idx]
            src_skills = self._skill_set(src["skills"])
            for r in recs.itertuples(index=False):
                recommended.add(r.course_id)
                same_level.append(r.level == src["level"])
                rec_skills = self._skill_set(r.skills)
                if src_skills and rec_skills:
                    overlaps.append(len(src_skills & rec_skills) / len(src_skills | rec_skills))

        q_sims, hits = [], []
        for q in queries or []:
            recs = self.recommend_by_skills(q, top_n=n)
            terms = set(normalize_text(q).split()) - set(self.vectorizer.get_stop_words() or [])
            q_sims.extend(recs["similarity"].tolist())
            ids = set(recs["course_id"])
            for text in self.df.loc[self.df["course_id"].isin(ids), "combined_features"]:
                hits.append(bool(terms & set(text.split())))

        def mean(values: list) -> float:
            return round(float(np.mean(values)), 4) if values else 0.0

        return {
            "avg_similarity": mean(sims),
            "avg_skill_overlap": mean(overlaps),
            "level_consistency": mean(same_level),
            "catalog_coverage": round(len(recommended) / len(self.df), 4),
            "query_avg_similarity": mean(q_sims),
            "query_hit_rate": mean(hits),
            "n_courses": len(self.df),
            "vocabulary_size": len(self.vectorizer.vocabulary_),
        }


# ---------------------------------------------------------------------------
# Module-level convenience API (matches the function names in the spec)
# ---------------------------------------------------------------------------
_default_model: Optional[CourseRecommender] = None


def get_model(config: dict[str, Any] | None = None) -> CourseRecommender:
    """Lazily build and cache a default recommender from config."""
    global _default_model
    if _default_model is None:
        _default_model = CourseRecommender.from_config(config)
    return _default_model


def recommend_by_course(course_title: str, top_n: int = 5) -> pd.DataFrame:
    """Top ``top_n`` courses similar to ``course_title`` using the default model."""
    return get_model().recommend_by_course(course_title, top_n=top_n)


def recommend_by_skills(query: str, level_filter: Optional[str] = None, top_n: int = 5) -> pd.DataFrame:
    """Top ``top_n`` courses for a skill/topic query using the default model."""
    return get_model().recommend_by_skills(query, level_filter=level_filter, top_n=top_n)


if __name__ == "__main__":
    cfg = load_config()
    setup_logging(cfg.get("logging", {}).get("level", "INFO"))
    model = CourseRecommender.from_config(cfg)
    pd.set_option("display.width", 160)
    for q in cfg["model"].get("evaluation_queries", []):
        print(f"\n>>> {q}")
        print(model.recommend_by_skills(q)[["title", "level", "match_score"]].to_string(index=False))
    print("\nEvaluation:", model.evaluate(cfg["model"].get("evaluation_queries"))) 