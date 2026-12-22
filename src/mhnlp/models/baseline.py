"""TF-IDF + logistic regression baseline."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_tfidf_logreg(config: dict) -> Pipeline:
    """Build the baseline pipeline from a config dict (see configs/baseline.toml)."""
    tfidf = dict(config.get("tfidf", {}))
    if "ngram_range" in tfidf:
        tfidf["ngram_range"] = tuple(tfidf["ngram_range"])
    logreg = config.get("logreg", {})
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True, **tfidf)),
            ("clf", LogisticRegression(random_state=config.get("seed", 42), **logreg)),
        ]
    )
