"""Loading and cleaning for the Reddit Mental Health Dataset (RMHD).

Dataset: Rani, Ahmed & Subramani (2024), Applied Sciences 14(4):1547.
Kaggle: entenam/reddit-mental-health-dataset (CC0).

Privacy rules applied by every loader in this module:
  * The ``author`` column is never loaded from raw files, and is dropped
    defensively if it ever appears.
  * Posts whose text was removed or deleted are discarded.
  * Nothing here prints or logs post text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SUBREDDITS = ("Anxiety", "depression", "lonely", "mentalhealth", "SuicideWatch")

# Canonical root-cause labels of the labelled subset (lower-case key -> display name).
ROOT_CAUSES = {
    "drug and alcohol": "Drug and Alcohol",
    "early life": "Early Life",
    "personality": "Personality",
    "trauma and stress": "Trauma and Stress",
}

IDENTIFIER_COLUMNS = ("author",)
DELETED_MARKERS = frozenset({"[removed]", "[deleted]", "[deleted by user]"})

# Columns we read from raw monthly files: author is deliberately absent.
RAW_COLUMNS = ["created_utc", "score", "selftext", "subreddit", "title"]

_WHITESPACE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Cleaning functions (pure: DataFrame in, new DataFrame out)
# --------------------------------------------------------------------------- #
def drop_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove user identifiers (author) and pandas index artefacts."""
    to_drop = [
        c
        for c in df.columns
        if str(c).strip().lower() in IDENTIFIER_COLUMNS or str(c).startswith("Unnamed:")
    ]
    return df.drop(columns=to_drop)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace (incl. newlines) to single spaces and strip."""
    return _WHITESPACE.sub(" ", text).strip()


def _is_deleted(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower().isin(DELETED_MARKERS)


def combine_title_selftext(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``text`` column: title and selftext joined, whitespace-normalised.

    Removed/deleted markers are treated as empty so they never leak into text.
    """
    out = df.copy()
    title = out["title"].fillna("").astype(str).mask(_is_deleted(out["title"]), "")
    body = out["selftext"].fillna("").astype(str).mask(_is_deleted(out["selftext"]), "")
    out["text"] = (title + " " + body).map(normalize_whitespace)
    return out


def remove_empty_or_deleted(df: pd.DataFrame) -> pd.DataFrame:
    """Drop posts whose title or body was removed/deleted, or whose text is empty.

    A deleted body means the author or a moderator withdrew the post, so we do
    not keep the remaining title either.
    """
    deleted = _is_deleted(df["selftext"]) | _is_deleted(df["title"])
    empty = df["text"].fillna("").str.len() == 0
    return df.loc[~(deleted | empty)].copy()


def drop_duplicate_posts(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate texts (case-insensitive), keeping the first."""
    key = df["text"].str.lower()
    return df.loc[~key.duplicated()].copy()


def clean_posts(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline: identifiers -> text -> empty/deleted -> duplicates."""
    df = drop_identifiers(df)
    df = combine_title_selftext(df)
    df = remove_empty_or_deleted(df)
    df = drop_duplicate_posts(df)
    return df.reset_index(drop=True)


def normalize_category(value: object) -> str | None:
    """Tidy a free-text category: strip, collapse spaces, sentence case.

    Acronyms written in capitals (e.g. 'DV') are kept as they are.
    """
    if pd.isna(value):
        return None
    text = normalize_whitespace(str(value))
    if not text:
        return None
    if text.isupper():
        return text
    return text[0].upper() + text[1:].lower()


def normalize_label(label: object) -> str | None:
    """Map spelling/case variants (e.g. 'drug and alcohol ') to a canonical label."""
    tidy = normalize_category(label)
    if tidy is None:
        return None
    return ROOT_CAUSES.get(tidy.lower(), tidy)


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_labelled(root: str | Path = DATA_DIR) -> pd.DataFrame:
    """Load the ~800 labelled posts (root-cause labels) as a clean DataFrame.

    Searches ``root`` recursively for a ``Labelled Data`` folder (as downloaded
    from Kaggle). Returns columns: text, label, subcategory, subreddit, score.
    """
    files = sorted(p for p in Path(root).rglob("*.csv") if "labelled data" in str(p.parent).lower())
    if not files:
        raise FileNotFoundError(
            f"No 'Labelled Data' CSVs under {root}. Run: python scripts/download_data.py"
        )

    frames = []
    for path in files:
        df = pd.read_csv(path)
        df = df.rename(columns=lambda c: str(c).strip())
        df = df.rename(columns={"Label": "label", "CAT 1": "subcategory", "CAT1": "subcategory"})
        frames.append(drop_identifiers(df))
    df = pd.concat(frames, ignore_index=True)

    df = df.dropna(how="all", subset=["title", "selftext", "label"])
    df["label"] = df["label"].map(normalize_label)
    if "subcategory" in df:
        df["subcategory"] = df["subcategory"].map(normalize_category)
    df = df.dropna(subset=["label"])
    df = clean_posts(df)

    keep = [c for c in ("text", "label", "subcategory", "subreddit", "score") if c in df]
    return df[keep]


def find_raw_files(root: str | Path, year: int | str) -> list[Path]:
    """Return raw monthly CSVs for ``year`` (any folder named e.g. '2021').

    Works with both the Kaggle layout (``raw data/2021/Jan/...``) and flat
    copies (``2021/Jan 21/...``). Labelled files are excluded.
    """
    year = str(year)
    return sorted(
        p
        for p in Path(root).rglob("*.csv")
        if year in p.parts and "labelled data" not in str(p).lower()
    )


def _read_raw(path: Path) -> pd.DataFrame:
    # usecols guarantees the author column is never loaded into memory.
    return pd.read_csv(path, usecols=lambda c: c in RAW_COLUMNS, low_memory=False)


def load_raw_sample(
    year: int | str = 2021,
    n_per_subreddit: int = 2000,
    root: str | Path = DATA_DIR,
    subreddits: Iterable[str] = SUBREDDITS,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load one year of raw posts and return a sample balanced across subreddits.

    Cleaning happens before sampling, so every returned post is non-empty,
    non-deleted and unique. If a subreddit has fewer than ``n_per_subreddit``
    clean posts, all of them are returned.
    """
    files = find_raw_files(root, year)
    if not files:
        raise FileNotFoundError(f"No raw CSVs for year {year} under {root}.")

    subreddits = list(subreddits)
    df = pd.concat((_read_raw(p) for p in files), ignore_index=True)
    # Malformed rows in the source CSVs put text in the subreddit field; keep only known ones.
    df = df[df["subreddit"].isin(subreddits)]
    df = clean_posts(df)

    parts = [
        group.sample(n=min(n_per_subreddit, len(group)), random_state=random_state)
        for _, group in df.groupby("subreddit")
    ]
    sample = pd.concat(parts).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return sample[["text", "subreddit", "score", "created_utc"]]
