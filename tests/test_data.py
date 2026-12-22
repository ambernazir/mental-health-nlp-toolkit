"""Tests for mhnlp.data cleaning functions.

All example text below is invented for testing. No real posts are used.
"""

import pandas as pd
import pytest

from mhnlp import data


@pytest.fixture
def toy_posts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3, 4, 5],
            "author": ["user_a", "user_b", "user_c", "user_d", "user_e", "user_f"],
            "title": ["Hello  world", "Title only", "Gone", "Hello world", "", "Mod removed"],
            "selftext": [
                "Example body\ntext.",
                None,
                "[deleted]",
                "Example body text.",
                "   ",
                "[removed]",
            ],
            "subreddit": ["Anxiety", "lonely", "depression", "Anxiety", "lonely", "Anxiety"],
        }
    )


def test_drop_identifiers_removes_author_and_index(toy_posts):
    out = data.drop_identifiers(toy_posts)
    assert "author" not in out.columns
    assert "Unnamed: 0" not in out.columns
    assert "title" in out.columns


def test_drop_identifiers_is_case_insensitive():
    df = pd.DataFrame({"Author ": ["x"], "title": ["t"]})
    assert list(data.drop_identifiers(df).columns) == ["title"]


def test_combine_title_selftext_joins_and_normalizes_whitespace(toy_posts):
    out = data.combine_title_selftext(toy_posts)
    assert out.loc[0, "text"] == "Hello world Example body text."
    assert out.loc[1, "text"] == "Title only"  # missing body handled


def test_combine_never_includes_deleted_markers(toy_posts):
    out = data.combine_title_selftext(toy_posts)
    assert not out["text"].str.contains(r"\[(?:removed|deleted)\]").any()


def test_remove_empty_or_deleted(toy_posts):
    out = data.remove_empty_or_deleted(data.combine_title_selftext(toy_posts))
    assert set(out["title"]) == {"Hello  world", "Title only", "Hello world"}


def test_drop_duplicate_posts_case_insensitive():
    df = pd.DataFrame({"text": ["Same words", "same WORDS", "Different"]})
    assert data.drop_duplicate_posts(df)["text"].tolist() == ["Same words", "Different"]


def test_clean_posts_full_pipeline(toy_posts):
    out = data.clean_posts(toy_posts)
    assert "author" not in out.columns
    assert out["text"].tolist() == ["Hello world Example body text.", "Title only"]
    assert out.index.tolist() == [0, 1]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("drug and alcohol", "Drug and Alcohol"),
        ("Trauma and Stress ", "Trauma and Stress"),
        ("early  Life", "Early Life"),
        ("PERSONALITY", "Personality"),
        (None, None),
    ],
)
def test_normalize_label(raw, expected):
    assert data.normalize_label(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("work stress", "Work stress"), ("Work Stress", "Work stress"), ("DV", "DV"), ("", None)],
)
def test_normalize_category(raw, expected):
    assert data.normalize_category(raw) == expected


def _write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_load_labelled_from_kaggle_layout(tmp_path):
    folder = tmp_path / "Original Reddit Data" / "Labelled Data"
    _write_csv(
        folder / "LD A.csv",
        pd.DataFrame(
            {
                "score": [1, None],
                "selftext": ["Made-up body one.", None],
                "subreddit": ["Anxiety", None],
                "title": ["Made-up title", None],
                "Label": ["drug and alcohol", None],  # second row fully empty
            }
        ),
    )
    _write_csv(
        folder / "LD B.csv",
        pd.DataFrame(
            {
                "score": [1],
                "selftext": ["Made-up body two."],
                "subreddit": ["lonely"],
                "title": ["Another title"],
                "Label": ["Trauma and Stress "],
                "CAT 1": ["work stress"],
            }
        ),
    )
    out = data.load_labelled(tmp_path)
    assert len(out) == 2
    assert set(out["label"]) == {"Drug and Alcohol", "Trauma and Stress"}
    assert "author" not in out.columns


def test_load_raw_sample_is_balanced_and_never_loads_author(tmp_path):
    rows = []
    for sub in ["Anxiety", "lonely", "depression"]:
        for i in range(5):
            rows.append(
                {
                    "Unnamed: 0": i,
                    "author": f"someone_{sub}_{i}",
                    "created_utc": 1_600_000_000 + i,
                    "score": 1,
                    "selftext": f"Invented body {sub} {i}",
                    "subreddit": sub,
                    "title": "t",
                    "timestamp": "2021-01-01",
                }
            )
    rows.append({**rows[0], "subreddit": "not a real subreddit"})  # malformed row
    _write_csv(tmp_path / "2021" / "Jan 21" / "toy.csv", pd.DataFrame(rows))
    _write_csv(tmp_path / "2020" / "Jan 20" / "other.csv", pd.DataFrame(rows))  # other year

    out = data.load_raw_sample(
        year=2021, n_per_subreddit=3, root=tmp_path, subreddits=["Anxiety", "lonely", "depression"]
    )
    assert out["subreddit"].value_counts().to_dict() == {"Anxiety": 3, "lonely": 3, "depression": 3}
    assert "author" not in out.columns


def test_loaders_raise_helpful_error_when_data_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_labelled(tmp_path)
    with pytest.raises(FileNotFoundError):
        data.load_raw_sample(root=tmp_path)
