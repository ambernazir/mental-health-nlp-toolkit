# mental-health-nlp-toolkit

![CI](https://github.com/ambernazir/mental-health-nlp-toolkit/actions/workflows/ci.yml/badge.svg)

> ⚠️ **This is a research and portfolio project. It is not a diagnostic tool.**
> See [Limitations & ethics](#limitations--ethics).

## Overview

A reproducible Python toolkit for NLP research on mental-health-related text:
data loading, preprocessing, baseline and neural classifiers, and evaluation.

_Status: Phase 1. Data pipeline, exploratory analysis and a TF-IDF baseline are done; neural models come next._

## Motivation

People often describe what they're going through in their own words on online forums, long before or instead of seeking clinical help. Natural language processing can help researchers study these accounts at scale: which life circumstances people link to their distress, and how those themes change over time, for example across the COVID-19 pandemic. Doing this responsibly needs careful methods. Labelled data is scarce, labels are subjective, and models easily pick up shortcuts instead of meaning. This project treats mental-health text as a research problem to understand, not a tool for judging individuals.

Research questions

1. Root-cause classification: How well can the root cause a person describes (drugs and alcohol, early life, personality, or trauma and stress) be identified from a post, given only ~800 labelled examples?
2. Learning from unlabelled data: Can ~1.5 million unlabelled posts improve over a TF-IDF baseline, through pre-trained or domain-adapted language models?
3. Shortcuts and confounds: Do models learn the content of a post, or proxies such as which subreddit it came from?
4. Robustness over time: Does performance hold across 2020–2022, as topics and language shift during the pandemic?
5. Interpretability and errors: Where do models fail, and do the errors reflect genuinely overlapping causes (for example, trauma rooted in early life)?

## Dataset

**Reddit Mental Health Dataset (RMHD)**: posts from five subreddits (r/Anxiety, r/depression, r/lonely, r/mentalhealth, r/SuicideWatch) collected during the COVID-19 pandemic, plus a manually annotated subset.

| Part | Size | Used for |
|------|------|----------|
| Raw posts (monthly CSVs, by year) | ~1.5 M posts | EDA; later, unlabelled pre-training / transfer |
| Labelled data | 800 posts (798 after de-duplication) | Root-cause classification: *Drug and Alcohol*, *Early Life*, *Personality*, *Trauma and Stress* (with sub-categories) |

- **Source:** [Kaggle: entenam/reddit-mental-health-dataset](https://www.kaggle.com/datasets/entenam/reddit-mental-health-dataset)
- **Licence:** [CC0 1.0 (public domain)](https://creativecommons.org/publicdomain/zero/1.0/)
- **Citation:** Rani, S., Ahmed, K., & Subramani, S. (2024). From Posts to Knowledge: Annotating a
  Pandemic-Era Reddit Dataset to Navigate Mental Health Narratives. *Applied Sciences*, 14(4), 1547.
  https://doi.org/10.3390/app14041547

<details>
<summary>BibTeX</summary>

```bibtex
@article{rani2024posts,
  title   = {From Posts to Knowledge: Annotating a Pandemic-Era Reddit Dataset to Navigate Mental Health Narratives},
  author  = {Rani, Saima and Ahmed, Khandakar and Subramani, Sudha},
  journal = {Applied Sciences},
  volume  = {14},
  number  = {4},
  pages   = {1547},
  year    = {2024},
  doi     = {10.3390/app14041547}
}
```
</details>

### Privacy and ethics of the data

- **Usernames are removed at load time.** The `author` column is never read from the raw files
  (`usecols` in `mhnlp.data`) and is dropped defensively from any table.
- **No verbatim posts** appear in this repository: not in code, tests, notebooks or results.
  Tests use invented text; notebooks show charts and aggregate counts only.
- Posts that were **removed or deleted** on Reddit are discarded, respecting the author's or
  moderators' decision. Exact duplicates are dropped.
- Data files are **git-ignored** and never committed. Although CC0 allows redistribution, the
  posts are personal and sensitive, so this project links to the source instead of copying it.

### How to download the data

1. **Create a Kaggle API token.** Sign in at kaggle.com, go to *Settings → API → Create New Token*.
   Your browser downloads `kaggle.json`.
2. **Move it to your home directory, outside the project**, and make it private:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```
   (Newer Kaggle accounts may show a single token instead. Save it to `~/.kaggle/access_token`
   or set `export KAGGLE_API_TOKEN=...`.) Never put the token inside the project folder.
   `.gitignore` blocks `kaggle.json` and `access_token` as a safety net anyway.
3. **Download:**
   ```bash
   pip install -e ".[data]"
   python scripts/download_data.py          # labelled subset only (~1 MB)
   python scripts/download_data.py --all    # full dataset (large)
   ```
   Files go to `data/rmhd/`.

## Methods

**Preprocessing** (`src/mhnlp/data.py`): drop usernames → combine title and body → normalise
whitespace → remove empty, removed or deleted posts → drop duplicates → normalise label spellings
(for example, `drug and alcohol` and `Drug and Alcohol` become one label).

**Baseline** (`scripts/train_baseline.py`, config in `configs/baseline.toml`):

- TF-IDF on word uni- and bigrams (sublinear term frequency, `min_df=2`), then multinomial
  logistic regression with balanced class weights.
- **Evaluation:** stratified 5-fold cross-validation (seed 42). The model is refit inside each fold,
  so no test text influences the vocabulary. Reported: macro-F1 (mean ± std over folds) and per-class F1.
- The subreddit is **not** used as a feature, because it correlates with the label
  (see `notebooks/01_eda.ipynb`).

## Results

Root-cause classification on the labelled subset (n = 798, 4 classes, stratified 5-fold CV):

| Model | Macro-F1 (mean ± std) | Drug & Alcohol | Early Life | Personality | Trauma & Stress |
|-------|-----------------------|----------------|------------|-------------|-----------------|
| TF-IDF + LogReg | **0.616 ± 0.041** | 0.719 | 0.673 | 0.560 | 0.510 |

![Confusion matrix](results/baseline_confusion_matrix.png)

*Trauma and Stress* is the hardest class and is most often confused with *Early Life* and
*Personality*. This is plausible, since one post can touch several root causes. Full metrics are in
`results/baseline_metrics.json`.

## How to run

Requires Python 3.11.

```bash
# 1. Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the package with dev, data and notebook extras
pip install --upgrade pip
pip install -e ".[dev,data,notebooks]"

# 3. Lint and test
ruff check .
pytest

# 4. Get the data (see "How to download the data" above)
python scripts/download_data.py

# 5. Baseline: writes results/baseline_metrics.json and results/baseline_confusion_matrix.png
python scripts/train_baseline.py

# 6. Exploratory analysis
jupyter lab notebooks/01_eda.ipynb
```

## Project structure

```
mental-health-nlp-toolkit/
├── .github/workflows/ci.yml   # CI: ruff + pytest on every push
├── configs/baseline.toml      # Baseline hyperparameters
├── data/                      # Local data (git-ignored)
├── notebooks/01_eda.ipynb     # Exploratory analysis (charts only)
├── results/                   # Metrics, confusion matrix, EDA figures
├── scripts/
│   ├── download_data.py       # Kaggle download
│   └── train_baseline.py      # TF-IDF + LogReg, stratified 5-fold CV
├── src/mhnlp/
│   ├── data.py                # Loading and cleaning (drops usernames)
│   ├── viz.py                 # Shared plot style
│   └── models/baseline.py     # Baseline pipeline
├── tests/                     # Unit tests (invented text only)
└── pyproject.toml
```

## Limitations & ethics

- **Not a diagnostic tool.** Outputs must not be used to diagnose, screen or make decisions about any individual.
- Social-media text is noisy. Self-reported community membership (for example, a subreddit) is not a clinical label.
- Models can encode demographic, linguistic and platform biases from the training data.
- Data is handled according to the source's terms of use. No raw posts or user identifiers are redistributed.
- If you or someone you know is struggling, please contact local emergency services or a crisis line. In Germany: Telefonseelsorge, 0800 111 0 111 or 0800 111 0 222.

## Author

**Umber Nazir**, ML/NLP researcher

- Google Scholar: [Umber Nazir](https://scholar.google.com/citations?user=gOuD3zAAAAAJ&hl=en)
- LinkedIn: [linkedin.com/in/umber-nazir-21032887](https://www.linkedin.com/in/umber-nazir-21032887)
