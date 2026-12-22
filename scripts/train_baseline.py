"""Train and evaluate the TF-IDF + logistic regression baseline.

Stratified k-fold cross-validation on the labelled RMHD posts. Writes:
    results/baseline_metrics.json       macro-F1 (mean +/- std over folds), per-class F1
    results/baseline_confusion_matrix.png

Usage:
    python scripts/train_baseline.py [--config configs/baseline.toml]
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from mhnlp.data import load_labelled  # noqa: E402
from mhnlp.models.baseline import build_tfidf_logreg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF + LogReg baseline")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.toml")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    config = tomllib.loads(args.config.read_text())
    df = load_labelled()
    X, y = df["text"].to_numpy(), df["label"].to_numpy()
    labels = sorted(np.unique(y))
    print(f"Loaded {len(df)} labelled posts; class counts: {df['label'].value_counts().to_dict()}")

    cv = StratifiedKFold(n_splits=config["n_splits"], shuffle=True, random_state=config["seed"])
    y_pred = np.empty_like(y)
    fold_macro_f1 = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        model = build_tfidf_logreg(config)  # fresh model per fold: no leakage
        model.fit(X[train_idx], y[train_idx])
        y_pred[test_idx] = model.predict(X[test_idx])
        score = f1_score(y[test_idx], y_pred[test_idx], average="macro")
        fold_macro_f1.append(score)
        print(f"Fold {fold}: macro-F1 = {score:.3f}")

    report = classification_report(y, y_pred, labels=labels, output_dict=True, zero_division=0)
    metrics = {
        "model": "tfidf_logreg",
        "n_samples": int(len(df)),
        "n_splits": config["n_splits"],
        "seed": config["seed"],
        "macro_f1_mean": float(np.mean(fold_macro_f1)),
        "macro_f1_std": float(np.std(fold_macro_f1)),
        "macro_f1_per_fold": [round(float(s), 4) for s in fold_macro_f1],
        "per_class_f1": {c: round(report[c]["f1-score"], 4) for c in labels},
        "per_class_support": {c: int(report[c]["support"]) for c in labels},
        "accuracy_pooled": round(report["accuracy"], 4),
        "config": config,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y, y_pred, labels=labels, normalize="true", values_format=".2f", cmap="Blues", ax=ax
    )
    ax.set_title(
        f"TF-IDF + LogReg, {config['n_splits']}-fold CV (row-normalised)\n"
        f"macro-F1 = {metrics['macro_f1_mean']:.3f} ± {metrics['macro_f1_std']:.3f}"
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(args.out / "baseline_confusion_matrix.png", dpi=150)

    print(f"\nMacro-F1: {metrics['macro_f1_mean']:.3f} ± {metrics['macro_f1_std']:.3f}")
    for c in labels:
        print(f"  {c:<20} F1 = {metrics['per_class_f1'][c]:.3f}")
    print(f"Saved metrics and confusion matrix to {args.out}")


if __name__ == "__main__":
    main()
