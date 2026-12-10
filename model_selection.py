"""Compare churn models and choose a cost-sensitive threshold using grouped CV."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from compare_models import (
    binary_metrics, load_training_rows, make_grouped_folds, make_preprocessor,
)
from churn_prediction import FROZEN_THRESHOLD
from split_dataset import FEATURES, NUMERIC, PROJECT_DIR, SEED, TARGET

FALSE_POSITIVE_COST = 1
FALSE_NEGATIVE_COST = 5


class SelectInputGroups(TransformerMixin, BaseEstimator):
    """Keep every encoded column belonging to each of the top original inputs."""

    def __init__(self, n_inputs=6):
        self.n_inputs = n_inputs

    def fit(self, features, labels):
        # Constant columns have no signal and can make the F statistic undefined.
        varies = features.nunique().gt(1)
        scores = dict.fromkeys(features.columns, 0.0)
        f_scores, _ = f_classif(features.loc[:, varies], labels)
        scores.update(zip(features.columns[varies], f_scores))

        columns_by_input = {}
        for name in FEATURES:
            if name in NUMERIC:
                columns_by_input[name] = [f"numeric__{name}"]
            else:
                prefix = f"categorical__{name}_"
                columns_by_input[name] = [column for column in features if column.startswith(prefix)]

        def input_score(name):
            return max(scores[column] for column in columns_by_input[name])

        ranked = sorted(FEATURES, key=input_score, reverse=True)
        self.selected_inputs_ = ranked[:self.n_inputs]
        kept = {column for name in self.selected_inputs_ for column in columns_by_input[name]}
        self.selected_columns_ = [
            column for column in features if column in kept
        ]
        return self

    def transform(self, features):
        return features.loc[:, self.selected_columns_]


def make_candidate(classifier, scale_numeric=True, select_inputs=False):
    preprocessor = make_preprocessor(scale_numeric=scale_numeric)
    steps = [("preprocess", preprocessor)]
    if select_inputs:
        preprocessor.set_params(categorical__encode__sparse_output=False)
        preprocessor.set_output(transform="pandas")
        steps.append(("select_inputs", SelectInputGroups(n_inputs=6)))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def candidate_pipelines():
    candidates = {
        "KNN k=5, scaled": make_candidate(KNeighborsClassifier(n_neighbors=5)),
        "KNN k=5, unscaled": make_candidate(
            KNeighborsClassifier(n_neighbors=5), scale_numeric=False,
        ),
        "KNN k=5, scaled, top 6": make_candidate(
            KNeighborsClassifier(n_neighbors=5), select_inputs=True,
        ),
    }
    for k in (1, 3, 11, 21):
        candidates[f"KNN k={k}, scaled"] = make_candidate(KNeighborsClassifier(n_neighbors=k))
    for depth in (3, 6, 12, None):
        name = f"Random Forest depth={depth}"
        classifier = RandomForestClassifier(n_estimators=100, max_depth=depth, random_state=SEED)
        candidates[name] = make_candidate(classifier)
    return candidates


@dataclass
class ValidationResult:
    scores: np.ndarray
    predictions: np.ndarray
    train_f1: float
    train_auc: float
    fold_f1: float
    fold_auc: float
    selected_inputs: Counter


@threadpool_limits.wrap(limits=1)
def evaluate_candidate(pipeline, features, labels, folds):
    scores = np.empty(len(labels))
    predictions = np.empty(len(labels), dtype=int)
    train_f1, train_auc, fold_f1, fold_auc = [], [], [], []
    selected_inputs = Counter()

    for fit, validation in folds:
        fit_features = features.iloc[fit]
        validation_features = features.iloc[validation]
        model = clone(pipeline).fit(fit_features, labels[fit])
        fit_scores = model.predict_proba(fit_features)[:, 1]
        scores[validation] = model.predict_proba(validation_features)[:, 1]
        # For these binary classifiers, predict chooses class 0 at a 0.5 tie.
        predictions[validation] = scores[validation] > 0.5
        train_f1.append(f1_score(labels[fit], fit_scores > 0.5, zero_division=0))
        train_auc.append(roc_auc_score(labels[fit], fit_scores))
        fold_f1.append(f1_score(labels[validation], predictions[validation], zero_division=0))
        fold_auc.append(roc_auc_score(labels[validation], scores[validation]))
        if "select_inputs" in model.named_steps:
            selected_inputs.update(model.named_steps["select_inputs"].selected_inputs_)

    return ValidationResult(
        scores, predictions, np.mean(train_f1), np.mean(train_auc),
        np.mean(fold_f1), np.mean(fold_auc), selected_inputs,
    )


def find_threshold(labels, scores):
    """Choose an inclusive score boundary by exact confusion counts."""
    thresholds = np.r_[np.inf, np.unique(scores)[::-1]]
    candidates = []
    for threshold in thresholds:
        predictions = scores >= threshold
        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        fp, fn = matrix[0, 1], matrix[1, 0]
        cost = FALSE_POSITIVE_COST * fp + FALSE_NEGATIVE_COST * fn
        candidates.append((cost, fn, -threshold, threshold))
    cost, misses, _, threshold = min(candidates)
    return threshold, cost, misses


def run_candidate_experiments():
    data = load_training_rows()
    features, labels = data[FEATURES], data[TARGET]
    labels = labels.to_numpy()
    folds = make_grouped_folds(features, labels)
    results = {
        name: evaluate_candidate(pipeline, features, labels, folds)
        for name, pipeline in candidate_pipelines().items()
    }
    threshold_choices = {
        name: find_threshold(labels, result.scores)
        for name, result in results.items()
    }

    rows = []
    for name, result in results.items():
        pooled = binary_metrics(labels, result.predictions, result.scores)
        threshold, cost, misses = threshold_choices[name]
        rows.append({
            "candidate": name,
            "fit_f1": result.train_f1,
            "fold_mean_f1": result.fold_f1,
            "fit_roc_auc": result.train_auc,
            "fold_mean_roc_auc": result.fold_auc,
            **{f"oof_{key}": value for key, value in pooled.items()},
            "cost_minimizing_threshold": float(threshold),
            "cost_minimizing_cost": int(cost),
            "cost_minimizing_fn": int(misses),
        })
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(results_dir / "tuning_experiments.csv", index=False)
    return labels, folds, results, threshold_choices


def print_validation_row(name, labels, predictions, scores):
    metrics = binary_metrics(labels, predictions, scores)
    cells = [f"{metrics[key]:.3f}" for key in ("precision", "recall", "f1", "roc_auc")]
    cells.extend(str(metrics[key]) for key in ("tn", "fp", "fn", "tp"))
    cost = FALSE_POSITIVE_COST * metrics["fp"] + FALSE_NEGATIVE_COST * metrics["fn"]
    print(f"| {name} | " + " | ".join(cells) + f" | {cost} |")


def main():
    labels, folds, results, threshold_choices = run_candidate_experiments()
    print(f"Training partition: {len(labels)} rows, {len(folds)} grouped folds")

    for name, result in results.items():
        if result.selected_inputs:
            print("Top-six selection counts:", dict(result.selected_inputs))

    print("\n| Candidate | Fit F1 | Validation F1 | Fit AUC | Validation AUC |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, result in results.items():
        print(f"| {name} | {result.train_f1:.3f} | {result.fold_f1:.3f} "
              f"| {result.train_auc:.3f} | {result.fold_auc:.3f} |")

    print("\n| Candidate | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP | Cost |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, result in results.items():
        print_validation_row(name, labels, result.predictions, result.scores)

    print("\n| Candidate | Threshold | Cost | FN |")
    print("| --- | ---: | ---: | ---: |")
    for name, (threshold, cost, missed) in threshold_choices.items():
        print(f"| {name} | {float(threshold)} | {cost} | {missed} |")

    def selection_key(name):
        _, cost, missed = threshold_choices[name]
        return cost, missed, -roc_auc_score(labels, results[name].scores)

    winner = min(results, key=selection_key)
    threshold, _, _ = threshold_choices[winner]
    chosen_scores = results[winner].scores
    print("\nRerun search preference (exploratory; not adopted): "
          f"{winner}; predict_proba for Churn=1 >= {float(threshold)!r}")
    print_validation_row("Selected threshold", labels, chosen_scores >= threshold, chosen_scores)

    frozen = results["Random Forest depth=None"]
    frozen_predictions = frozen.scores >= FROZEN_THRESHOLD
    print(f"\nFrozen decision, rechecked on this rerun's OOF rows: "
          f"Random Forest depth=None, score >= {FROZEN_THRESHOLD}")
    print_validation_row("Frozen threshold 0.23", labels, frozen_predictions, frozen.scores)


if __name__ == "__main__":
    main()
