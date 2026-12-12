import csv
import io
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from split_dataset import (
    CATEGORICAL, FEATURES, NUMERIC, PROJECT_DIR, SEED, SOURCE_CSV, SPLIT_FILE, TARGET,
    csv_fingerprint,
)


def load_training_rows():
    return load_saved_partitions("train_indices")[0]


def load_saved_partitions(*partition_keys):
    split = json.loads((PROJECT_DIR / SPLIT_FILE).read_text(encoding="utf-8"))
    source = (PROJECT_DIR / SOURCE_CSV).read_bytes()
    if (
        split["source_csv"] != SOURCE_CSV.as_posix()
        or split["source_sha256"] != csv_fingerprint(source)
        or split["index_base"] != 0
    ):
        raise ValueError("The CSV or index convention does not match the Phase 1 split.")

    train = split["train_indices"]
    test = split["test_indices"]
    if set(train) & set(test):
        raise ValueError("The saved train and test indices overlap.")
    if sorted(train + test) != list(range(split["source_row_count"])):
        raise ValueError("The Phase 1 indices must cover each source row exactly once.")
    if split.get("group_columns") != FEATURES:
        raise ValueError("The saved split must group by the retained input columns.")

    # Keep source order within each partition, as in the original training loader.
    partition_by_index = {}
    for key in partition_keys:
        partition_by_index.update((index, key) for index in split[key])
    rows = {key: [] for key in partition_keys}
    reader = csv.DictReader(io.StringIO(source.decode("utf-8-sig"), newline=""))
    for index, row in enumerate(reader):
        if index in partition_by_index:
            rows[partition_by_index[index]].append(row)
    partitions = []
    for key in partition_keys:
        if len(rows[key]) != len(split[key]):
            raise ValueError(f"Some {key} are outside the CSV.")
        data = pd.DataFrame(rows[key]).replace(r"^\s*$", float("nan"), regex=True)
        partitions.append(data.apply(pd.to_numeric, errors="raise"))

    if len(partitions) == 2:
        def profiles(partition):
            return {
                tuple(None if pd.isna(value) else value for value in row)
                for row in partition[FEATURES].itertuples(index=False, name=None)
            }

        train_profiles = profiles(partitions[0])
        test_profiles = profiles(partitions[1])
        if train_profiles & test_profiles:
            raise ValueError("Identical input profiles cross the saved partitions.")
    return partitions


def audit_training_rows(data, features):
    counts = data[TARGET].value_counts().sort_index()
    print("Training class counts:", counts.to_dict())
    print("Training class percentages:", (100 * counts / len(data)).round(2).to_dict())
    print("Missing values:", data.isna().sum().to_dict())
    print("Extra exact rows including Churn:", data.duplicated().sum())
    print("Extra rows matching on all source inputs:", data.drop(columns=TARGET).duplicated().sum())
    print("Extra rows matching on selected inputs:", features.duplicated().sum())
    print("Charge Amount rows with code 10:", data["Charge  Amount"].eq(10).sum())
    print("Age values by age group:", data.groupby("Age Group")["Age"].unique().to_dict())
    print("Status and churn counts:\n", pd.crosstab(data["Status"], data[TARGET]))

    print("\nColumn | dtype | min | max | outside 1.5 IQR (numeric only)")
    for column in data:
        values = data[column]
        flagged = "-"
        if column in NUMERIC + ["Customer Value"]:
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            flagged = ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()
        print(f"{column} | {values.dtype} | {values.min()} | {values.max()} | {flagged}")


def make_preprocessor(scale_numeric=True):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler() if scale_numeric else "passthrough"),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])


def make_pipeline(classifier):
    return Pipeline([("preprocess", make_preprocessor()), ("classifier", classifier)])


def make_grouped_folds(features, labels):
    groups = features.groupby(FEATURES, sort=False, dropna=False).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(features, labels, groups))


def classifiers():
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "SVM": SVC(kernel="rbf"),
    }


def positive_class_scores(model, features):
    """Return scores oriented so larger values indicate the positive class."""
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        return model.predict_proba(features)[:, classes.index(1)]
    scores = model.decision_function(features)
    if list(model.classes_)[1] != 1:
        scores = -scores
    return scores


def binary_metrics(labels, predictions, scores):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, scores),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


@threadpool_limits.wrap(limits=1)
def evaluate_classifiers(features, labels, folds):
    """Return fold metrics and one pooled out-of-fold row per training example."""
    labels = labels.to_numpy() if hasattr(labels, "to_numpy") else labels
    metrics_rows = []
    fold_rows = []
    prediction_rows = []

    for name, classifier in classifiers().items():
        oof_predictions = np.empty(len(labels), dtype=int)
        oof_scores = np.empty(len(labels), dtype=float)
        oof_folds = np.empty(len(labels), dtype=int)
        oof_seen = np.zeros(len(labels), dtype=bool)
        for fold_number, (fit, validation) in enumerate(folds, start=1):
            if oof_seen[validation].any():
                raise ValueError("A training row appears in multiple validation folds.")
            model = make_pipeline(clone(classifier))
            model.fit(features.iloc[fit], labels[fit])
            predictions = model.predict(features.iloc[validation])
            scores = positive_class_scores(model, features.iloc[validation])
            oof_predictions[validation] = predictions
            oof_scores[validation] = scores
            oof_folds[validation] = fold_number
            oof_seen[validation] = True
            fold_rows.append({
                "model": name,
                "fold": fold_number,
                **binary_metrics(labels[validation], predictions, scores),
            })
        if not oof_seen.all():
            raise ValueError("The validation folds must predict every training row exactly once.")

        pooled = binary_metrics(labels, oof_predictions, oof_scores)
        model_folds = [row for row in fold_rows if row["model"] == name]
        row = {"model": name}
        for metric in ("precision", "recall", "f1", "roc_auc"):
            values = [fold[metric] for fold in model_folds]
            row[f"fold_mean_{metric}"] = sum(values) / len(values)
            row[f"fold_std_{metric}"] = pd.Series(values).std(ddof=0)
            row[f"oof_{metric}"] = pooled[metric]
        row.update({f"oof_{key}": pooled[key] for key in ("tn", "fp", "fn", "tp")})
        metrics_rows.append(row)

        for position, (actual, predicted, score) in enumerate(
            zip(labels, oof_predictions, oof_scores)
        ):
            prediction_rows.append({
                "model": name,
                "train_position": position,
                "fold": oof_folds[position],
                "actual": actual,
                "predicted": predicted,
                "score": score,
            })

    return (
        pd.DataFrame(metrics_rows),
        pd.DataFrame(fold_rows),
        pd.DataFrame(prediction_rows),
    )


def save_validation_results(metrics, fold_metrics, predictions):
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    metrics.to_csv(results_dir / "model_comparison.csv", index=False)
    fold_metrics.to_csv(results_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(results_dir / "oof_predictions.csv", index=False)


def main():
    data = load_training_rows()
    features, labels = data[FEATURES], data[TARGET]
    audit_training_rows(data, features)
    groups = features.groupby(FEATURES, sort=False, dropna=False).ngroup()
    folds = make_grouped_folds(features, labels)
    print(f"Unique input profiles: {groups.nunique()}")
    print(f"Profiles with conflicting labels: {(labels.groupby(groups).nunique() > 1).sum()}")
    print("Validation folds (rows, churned):", [
        (len(validation), int(labels.iloc[validation].sum())) for _, validation in folds
    ])

    metrics, fold_metrics, predictions = evaluate_classifiers(features, labels, folds)
    save_validation_results(metrics, fold_metrics, predictions)

    print("\nFold-averaged validation metrics (mean ± population standard deviation)")
    print("| Model | Precision | Recall | F1 | ROC-AUC |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for _, row in metrics.iterrows():
        cells = [
            f"{row[f'fold_mean_{metric}']:.3f} ± {row[f'fold_std_{metric}']:.3f}"
            for metric in ("precision", "recall", "f1", "roc_auc")
        ]
        print(f"| {row['model']} | {' | '.join(cells)} |")

    print("\nPooled out-of-fold metrics and confusion counts")
    print("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, row in metrics.iterrows():
        accuracy = (row['oof_tn'] + row['oof_tp']) / sum(row[f'oof_{key}'] for key in ('tn', 'fp', 'fn', 'tp'))
        cells = [f"{accuracy:.3f}"] + [f"{row[f'oof_{metric}']:.3f}" for metric in ("precision", "recall", "f1", "roc_auc")]
        counts = [str(int(row[f"oof_{key}"])) for key in ("tn", "fp", "fn", "tp")]
        print(f"| {row['model']} | {' | '.join(cells + counts)} |")
    print("Saved computed results under results/.")


if __name__ == "__main__":
    main()
