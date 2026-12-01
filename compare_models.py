import csv
import hashlib
import io
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from split_dataset import (
    CATEGORICAL, FEATURES, NUMERIC, PROJECT_DIR, SEED, SOURCE_CSV, SPLIT_FILE, TARGET,
)


def load_training_rows():
    split = json.loads((PROJECT_DIR / SPLIT_FILE).read_text(encoding="utf-8"))
    source = (PROJECT_DIR / SOURCE_CSV).read_bytes()
    if (
        split["source_csv"] != SOURCE_CSV.as_posix()
        or split["source_sha256"] != hashlib.sha256(source).hexdigest()
        or split["index_base"] != 0
    ):
        raise ValueError("The CSV or index convention does not match the Phase 1 split.")

    train = split["train_indices"]
    test = split["test_indices"]
    if sorted(train + test) != list(range(split["source_row_count"])):
        raise ValueError("The Phase 1 indices must cover each source row exactly once.")
    if split.get("group_columns") != FEATURES:
        raise ValueError("The saved split must group by the retained input columns.")

    train_indices = set(train)
    reader = csv.DictReader(io.StringIO(source.decode("utf-8-sig"), newline=""))
    rows = [row for index, row in enumerate(reader) if index in train_indices]
    if len(rows) != len(train_indices):
        raise ValueError("Some Phase 1 training indices are outside the CSV.")
    data = pd.DataFrame(rows).replace(r"^\s*$", float("nan"), regex=True)
    return data.apply(pd.to_numeric, errors="raise")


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


def make_preprocessor():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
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


def main():
    data = load_training_rows()
    features = data[FEATURES]
    labels = data[TARGET]
    audit_training_rows(data, features)

    # Keep identical selected inputs together to avoid duplicate leakage between folds.
    groups = features.groupby(FEATURES, sort=False, dropna=False).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(features, labels, groups))
    print(f"Unique input profiles: {groups.nunique()}")
    print(f"Profiles with conflicting labels: {(labels.groupby(groups).nunique() > 1).sum()}")
    print("Validation folds (rows, churned):", [
        (len(validation), int(labels.iloc[validation].sum())) for _, validation in folds
    ])

    classifiers = {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "SVM": SVC(kernel="rbf"),
    }
    scoring = {
        "Precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "Recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "F1": make_scorer(f1_score, pos_label=1, zero_division=0),
        "ROC-AUC": "roc_auc",
    }
    print("\n| Model | Precision | Recall | F1 | ROC-AUC |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, classifier in classifiers.items():
        scores = cross_validate(
            make_pipeline(classifier), features, labels, cv=folds,
            scoring=scoring, error_score="raise",
        )
        cells = []
        for metric in scoring:
            values = scores[f"test_{metric}"]
            cells.append(f"{values.mean():.3f} ± {values.std():.3f}")
        print(f"| {name} | {' | '.join(cells)} |")


if __name__ == "__main__":
    main()
