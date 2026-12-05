import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_CSV = Path("data/Customer Churn.csv")
SPLIT_FILE = Path("data/split_indices.json")
SEED = 42
TEST_FRACTION = 0.20
NUMERIC = [
    "Call  Failure", "Subscription  Length", "Charge  Amount",
    "Seconds of Use", "Frequency of use", "Frequency of SMS",
    "Distinct Called Numbers",
]
CATEGORICAL = ["Complains", "Age Group", "Tariff Plan"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"


def csv_fingerprint(source_bytes):
    """Hash the CSV consistently on LF and CRLF checkouts."""
    return hashlib.sha256(source_bytes.replace(b"\r\n", b"\n")).hexdigest()


def main():
    source_path = PROJECT_DIR / SOURCE_CSV
    source_bytes = source_path.read_bytes()
    reader = csv.DictReader(io.StringIO(source_bytes.decode("utf-8-sig"), newline=""))
    labels = []
    groups = []
    profile_ids = {}
    for row in reader:
        profile = tuple(row[column] for column in FEATURES)
        groups.append(profile_ids.setdefault(profile, len(profile_ids)))
        labels.append(int(row[TARGET]))
    churn_counts = Counter(labels)
    if set(churn_counts) != {0, 1}:
        raise ValueError("Expected both Churn labels, 0 and 1.")

    # Choose the candidate closest to holding out 20% of each class.
    def holdout_error(indices):
        counts = Counter(labels[index] for index in indices)
        return sum(
            abs(counts[label] / churn_counts[label] - TEST_FRACTION)
            for label in (0, 1)
        )

    row_indices = list(range(len(labels)))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(row_indices, labels, groups))
    selected_fold, (train_indices, test_indices) = min(
        enumerate(folds, start=1), key=lambda fold: holdout_error(fold[1][1])
    )
    train_indices = sorted(train_indices.tolist())
    test_indices = sorted(test_indices.tolist())
    if sorted(train_indices + test_indices) != row_indices:
        raise ValueError("Split must assign every row exactly once.")
    train_groups = {groups[index] for index in train_indices}
    test_groups = {groups[index] for index in test_indices}
    if train_groups & test_groups:
        raise ValueError("Identical input profiles cross the split.")

    split = {
        "source_csv": SOURCE_CSV.as_posix(),
        "source_sha256": csv_fingerprint(source_bytes),
        "source_row_count": len(labels),
        "index_base": 0,
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "split_method": "StratifiedGroupKFold",
        "n_splits": splitter.n_splits,
        "selected_holdout_fold": selected_fold,
        "group_columns": FEATURES,
        "train_indices": train_indices,
        "test_indices": test_indices,
    }
    with (PROJECT_DIR / SPLIT_FILE).open("w", encoding="utf-8", newline="\n") as file:
        json.dump(split, file, indent=2)
        file.write("\n")

    print(f"All: {len(labels)} rows | Stayed: {churn_counts[0]} | Left: {churn_counts[1]}")
    for name, indices in (("Train", train_indices), ("Holdout", test_indices)):
        counts = Counter(labels[index] for index in indices)
        print(f"{name}: {len(indices)} rows | Stayed: {counts[0]} | Left: {counts[1]}")
    print(f"Holdout fold: {selected_fold} | Overlapping profiles: 0")
    print(f"Saved split indices to {SPLIT_FILE.as_posix()}")


if __name__ == "__main__":
    main()
