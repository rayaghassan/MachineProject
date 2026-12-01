"""Compare the NumPy KNN with scikit-learn on a toy example and one CV fold."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

from compare_models import load_training_rows, make_preprocessor
from knn import KNNClassifier
from split_dataset import FEATURES, SEED, TARGET


def compare_predictions(name, fit_features, fit_labels, query_features, k, expected=None):
    scratch = KNNClassifier(k=k).fit(fit_features, fit_labels)
    reference = KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights="uniform")
    reference.fit(fit_features, fit_labels)
    scratch_predictions = scratch.predict(query_features)
    reference_predictions = reference.predict(query_features)
    if expected is not None:
        print(f"Expected: {expected} | NumPy: {scratch_predictions.tolist()} "
              f"| scikit-learn: {reference_predictions.tolist()}")
        np.testing.assert_array_equal(scratch_predictions, expected)
        np.testing.assert_array_equal(reference_predictions, expected)

    mismatches = np.flatnonzero(scratch_predictions != reference_predictions)
    total = len(query_features)
    matches = total - len(mismatches)
    print(f"{name} (k={k}): {matches}/{total} matches ({matches / total:.2%})")
    if len(mismatches):
        queries = query_features[mismatches]
        _, scratch_neighbors = scratch.kneighbors(queries)
        _, reference_neighbors = reference.kneighbors(queries)
        for index, position in enumerate(mismatches):
            own = scratch_neighbors[index]
            other = reference_neighbors[index]
            # Measure both neighbor lists with the same distance calculation.
            distances = np.linalg.norm(fit_features - queries[index], axis=1)
            print(f"  Validation position {position} (zero-based): "
                  f"NumPy={scratch_predictions[position]}, "
                  f"scikit-learn={reference_predictions[position]}")
            print(f"    NumPy neighbors: {own.tolist()}, votes: {fit_labels[own].tolist()}, "
                  f"distances: {distances[own].tolist()}")
            print(f"    sklearn neighbors: {other.tolist()}, votes: {fit_labels[other].tolist()}, "
                  f"distances: {distances[other].tolist()}")


def verify_by_hand():
    fit_features = np.array([[0.0], [2.0], [5.0], [9.0]])
    labels = np.array([0, 0, 1, 1])
    queries = np.array([[1.0], [8.0]])
    compare_predictions("Hand example", fit_features, labels, queries, k=3, expected=[0, 1])

    # At x=1, both nearest rows are one unit away and have different labels.
    tied_features = np.array([[0.0], [2.0]])
    tied_labels = np.array([1, 0])
    query = np.array([[1.0]])
    nearest = KNNClassifier(k=1).fit(tied_features, tied_labels)
    np.testing.assert_array_equal(nearest.predict(query), [1])
    compare_predictions("Hand vote tie", tied_features, tied_labels, query, k=2, expected=[0])
    print("Equal-distance cutoff check (k=1): NumPy picks the first fit row.")


def verify_grouped_fold():
    data = load_training_rows()
    features = data[FEATURES]
    labels = data[TARGET]
    groups = features.groupby(FEATURES, sort=False, dropna=False).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fit_indices, validation_indices = next(splitter.split(features, labels, groups))

    preprocessor = make_preprocessor()
    fit_features = preprocessor.fit_transform(features.iloc[fit_indices])
    validation_features = preprocessor.transform(features.iloc[validation_indices])
    print(f"Grouped fold 1: {len(fit_indices)} fit rows, "
          f"{len(validation_indices)} validation rows")
    compare_predictions(
        "Grouped fold 1", fit_features, labels.iloc[fit_indices].to_numpy(),
        validation_features, k=5,
    )


if __name__ == "__main__":
    verify_by_hand()
    verify_grouped_fold()
