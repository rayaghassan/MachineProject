"""Compare the NumPy KNN with scikit-learn on a toy example and one CV fold."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from compare_models import load_training_rows, make_grouped_folds, make_preprocessor
from knn import KNNClassifier
from split_dataset import FEATURES, TARGET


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
    _, scratch_neighbors = scratch.kneighbors(query_features)
    reference_neighbors = reference.kneighbors(query_features, return_distance=False)
    total = len(query_features)
    matches = total - len(mismatches)
    print(f"{name} (k={k}): {matches}/{total} matches ({matches / total:.2%})")
    cutoff_ties = set()
    for query_index, query in enumerate(query_features):
        distances = np.linalg.norm(fit_features - query, axis=1)
        cutoff_distance = np.sort(distances, kind="stable")[k - 1]
        at_cutoff = np.isclose(distances, cutoff_distance, rtol=1e-12, atol=1e-12)
        closer = np.count_nonzero((distances < cutoff_distance) & ~at_cutoff)
        tied = np.count_nonzero(at_cutoff)
        if tied > k - closer:
            cutoff_ties.add(query_index)
    print(f"  Cutoffs tied within numerical tolerance: {len(cutoff_ties)}/{total}")
    order_differences = [
        index for index in range(total)
        if not np.array_equal(scratch_neighbors[index], reference_neighbors[index])
    ]
    set_differences = [
        index for index in order_differences
        if not np.array_equal(
            np.sort(scratch_neighbors[index]), np.sort(reference_neighbors[index])
        )
    ]
    print(f"  Neighbor order differs: {len(order_differences)}/{total}; "
          f"neighbor sets differ: {len(set_differences)}/{total}; "
          f"set differences at tied cutoffs: "
          f"{sum(index in cutoff_ties for index in set_differences)}")
    if len(mismatches):
        queries = query_features[mismatches]
        for index, position in enumerate(mismatches):
            own = scratch_neighbors[position]
            other = reference_neighbors[position]
            # Measure both neighbor lists with the same distance calculation.
            distances = np.linalg.norm(fit_features - queries[index], axis=1)
            # A cutoff tie explains a class difference only if both lists are
            # valid nearest neighbors and each prediction matches its own vote.
            nearest_distances = np.sort(distances)[:k]
            for neighbors, prediction in (
                (own, scratch_predictions[position]), (other, reference_predictions[position])
            ):
                np.testing.assert_allclose(np.sort(distances[neighbors]), nearest_distances,
                                           rtol=1e-12, atol=1e-12)
                classes, votes = np.unique(fit_labels[neighbors], return_counts=True)
                np.testing.assert_equal(prediction, classes[votes.argmax()])
            print(f"  Validation position {position} (zero-based): "
                  f"NumPy={scratch_predictions[position]}, "
                  f"scikit-learn={reference_predictions[position]}, "
                  f"equal-distance cutoff tie={position in cutoff_ties}")
            print(f"    NumPy neighbors: {own.tolist()}, votes: {fit_labels[own].tolist()}, "
                  f"distances: {distances[own].tolist()}")
            print(f"    sklearn neighbors: {other.tolist()}, votes: {fit_labels[other].tolist()}, "
                  f"distances: {distances[other].tolist()}")
    for position in set_differences[:3]:
        distances = np.linalg.norm(fit_features - query_features[position], axis=1)
        own, other = scratch_neighbors[position], reference_neighbors[position]
        print(f"  Neighbor-set difference at position {position} "
              f"(cutoff tie={position in cutoff_ties}):")
        print(f"    NumPy: {own.tolist()}, labels={fit_labels[own].tolist()}, "
              f"distances={distances[own].tolist()}")
        print(f"    sklearn: {other.tolist()}, labels={fit_labels[other].tolist()}, "
              f"distances={distances[other].tolist()}")

    unexpected = set(mismatches) - cutoff_ties
    if unexpected:
        raise AssertionError(f"Prediction differences without a cutoff tie: {sorted(unexpected)}")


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
    compare_predictions("Equal-distance cutoff", tied_features, tied_labels, query, k=1)
    compare_predictions("Hand vote tie", tied_features, tied_labels, query, k=2, expected=[0])
    print("Equal-distance cutoff check (k=1): NumPy picks the first fit row.")


def verify_grouped_fold():
    data = load_training_rows()
    features = data[FEATURES]
    labels = data[TARGET]
    fit_indices, validation_indices = make_grouped_folds(features, labels)[0]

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
