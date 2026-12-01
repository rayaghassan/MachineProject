"""A NumPy KNN classifier with Euclidean distance and uniform voting."""

import numpy as np


class KNNClassifier:
    """Predict with one vote per neighbor.

    Equal computed distances are ordered by the original fit row order.
    If classes tie in the vote, the smallest sorted class label wins.
    """

    def __init__(self, k=5):
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer.")
        self.k = k

    def fit(self, features, labels):
        features = np.asarray(features, dtype=float)
        labels = np.asarray(labels)
        if features.ndim != 2 or features.shape[1] == 0:
            raise ValueError("Training features must be a matrix with at least one column.")
        if labels.ndim != 1 or len(features) != len(labels):
            raise ValueError("Provide one label per training row.")
        if len(features) < self.k:
            raise ValueError("k cannot exceed the number of training rows.")
        if not np.isfinite(features).all():
            raise ValueError("Training features must contain only finite values.")
        self.features_ = features.copy()
        self.labels_ = labels.copy()
        return self

    def kneighbors(self, features):
        """Return distances and training row positions for the k neighbors."""
        if not hasattr(self, "features_"):
            raise ValueError("Fit the classifier before finding neighbors.")
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.features_.shape[1]:
            raise ValueError("Query rows must have the same columns as the training rows.")
        if not np.isfinite(features).all():
            raise ValueError("Query features must contain only finite values.")

        neighbor_distances = np.empty((len(features), self.k))
        neighbor_indices = np.empty((len(features), self.k), dtype=int)
        for index, row in enumerate(features):
            differences = self.features_ - row
            distances = np.sqrt(np.sum(differences ** 2, axis=1))
            # Stable sorting keeps the earlier training row first at equal distances.
            nearest = np.argsort(distances, kind="stable")[:self.k]
            neighbor_distances[index] = distances[nearest]
            neighbor_indices[index] = nearest
        return neighbor_distances, neighbor_indices

    def predict(self, features):
        _, neighbors = self.kneighbors(features)
        predictions = np.empty(len(neighbors), dtype=self.labels_.dtype)
        for index, nearest in enumerate(neighbors):
            classes, votes = np.unique(self.labels_[nearest], return_counts=True)
            # np.unique sorts labels, and argmax returns the first maximum.
            predictions[index] = classes[np.argmax(votes)]
        return predictions
