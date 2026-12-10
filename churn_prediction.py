"""Input validation and inference helpers shared by the app and its tests."""

from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from split_dataset import FEATURES, NUMERIC


FROZEN_THRESHOLD = 0.23
ALLOWED_CODES = {
    "Complains": {0, 1},
    "Age Group": {1, 2, 3, 4, 5},
    "Tariff Plan": {1, 2},
}


def build_customer_frame(customer):
    """Validate a complete customer profile and order it as the saved pipeline expects."""
    if not isinstance(customer, Mapping):
        raise ValueError("Customer input must be a mapping of the ten named features.")

    missing = [name for name in FEATURES if name not in customer]
    extra = [name for name in customer if name not in FEATURES]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected: {', '.join(extra)}")
        raise ValueError("Input must contain exactly the ten model features (" + "; ".join(details) + ").")

    ordered = {}
    for name in FEATURES:
        value = customer[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a numeric value.")
        if not np.isfinite(value) or not float(value).is_integer():
            raise ValueError(f"{name} must be a finite whole number.")
        value = int(value)
        if name in NUMERIC and value < 0:
            raise ValueError(f"{name} cannot be negative.")
        if name in ALLOWED_CODES and value not in ALLOWED_CODES[name]:
            allowed = ", ".join(map(str, sorted(ALLOWED_CODES[name])))
            raise ValueError(f"{name} must be one of: {allowed}.")
        if name == "Charge  Amount" and value > 10:
            raise ValueError("Charge  Amount must be between 0 and 10; code 10 is present in the training data.")
        ordered[name] = value
    return pd.DataFrame([ordered], columns=FEATURES)


def validate_model_artifact(artifact):
    """Check that the loaded artifact has the interface and schema expected by the app."""
    if not isinstance(artifact, Mapping):
        raise ValueError("The model artifact must be a mapping.")
    required = {"pipeline", "threshold", "feature_columns", "positive_label"}
    missing = required - set(artifact)
    if missing:
        raise ValueError(f"The model artifact is missing: {', '.join(sorted(missing))}.")
    if list(artifact["feature_columns"]) != FEATURES:
        raise ValueError("The model artifact feature names or order do not match this application.")

    pipeline = artifact["pipeline"]
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise ValueError("The saved pipeline does not provide predict_proba.")
    classes = list(pipeline.classes_)
    if artifact["positive_label"] != 1 or set(classes) != {0, 1}:
        raise ValueError("The saved pipeline must represent stayed (0) and churned (1), with positive label 1.")

    threshold = artifact["threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or threshold != FROZEN_THRESHOLD
    ):
        raise ValueError("The saved threshold must equal the frozen outreach threshold of 0.23.")


def predict_customer(artifact, customer):
    """Return the class-1 model score and inclusive outreach decision."""
    validate_model_artifact(artifact)
    frame = build_customer_frame(customer)
    pipeline = artifact["pipeline"]
    positive_column = list(pipeline.classes_).index(artifact["positive_label"])
    probabilities = np.asarray(pipeline.predict_proba(frame), dtype=float)
    if probabilities.shape != (1, len(pipeline.classes_)):
        raise ValueError("The saved pipeline returned an unexpected prediction shape.")
    score = float(probabilities[0, positive_column])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("The saved pipeline returned an invalid class score.")
    threshold = float(artifact["threshold"])
    return score, score >= threshold
