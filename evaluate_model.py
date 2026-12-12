"""Report holdout performance from the saved churn pipeline."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn_prediction import FROZEN_THRESHOLD, validate_model_artifact
from compare_models import binary_metrics, load_saved_partitions, load_training_rows
from model_selection import candidate_pipelines
from split_dataset import FEATURES, NUMERIC, PROJECT_DIR, SEED, TARGET

MODEL_NAME = "Random Forest depth=None"
ARTIFACT_PATH = PROJECT_DIR / "churn_random_forest.joblib"
VOICE_INPUTS = ["Seconds of Use", "Frequency of use", "Distinct Called Numbers"]


def mask_input_values(features):
    """Mask 10% of feature cells, sampled uniformly without replacement."""
    rng = np.random.default_rng(SEED)
    mask = np.zeros(features.size, dtype=bool)
    missing_cells = rng.choice(features.size, size=round(0.10 * features.size), replace=False)
    mask[missing_cells] = True
    return features.mask(mask.reshape(features.shape))


def add_numeric_noise(features, training_features):
    """Add Gaussian noise at 10% of training standard deviation per input."""
    rng = np.random.default_rng(SEED + 1)
    noisy = features.copy()
    scales = 0.10 * training_features[NUMERIC].std(ddof=0)
    for column in NUMERIC:
        noise = rng.normal(0, scales[column], size=len(features))
        # Round back to the original integer units and enforce a nonnegative floor.
        values = np.rint(features[column] + noise).clip(lower=0)
        if column == "Charge  Amount":
            values = values.clip(upper=training_features[column].max())
        noisy[column] = values.astype(features[column].dtype)
    return noisy


def reduce_voice_usage(features):
    """Simulate a population with 50% less measured voice activity."""
    shifted = features.copy()
    shifted[VOICE_INPUTS] = shifted[VOICE_INPUTS] // 2
    return shifted


def holdout_results():
    """Score the four reporting scenarios with the original fitted artifact."""
    train, holdout = load_saved_partitions("train_indices", "test_indices")
    training_features, features = train[FEATURES], holdout[FEATURES]
    artifact = joblib.load(ARTIFACT_PATH)
    validate_model_artifact(artifact)
    pipeline = artifact["pipeline"]
    column = list(pipeline.classes_).index(artifact["positive_label"])
    scenarios = {
        "Clean holdout": features,
        "10% missing cells": mask_input_values(features),
        "Numeric noise": add_numeric_noise(features, training_features),
        "Reduced voice use": reduce_voice_usage(features),
    }
    rows = []
    for name, inputs in scenarios.items():
        scores = pipeline.predict_proba(inputs)[:, column]
        metrics = binary_metrics(holdout[TARGET], scores >= artifact["threshold"], scores)
        rows.append({"scenario": name, **metrics})
    return pd.DataFrame(rows)


def fit_copy(path):
    """Fit the recorded configuration on training rows and create a separate artifact."""
    if path.resolve() == ARTIFACT_PATH.resolve() or path.exists():
        raise FileExistsError("--fit-copy requires a new path distinct from the frozen artifact.")
    train = load_training_rows()
    pipeline = candidate_pipelines()[MODEL_NAME].fit(train[FEATURES], train[TARGET])
    artifact = {
        "pipeline": pipeline,
        "threshold": FROZEN_THRESHOLD,
        "feature_columns": FEATURES,
        "positive_label": 1,
        "score_method": "predict_proba",
    }
    # Exclusive creation also protects against another process creating the file during fit.
    output = path.open("xb")
    try:
        with output:
            joblib.dump(artifact, output, compress=3)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-copy", type=Path, metavar="NEW_FILE",
                        help="Fit a separate training-only copy in a new file and exit.")
    args = parser.parse_args(argv)
    if args.fit_copy is not None:
        try:
            fit_copy(args.fit_copy)
        except OSError as error:
            parser.error(str(error))
        print(f"Saved reproduction copy to {args.fit_copy}")
        return

    metrics = holdout_results()
    total = metrics.tn + metrics.fp + metrics.fn + metrics.tp
    print(metrics.assign(
        accuracy=(metrics.tn + metrics.tp) / total,
        cost=metrics.fp + 5 * metrics.fn,
    ).to_string(index=False))


if __name__ == "__main__":
    main()
