"""Evaluate the frozen churn pipeline and save it for the app."""

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from compare_models import load_saved_partitions
from model_selection import candidate_pipelines, print_validation_row
from split_dataset import FEATURES, NUMERIC, PROJECT_DIR, SEED, TARGET

MODEL_NAME = "Random Forest depth=None"
THRESHOLD = 0.23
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


def main():
    train, holdout = load_saved_partitions("train_indices", "test_indices")
    training_features = train[FEATURES]
    holdout_features = holdout[FEATURES]
    labels = holdout[TARGET]
    pipeline = candidate_pipelines()[MODEL_NAME].fit(training_features, train[TARGET])
    churn_column = list(pipeline.classes_).index(1)

    scenarios = {
        "Clean holdout": holdout_features,
        "Missing inputs": mask_input_values(holdout_features),
        "Numeric noise": add_numeric_noise(holdout_features, training_features),
        "Reduced voice usage": reduce_voice_usage(holdout_features),
    }
    print(f"Training rows: {len(train)} | Holdout rows: {len(holdout)} | Threshold: {THRESHOLD}")
    print(f"Masked cells: {scenarios['Missing inputs'].isna().sum().sum()} / {holdout_features.size}")
    print("| Scenario | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP | Cost |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, features in scenarios.items():
        scores = pipeline.predict_proba(features)[:, churn_column]
        predictions = scores >= THRESHOLD
        print_validation_row(name, labels, predictions, scores)
        if name == "Clean holdout":
            clean_matrix = confusion_matrix(labels, predictions, labels=[0, 1])

    (tn, fp), (fn, tp) = clean_matrix
    print("\n| Actual / Predicted | Stayed (0) | Churned (1) |")
    print("| --- | ---: | ---: |")
    print(f"| Stayed (0) | {tn} | {fp} |")
    print(f"| Churned (1) | {fn} | {tp} |")

    artifact = {
        "pipeline": pipeline,
        "threshold": THRESHOLD,
        "feature_columns": FEATURES,
        "positive_label": 1,
        "score_method": "predict_proba",
    }
    joblib.dump(artifact, ARTIFACT_PATH, compress=3)
    print(f"\nSaved {ARTIFACT_PATH.name}")


if __name__ == "__main__":
    main()
