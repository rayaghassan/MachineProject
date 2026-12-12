"""Recompute grouped-CV experiments and create report-ready figures."""

import matplotlib

# This script writes image files and must also work on machines without Tcl/Tk.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

from compare_models import (
    evaluate_classifiers, make_grouped_folds,
    load_training_rows, save_validation_results,
)
from churn_prediction import FROZEN_THRESHOLD
from evaluate_model import holdout_results
from model_selection import run_candidate_experiments
from split_dataset import FEATURES, NUMERIC, PROJECT_DIR, TARGET

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def save_figure(figure, name):
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / name, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_training_distribution(training):
    counts = training[TARGET].value_counts().reindex([0, 1], fill_value=0)
    figure, axis = plt.subplots(figsize=(6, 4))
    bars = axis.bar(["Stayed (0)", "Churned (1)"], counts.values, color=["#4C78A8", "#F58518"])
    axis.set(title="Training-partition class distribution", ylabel="Records")
    for bar, count in zip(bars, counts.values):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(count),
                  ha="center", va="bottom")
    save_figure(figure, "training_class_distribution.png")


def plot_feature_distributions(training):
    figure, axes = plt.subplots(len(NUMERIC), 2, figsize=(12, 3 * len(NUMERIC)))
    rows = []
    for row, name in enumerate(NUMERIC):
        values = training[name].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = int(((values < low) | (values > high)).sum())
        rows.append({
            "feature": name,
            "minimum": values.min(),
            "maximum": values.max(),
            "iqr_outlier_count": outliers,
            "training_rows": len(values),
        })
        axes[row, 0].hist(values, bins=25, color="#4C78A8", edgecolor="white")
        axes[row, 0].set(title=f"{name} distribution", xlabel=name, ylabel="Training records")
        axes[row, 1].boxplot(values, orientation="horizontal", patch_artist=True,
                            boxprops={"facecolor": "#72B7B2"})
        axes[row, 1].set(title=f"{name}: IQR outliers = {outliers}", xlabel=name)
    save_figure(figure, "training_feature_distributions_outliers.png")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "training_feature_outliers.csv", index=False)


def plot_correlation(training):
    correlation = training[NUMERIC].corr()
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(NUMERIC)), NUMERIC, rotation=45, ha="right")
    axis.set_yticks(range(len(NUMERIC)), NUMERIC)
    for row in range(len(NUMERIC)):
        for column in range(len(NUMERIC)):
            axis.text(column, row, f"{correlation.iloc[row, column]:.2f}",
                      ha="center", va="center", fontsize=8)
    axis.set_title("Training-only numerical feature correlation")
    figure.colorbar(image, ax=axis, label="Pearson correlation")
    save_figure(figure, "training_numeric_correlation.png")


def plot_model_comparison(metrics, predictions):
    names = metrics["model"].tolist()
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, metric, title in zip(
        axes.flat,
        ("precision", "recall", "f1", "roc_auc"),
        ("Precision", "Recall", "F1-score", "ROC-AUC"),
    ):
        values = metrics[f"fold_mean_{metric}"]
        errors = metrics[f"fold_std_{metric}"]
        axis.bar(names, values, yerr=errors, capsize=3, color="#4C78A8")
        axis.set(title=f"Grouped CV: {title} (fold mean ± SD)", ylabel=title, ylim=(0, 1.05))
        axis.tick_params(axis="x", labelrotation=25)
    save_figure(figure, "grouped_cv_classifier_metrics.png")

    model_names = metrics["model"].tolist()
    figure, axes = plt.subplots(2, 3, figsize=(11, 7))
    for axis, name in zip(axes.flat, model_names):
        subset = predictions[predictions["model"] == name]
        matrix = confusion_matrix(subset["actual"], subset["predicted"], labels=[0, 1])
        axis.imshow(matrix, cmap="Blues")
        axis.set(title=name, xlabel="Predicted label", ylabel="Actual label",
                 xticks=[0, 1], yticks=[0, 1])
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                          color="white" if matrix[row, column] > matrix.max() / 2 else "black")
    save_figure(figure, "grouped_cv_oof_confusion_matrices.png")

    figure, axis = plt.subplots(figsize=(7, 4.5))
    for name in model_names:
        subset = predictions[predictions["model"] == name]
        fpr, tpr, _ = roc_curve(subset["actual"], subset["score"])
        auc = metrics.loc[metrics["model"] == name, "oof_roc_auc"].iloc[0]
        axis.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(title="Pooled out-of-fold ROC curves", xlabel="False positive rate",
             ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    axis.legend(fontsize=10, loc="lower right")
    save_figure(figure, "grouped_cv_oof_roc_curves.png")


def plot_tuning_experiments(results):
    def bars(names, title, filename):
        figure, axis = plt.subplots(figsize=(7, 4))
        positions = np.arange(2)
        width = 0.36
        axis.bar(
            positions - width / 2,
            [results[names[0]].fold_f1, results[names[0]].train_f1],
            width=width, label=names[0], color="#4C78A8",
        )
        axis.bar(
            positions + width / 2,
            [results[names[1]].fold_f1, results[names[1]].train_f1],
            width=width, label=names[1], color="#F58518",
        )
        axis.set(title=title, ylabel="F1-score", ylim=(0, 1))
        axis.set_xticks(positions, ["Validation fold mean", "Training fit mean"])
        axis.legend()
        save_figure(figure, filename)

    bars(
        ("KNN k=5, scaled", "KNN k=5, unscaled"),
        "KNN: scaled versus raw numerical features",
        "knn_scaled_vs_unscaled.png",
    )
    bars(
        ("KNN k=5, scaled", "KNN k=5, scaled, top 6"),
        "KNN: all ten inputs versus selected six",
        "knn_all_vs_selected_features.png",
    )

    knn_names = ["KNN k=1, scaled", "KNN k=3, scaled", "KNN k=5, scaled",
                 "KNN k=11, scaled", "KNN k=21, scaled"]
    k_values = [1, 3, 5, 11, 21]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(k_values, [results[name].train_f1 for name in knn_names],
              marker="o", label="Training fit F1")
    axis.plot(k_values, [results[name].fold_f1 for name in knn_names],
              marker="o", label="Validation fold-mean F1")
    axis.set(title="KNN fit and validation performance by k", xlabel="Number of neighbors (k)",
             ylabel="F1-score", ylim=(0, 1))
    axis.legend()
    save_figure(figure, "knn_k_training_validation.png")

    depths = [3, 6, 12, None]
    forest_names = [f"Random Forest depth={depth}" for depth in depths]
    figure, axis = plt.subplots(figsize=(7, 4))
    positions = np.arange(len(depths))
    axis.plot(positions, [results[name].train_f1 for name in forest_names],
              marker="o", label="Training fit F1")
    axis.plot(positions, [results[name].fold_f1 for name in forest_names],
              marker="o", label="Validation fold-mean F1")
    axis.set(title="Random Forest fit and validation performance by depth",
             xlabel="Maximum tree depth", ylabel="F1-score", xticks=positions,
             xticklabels=["3", "6", "12", "Unlimited"], ylim=(0, 1))
    axis.legend()
    save_figure(figure, "random_forest_depth_training_validation.png")


def plot_threshold_cost(labels, scores):
    thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1]]
    rows = []
    for threshold in thresholds:
        predictions = scores >= threshold
        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        fp, fn = matrix[0, 1], matrix[1, 0]
        rows.append({
            "threshold": threshold,
            "fp": fp,
            "fn": fn,
            "cost": fp + 5 * fn,
        })
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "threshold_cost.csv", index=False)
    figure, axis = plt.subplots(figsize=(8, 4))
    finite = table[np.isfinite(table["threshold"])]
    axis.plot(finite["threshold"], finite["cost"], color="#4C78A8")
    frozen_predictions = scores >= FROZEN_THRESHOLD
    matrix = confusion_matrix(labels, frozen_predictions, labels=[0, 1])
    fp, fn = matrix[0, 1], matrix[1, 0]
    frozen_cost = int(fp + 5 * fn)
    axis.axvline(FROZEN_THRESHOLD, color="#F58518", linestyle="--",
                 label=f"Frozen threshold {FROZEN_THRESHOLD:g} (cost {frozen_cost})")
    axis.set(title="Out-of-fold threshold and assumed error cost",
             xlabel="Class-1 score threshold", ylabel="False-positive + 5 × false-negative cost")
    axis.legend()
    save_figure(figure, "validation_threshold_error_cost.png")


def reporting_holdout_figures():
    metrics = holdout_results()
    clean = metrics.iloc[0]
    matrix = np.array([[clean.tn, clean.fp], [clean.fn, clean.tp]])
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(matrix, cmap="Blues")
    axis.set(title="Reporting-only holdout: frozen RF configuration, threshold 0.23",
             xlabel="Predicted label", ylabel="Actual label", xticks=[0, 1], yticks=[0, 1])
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                          color="white" if matrix[row, column] > matrix.max() / 2 else "black")
    save_figure(figure, "holdout_frozen_model_confusion.png")

    metrics.to_csv(RESULTS_DIR / "holdout_robustness_metrics.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    positions = np.arange(len(metrics))
    axes[0].bar(positions, metrics["f1"], color="#4C78A8")
    axes[0].set(title="Reporting-only holdout scenario F1", ylabel="F1-score", ylim=(0, 1))
    axes[0].set_xticks(positions, metrics["scenario"], rotation=25)
    axes[1].bar(positions, metrics["fp"] + 5 * metrics["fn"], color="#F58518")
    axes[1].set(title="Reporting-only holdout scenario cost", ylabel="FP + 5 × FN")
    axes[1].set_xticks(positions, metrics["scenario"], rotation=25)
    save_figure(figure, "holdout_robustness_scenarios.png")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_rows()
    plot_training_distribution(training)
    plot_feature_distributions(training)
    plot_correlation(training)

    features, labels = training[FEATURES], training[TARGET]
    folds = make_grouped_folds(features, labels)
    comparison, fold_metrics, predictions = evaluate_classifiers(features, labels, folds)
    save_validation_results(comparison, fold_metrics, predictions)
    plot_model_comparison(comparison, predictions)

    tuning_labels, _, candidates, _ = run_candidate_experiments()
    plot_tuning_experiments(candidates)
    frozen_scores = candidates["Random Forest depth=None"].scores
    plot_threshold_cost(tuning_labels, frozen_scores)
    reporting_holdout_figures()
    print(f"Saved computed metrics and figures under {RESULTS_DIR}.")
    print("Holdout figures report the frozen model configuration only; they are not used for selection.")


if __name__ == "__main__":
    main()
