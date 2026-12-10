# Technical report outline and verified evidence

The completed [technical report](technical_report.md) supersedes this earlier outline. The evidence below is generated from the saved training partition and the frozen model configuration. Values marked **pooled OOF** combine one prediction per training row; fold means are separate. Holdout results are included only as previously used, reporting-only evidence and must not be described as a new or unseen test.

## 1. Problem definition and engineering objective

- Define binary churn prediction, positive label `Churn=1`, and the decision-support user: telecom retention staff prioritizing outreach.
- State the operational decision as a human-reviewed outreach flag, not an automatic account action.
- Describe the illustrative loss `cost = FP + 5 × FN`; acknowledge that the ratio is assumed, not estimated from business data.

## 2. Dataset and data understanding

- Cite UCI Iranian Churn dataset, DOI 10.24432/C5JW3Z, CC BY 4.0; summarize its 3,150 records and 14 source columns.
- Explain the first-nine-month predictor/12-month outcome assumption, ten retained inputs, and excluded `Status`, `Age`, and `Customer Value` in [data_dictionary.md](data_dictionary.md).
- Report training distribution: 2,118 stayers and 396 churners (15.75% churn); all 14 training columns have zero missing values.
- Discuss 258 extra repeated selected-input rows and 17 profiles with conflicting labels; the dataset has no customer identifier.
- Discuss training-only 1.5×IQR outlier counts in [training_feature_outliers.csv](results/training_feature_outliers.csv). The procedure flags unusual observations, not necessarily erroneous ones.

## 3. Preprocessing and leakage prevention

- Describe the fingerprinted saved 80/20 grouped split, exact profile grouping, zero train/holdout profile overlap, and unchanged holdout indices.
- Report five training folds with validation sizes/churn counts: (512,70), (502,80), (496,85), (501,91), (503,70). No duplicate profiles cross folds.
- Explain that numeric median imputation/scaling, categorical mode imputation/one-hot encoding, and optional feature selection are fitted inside each fold's pipeline.
- Explain exclusions and timing uncertainties; notably `Status` is strongly associated with churn but its snapshot timing is unresolved, so it remains excluded.

## 4. Model implementation and NumPy KNN verification

- Describe the NumPy KNN Euclidean distance, uniform vote, stable fit-row order for equal-distance neighbors, and smallest-label tie resolution.
- Compare it with scikit-learn on the hand examples and the current grouped validation fold. The pinned run matched all 512 validation predictions; although 83 queries had tied cutoff distances and 37 had different neighbor sets, none changed the predictions. Tie behavior is described without forcing identical neighbor ordering.
- Cite [verify_knn.py](verify_knn.py), [knn.py](knn.py), and the verification section in [experiment_log.md](experiment_log.md).

## 5. Controlled experiments

- Compare the six classifiers (majority baseline, KNN, logistic regression, decision tree, Random Forest, RBF SVM) using identical grouped folds.
- Raw versus scaled KNN (`k=5`): fold-mean F1 was 0.414 unscaled and 0.793 scaled; fold-mean ROC-AUC was 0.797 and 0.958. Large-unit numerical features can dominate unscaled Euclidean distances.
- All ten versus selected six inputs: fold-mean F1 was 0.793 versus 0.749; selected features did not improve this run.
- Demonstrate capacity effects: Random Forest depth 3 had fit/validation fold-mean F1 0.531/0.520; unlimited depth had 0.964/0.793. KNN `k=1` had fit/validation F1 0.955/0.784 and validation AUC 0.875, while `k=21` had 0.755/0.720 F1. Explain that training fit scores are optimistic, especially for `k=1`.
- Include [tuning_experiments.csv](results/tuning_experiments.csv) and figures [KNN scaled/raw](results/figures/knn_scaled_vs_unscaled.png), [all/selected inputs](results/figures/knn_all_vs_selected_features.png), [KNN k grid](results/figures/knn_k_training_validation.png), and [forest depth grid](results/figures/random_forest_depth_training_validation.png).

## 6. Model evaluation and threshold selection

Use the pooled out-of-fold table below and provide fold-average results separately. Final results were reproduced with the pinned Python 3.12.10 environment, including NumPy 2.2.6, pandas 3.0.1, and scikit-learn 1.6.1. The earlier Python 3.14 results are archived separately under `results/python314_rerun/`.

| Model | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.000 | 0.000 | 0.000 | 0.500 | 2118 | 0 | 396 | 0 |
| KNN | 0.819 | 0.775 | 0.796 | 0.958 | 2050 | 68 | 89 | 307 |
| Logistic regression | 0.838 | 0.417 | 0.556 | 0.926 | 2086 | 32 | 231 | 165 |
| Decision tree | 0.767 | 0.750 | 0.759 | 0.881 | 2028 | 90 | 99 | 297 |
| Random Forest | 0.858 | 0.745 | 0.797 | 0.979 | 2069 | 49 | 101 | 295 |
| RBF SVM | 0.934 | 0.462 | 0.618 | 0.945 | 2105 | 13 | 213 | 183 |

ROC-AUC uses predicted probabilities where available and `decision_function` for SVM. See [model_comparison.csv](results/model_comparison.csv), [fold_metrics.csv](results/fold_metrics.csv), [oof_predictions.csv](results/oof_predictions.csv), [pooled confusion matrices](results/figures/grouped_cv_oof_confusion_matrices.png), and [ROC curves](results/figures/grouped_cv_oof_roc_curves.png).

The final recorded choice remains a 100-tree unlimited-depth Random Forest with inclusive threshold 0.23. On the reproduced OOF predictions, threshold 0.23 gives TN=1992, FP=126, FN=20, TP=376, precision 0.749, recall 0.949, F1 0.837, and cost 226. At the default 0.5 decision, the same forest had FP=49 and FN=101 (cost 554). Lowering the threshold therefore adds 77 false outreach flags while reducing missed churners by 81 under the assumed costs. The pinned rerun's minimum-cost search selected the same forest at threshold 0.23. The threshold/candidate search shares OOF rows with model comparison and may be optimistic.

## 7. Robustness and error analysis

The following is reporting-only performance of the frozen configuration on the already evaluated holdout. It is not a fresh independent test and did not influence model or threshold selection.

| Scenario | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean holdout | 0.808 | 0.980 | 0.886 | 0.992 | 514 | 23 | 2 | 97 |
| 10% missing input cells | 0.709 | 0.960 | 0.815 | 0.984 | 498 | 39 | 4 | 95 |
| Numeric noise | 0.746 | 0.949 | 0.836 | 0.985 | 505 | 32 | 5 | 94 |
| Reduced voice usage | 0.432 | 0.899 | 0.584 | 0.945 | 420 | 117 | 10 | 89 |

Reduced voice usage caused the largest deterioration and more than quadrupled false positives compared with clean holdout. Missingness and noise were deterministic simulations; neither estimates real deployment drift. Cite [holdout_robustness_metrics.csv](results/holdout_robustness_metrics.csv), [frozen confusion matrix](results/figures/holdout_frozen_model_confusion.png), and [scenario plot](results/figures/holdout_robustness_scenarios.png).

## 8. Decision-support application

- Describe the ten-input Streamlit form, strict feature ordering, complete-input requirement, saved preprocessing pipeline, and inclusive 0.23 threshold.
- State that the score is uncalibrated, intended only as an outreach-priority signal, and does not guarantee churn.
- Explain artifact compatibility: scikit-learn persistence is version-sensitive. The saved scikit-learn 1.6.1 artifact failed to load under scikit-learn 1.9.0 but loads and predicts in the verified Python 3.12.10 / scikit-learn 1.6.1 environment.
- Cite [churn_app.py](churn_app.py), [churn_prediction.py](churn_prediction.py), and its unit tests.

## 9. Limitations and conclusion

- Summarize limited population/time coverage, ambiguous field timing and charge code 10, duplicate profiles with label conflicts, hypothetical cost ratio, uncalibrated scores, no capacity or intervention-effectiveness data, and synthetic robustness scenarios.
- Conclude that the prototype supports structured outreach prioritization in the supplied dataset but is not validated for deployment. High accuracy alone is insufficient evidence of reliability.

## 10. References and contribution disclosure

- UCI Machine Learning Repository, [Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0.
- scikit-learn, [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html) and [model persistence](https://scikit-learn.org/stable/model_persistence.html).
- Complete [contribution_statement_template.md](contribution_statement_template.md) using only confirmed contributions and the course's AI-disclosure rules.
