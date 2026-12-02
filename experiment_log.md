# Phase 2 experiment log

## Run instructions

From the project root in PowerShell, use Python 3.12:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 split_dataset.py
py -3.12 compare_models.py
```

The split script regenerates `data/split_indices.json` for the source CSV. If the saved split is already present, run only the comparison script after installing dependencies. It checks the CSV SHA-256 against the saved fingerprint and uses only the saved training indices for the audit and cross-validation. Reserve the grouped holdout for final evaluation.

## Trial 1 training audit · Superseded

- **Class imbalance.** Of 2,520 training rows, 2,124 stayed (84.29%) and 396 churned (15.71%). `Churn = 1` is the positive class. The baseline predicts stayed for every row. The Phase 2 comparison uses the original class proportions and default unweighted classifiers.
- **Missingness.** Zero missing values across all 14 training columns after recognizing blank and whitespace-only fields. Imputation still runs inside each pipeline so it can handle missing inputs in later data.
- **Repeated records.** There were 214 extra exact repeats including the label, 226 extra repeats on all source inputs, and 234 extra repeats on the ten selected inputs. The ten inputs formed 2,286 unique profiles, 19 of which had conflicting labels. The CSV has no customer ID to establish whether repeated profiles represent the same person. Trial 1 retained the rows and grouped identical selected input profiles in CV using predictors only.
- **Leakage and redundancy.** `Status` is active for 1,799 stayers and 95 churners, and non-active for 325 stayers and 301 churners. The association warrants a timing check and does not establish leakage on its own. `Age Group` codes 1–5 map one-to-one to `Age` values 15, 25, 30, 45, and 55 in training. The ten retained features and the rationale for each decision are in [the data dictionary](data_dictionary.md).

### Unusual values

The training-only screen counts values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR, where IQR is Q3 − Q1. Categorical fields are reviewed by their documented codes.

| Column | Observed range | Flagged rows |
| --- | ---: | ---: |
| Call Failure | 0–36 | 53 |
| Subscription Length | 3–47 | 227 |
| Charge Amount | 0–10 | 285 |
| Seconds of Use | 0–17,090 | 165 |
| Frequency of use | 0–255 | 102 |
| Frequency of SMS | 0–515 | 282 |
| Distinct Called Numbers | 0–97 | 65 |
| Customer Value | 0–2,165.28 | 100 |

The IQR screen flags unusual values in skewed distributions and ordered bands. The baseline keeps the rows and uses the original values. Six training rows have charge code 10, above the highest band UCI documents. The baseline keeps that observed code as an ordered value pending clarification.

## Trial 1 · Six-model comparison (superseded)

These scores are retained as experiment history. The original row-stratified split shared 67 identical ten-input profiles across partitions, affecting 132 training rows and 88 holdout rows. The grouped split below replaces it.

All six pipelines use the same five shuffled stratified group folds with seed 42. Grouping approximates class balance while keeping repeated profiles together. Each fold fits median imputation and standard scaling on numeric inputs, and most-frequent imputation and one-hot encoding on categorical inputs. Unknown categories are ignored at transform time.

| Model | Settings |
| --- | --- |
| Dummy | Most frequent |
| KNN | 5 neighbors, uniform weights, Euclidean distance |
| Logistic Regression | L2 penalty, C = 1, LBFGS, at most 1,000 iterations |
| Decision Tree | Gini criterion, unlimited depth, seed 42 |
| Random Forest | 100 trees, Gini criterion, square-root feature sampling, seed 42 |
| SVM | RBF kernel, C = 1, gamma = scale |

Other settings use the pinned scikit-learn defaults. No hyperparameter search, threshold tuning, or resampling was performed.

The five validation folds contain 488, 513, 488, 517, and 514 rows, with 69, 78, 85, 76, and 88 churners, respectively. The run used Python 3.12.16 and the package versions in `requirements.txt`.

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| KNN | 0.828 ± 0.028 | 0.774 ± 0.049 | 0.799 ± 0.030 | 0.965 ± 0.014 |
| Logistic Regression | 0.877 ± 0.039 | 0.448 ± 0.038 | 0.592 ± 0.031 | 0.932 ± 0.008 |
| Decision Tree | 0.769 ± 0.042 | 0.741 ± 0.056 | 0.752 ± 0.026 | 0.865 ± 0.023 |
| Random Forest | 0.876 ± 0.023 | 0.768 ± 0.041 | 0.818 ± 0.030 | 0.983 ± 0.007 |
| SVM | 0.924 ± 0.011 | 0.462 ± 0.053 | 0.615 ± 0.046 | 0.950 ± 0.011 |

### Reading the table

Each value is the mean ± standard deviation across the five validation folds. Precision is the share of predicted churners who left. Recall is the share of actual churners the classifier caught. F1 is the harmonic mean of precision and recall. These three metrics use each classifier's standard predictions. ROC-AUC measures how well a model ranks churners ahead of stayers across thresholds, using probabilities or the SVM decision score. A constant ranking scores 0.500. Precision is reported as zero when a model predicts no churners.

Random Forest had the highest mean F1 and ROC-AUC. KNN had the highest mean recall, and SVM had the highest mean precision while catching fewer than half of churners. These are training-partition CV results.

### Failed trials and setup notes

All six model trials completed across all five folds. The initial environment setup attempts failed because the `py` launcher had no registered interpreter, the default package-index attempt did not find scikit-learn in the sandbox, and a temporary install location was inaccessible to the verification process. The recorded run used bundled Python and an isolated workspace install from PyPI. Joblib fell back to logical core detection on Windows and completed the run.

## Trial 2 · Revised grouped split

The split groups rows by the exact raw CSV values of the ten retained inputs. Churn labels guide stratification. They have no role in defining the groups. All rows and labels are preserved, including mixed-label groups. The split uses five shuffled stratified group folds with seed 42 and chooses the fold whose stayed and churned row fractions are closest to 20% of their respective totals, based on the sum of absolute deviations. Ties use the earliest fold. This choice uses only counts and group membership.

Fold 2 was selected. All 3,150 rows are assigned exactly once, with zero overlapping profiles. The saved indices are zero-based, with index 0 referring to the first data row after the header. The JSON records the source path and SHA-256 fingerprint alongside the split settings.

| Partition | Rows | Stayed | Churned | Churn rate |
| --- | ---: | ---: | ---: | ---: |
| Full CSV | 3,150 | 2,655 | 495 | 15.71% |
| Training | 2,514 | 2,118 | 396 | 15.75% |
| Holdout | 636 | 537 | 99 | 15.57% |

The holdout is 20.19% of the source rows. It was reserved after the split and was excluded from the rerun.

### Revised training audit

- **Missingness.** Zero missing values across all 14 columns. Fold-local imputation remains in the pipelines.
- **Class imbalance.** The positive class remains `Churn = 1` at 15.75% of the training rows. Class weights and sampling settings are unchanged.
- **Repeated records.** There are 239 extra exact repeats including the label, 250 extra repeats on all source inputs, and 258 extra repeats on the selected inputs. The ten selected inputs form 2,256 training profiles, including 17 with conflicting labels. CV keeps matching profiles in the same fold.
- **Leakage and redundancy.** Active `Status` appears for 1,790 stayers and 99 churners. Non-active status appears for 328 stayers and 297 churners. The snapshot timing is still unclear. `Age Group` codes 1–5 still map one-to-one to `Age` values 15, 25, 30, 45, and 55. The ten inputs and all inclusion decisions in the [data dictionary](data_dictionary.md) still apply.
- **Feature types.** Modeling uses seven numeric inputs, including the ordered charge band, and three categorical inputs (complaint flag, age group, and tariff plan). The categorical columns are integer-coded in the CSV.

| Numeric field screened | Observed range | Rows outside 1.5 × IQR fences |
| --- | ---: | ---: |
| Call Failure | 0–35 | 32 |
| Subscription Length | 3–47 | 218 |
| Charge Amount | 0–10 | 296 |
| Seconds of Use | 0–16,980 | 165 |
| Frequency of use | 0–254 | 99 |
| Frequency of SMS | 0–522 | 313 |
| Distinct Called Numbers | 0–97 | 57 |
| Customer Value | 0–2,165.28 | 97 |

Flagged values are kept. Five training rows use the undocumented charge code 10.

### Revised cross-validation results

The six pipelines use the same model and preprocessing settings as Trial 1. They share five stratified group folds with seed 42 on the revised training rows. The validation folds have 512, 502, 496, 501, and 503 rows, with 70, 80, 85, 91, and 70 churners, respectively. The run used Python 3.12.16 and the pinned packages in `requirements.txt`. All six models completed all folds.

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| KNN | 0.818 ± 0.053 | 0.771 ± 0.053 | 0.793 ± 0.049 | 0.958 ± 0.009 |
| Logistic Regression | 0.828 ± 0.080 | 0.412 ± 0.059 | 0.550 ± 0.071 | 0.926 ± 0.008 |
| Decision Tree | 0.764 ± 0.059 | 0.743 ± 0.078 | 0.752 ± 0.062 | 0.879 ± 0.033 |
| Random Forest | 0.856 ± 0.043 | 0.740 ± 0.061 | 0.793 ± 0.048 | 0.979 ± 0.004 |
| SVM | 0.936 ± 0.026 | 0.458 ± 0.058 | 0.612 ± 0.054 | 0.944 ± 0.023 |

At the displayed precision, KNN and Random Forest both have mean F1 of 0.793. KNN has the highest mean recall, Random Forest has the highest mean ROC-AUC, and SVM has the highest mean precision. These results supersede Trial 1. The new holdout remains reserved for final evaluation.

## Phase 3 · NumPy KNN verification

From the project root in PowerShell, with the pinned requirements installed:

```powershell
py -3.12 verify_knn.py
```

`KNNClassifier(k=5)` accepts any positive integer `k` up to the number of fitted rows. For each query it computes the square root of the sum of squared feature differences, takes the `k` nearest rows, and gives each neighbor one vote. Equal computed distances are ordered by the original fit row order. When classes receive the same number of votes, the smallest sorted label wins.

### Hand example

Fit rows at coordinates 0, 2, 5, and 9 have labels 0, 0, 1, and 1. Both implementations see these same one-dimensional values directly.

| Query | Distances in fit row order | Three nearest labels | Expected prediction |
| --- | --- | --- | ---: |
| 1 | 1, 1, 4, 8 | 0, 0, 1 | 0 |
| 8 | 8, 6, 3, 1 | 1, 1, 0 | 1 |

The tie check uses fit coordinates 0 and 2 with labels 1 and 0. Query 1 is one unit from both. With `k=2`, their votes tie and the prediction is 0. With `k=1`, the NumPy implementation selects the earlier fit row and predicts 1.

### Grouped validation fold

The script reuses the first of the five Phase 2 stratified group validation folds (seed 42). It fits the Phase 2 preprocessor on the 2,002 fit rows and uses that same fitted transform for the 512 validation rows. Both classifiers receive the same transformed fit and validation arrays, with `k=5`, Euclidean distance, and uniform voting. The 636 holdout rows remain reserved.

| Check | k | Matching predictions | Agreement |
| --- | ---: | ---: | ---: |
| Hand example | 3 | 2/2 | 100.00% |
| Hand vote tie | 2 | 1/1 | 100.00% |
| Grouped validation fold 1 | 5 | 512/512 | 100.00% |

Both classifiers matched the hand calculations. There were zero prediction differences in the grouped fold. Scikit-learn can select a different neighbor when equal distances straddle the cutoff, so exact agreement depends on which neighbors get to vote in that case. The separate NumPy cutoff check passed.

## Phase 4 · Model and threshold selection

Run from the project root in PowerShell with the pinned requirements installed:

```powershell
py -3.12 model_selection.py
```

All candidates use the same five shuffled stratified group folds (seed 42) on the 2,514 saved training rows. Grouping uses all ten eligible raw inputs, including when a classifier uses fewer inputs. All preprocessing and feature selection are fitted on each fold's fit rows. The 636 holdout rows remain reserved for Phase 5.

### Experiment settings

- **Scaling.** Compare KNN with `k=5`, uniform voting, and Euclidean distance (Minkowski with `p=2`) with and without `StandardScaler`. Both versions still use median imputation for numeric inputs and most-frequent imputation and one-hot encoding for categoricals.
- **Feature selection.** Compare scaled KNN with `k=5` using all ten inputs against the same classifier using the top six original inputs. Rank inputs by the ANOVA F statistic between each processed feature and the binary churn label in the fit rows. For a one-hot encoded input, use its highest individual indicator score and retain all its indicators if selected. Constant columns receive zero. Ties follow the original feature order. The subset is learned separately in each fold.
- **Tuning.** Compare scaled KNN with `k` of 1, 3, 5, 11, and 21 and Random Forest with `max_depth` of 3, 6, 12, and unlimited. These candidates use all ten inputs. Each forest uses 100 trees, seed 42, and the pinned scikit-learn defaults for other settings.
- **Cost assumption.** An unnecessary outreach (false positive) costs 1 unit and a missed churner (false negative) costs 5 units. These are illustrative relative weights. The objective assigns zero penalty to correct decisions and assumes no outreach capacity limit.

### Fit versus validation

These are unweighted means of five fold scores using the default class decision. The next table pools one out-of-fold prediction per row, so pooled F1 and AUC can differ from the fold means.

| Candidate | Fit F1 | Validation F1 | Fit AUC | Validation AUC |
| --- | ---: | ---: | ---: | ---: |
| KNN k=5, scaled | 0.859 | 0.793 | 0.989 | 0.958 |
| KNN k=5, unscaled | 0.607 | 0.414 | 0.932 | 0.797 |
| KNN k=5, scaled, top 6 | 0.793 | 0.749 | 0.982 | 0.935 |
| KNN k=1, scaled | 0.955 | 0.784 | 0.980 | 0.875 |
| KNN k=3, scaled | 0.890 | 0.790 | 0.992 | 0.934 |
| KNN k=11, scaled | 0.817 | 0.759 | 0.983 | 0.965 |
| KNN k=21, scaled | 0.754 | 0.720 | 0.974 | 0.959 |
| Random Forest depth=3 | 0.531 | 0.520 | 0.926 | 0.914 |
| Random Forest depth=6 | 0.750 | 0.666 | 0.974 | 0.949 |
| Random Forest depth=12 | 0.954 | 0.768 | 0.999 | 0.979 |
| Random Forest depth=None | 0.964 | 0.793 | 0.999 | 0.979 |

- **Scaling.** Scaling raised mean validation F1 from 0.414 to 0.793 and mean validation ROC-AUC from 0.797 to 0.958. Without scaling, large-unit inputs such as seconds of use can dominate Euclidean distance. On the pooled validation rows, scaling reduced missed churners from 257 to 89 and false flags from 137 to 68.
- **Subset.** Each of the five folds independently selected the same six inputs: `Complains`, `Frequency of use`, `Seconds of Use`, `Distinct Called Numbers`, `Frequency of SMS`, and `Charge  Amount`. Keeping all ten improved mean validation F1 (0.793 versus 0.749) and AUC (0.958 versus 0.935).
- **KNN tuning.** At `k=1`, fit F1 was 0.955 while validation F1 was 0.784, and validation AUC fell to 0.875. The large gap is consistent with overfitting. Fit rows also serve as their own neighbors, which makes the fit scores optimistic. At `k=21`, fit and validation F1 both fell compared with `k=5`, which is consistent with oversmoothing at the default decision rule. Validation AUC stayed close, so evidence of underfitting across thresholds is weaker.
- **Forest tuning.** Depth 3 had low fit and validation F1 and lower AUC in both partitions of the folds, consistent with underfitting. Deeper trees widened the fit–validation gap. Even so, validation performance improved with depth in this grid, so the gap alone does not show that capping depth improved generalization.

### Pooled out-of-fold metrics at the default decision

The positive class is `Churn=1`. For the default decision, scores strictly above 0.5 predict churn, with exact ties assigned to class 0. The validation confusion matrices are shown as TN, FP, FN, TP. Cost is `FP + 5 × FN`.

| Candidate | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KNN k=5, scaled | 0.819 | 0.775 | 0.796 | 0.958 | 2050 | 68 | 89 | 307 | 513 |
| KNN k=5, unscaled | 0.504 | 0.351 | 0.414 | 0.793 | 1981 | 137 | 257 | 139 | 1422 |
| KNN k=5, scaled, top 6 | 0.776 | 0.725 | 0.749 | 0.935 | 2035 | 83 | 109 | 287 | 628 |
| KNN k=1, scaled | 0.774 | 0.795 | 0.785 | 0.876 | 2026 | 92 | 81 | 315 | 497 |
| KNN k=3, scaled | 0.810 | 0.775 | 0.792 | 0.935 | 2046 | 72 | 89 | 307 | 517 |
| KNN k=11, scaled | 0.829 | 0.710 | 0.765 | 0.965 | 2060 | 58 | 115 | 281 | 633 |
| KNN k=21, scaled | 0.840 | 0.636 | 0.724 | 0.959 | 2070 | 48 | 144 | 252 | 768 |
| Random Forest depth=3 | 0.919 | 0.374 | 0.531 | 0.912 | 2105 | 13 | 248 | 148 | 1253 |
| Random Forest depth=6 | 0.816 | 0.571 | 0.672 | 0.949 | 2067 | 51 | 170 | 226 | 901 |
| Random Forest depth=12 | 0.844 | 0.712 | 0.773 | 0.979 | 2066 | 52 | 114 | 282 | 622 |
| Random Forest depth=None | 0.858 | 0.745 | 0.797 | 0.979 | 2069 | 49 | 101 | 295 | 554 |

### Threshold and pipeline choice

For each candidate, test every distinct out-of-fold churn score as an inclusive threshold, plus the all-negative decision. Minimize the assumed cost, break ties by fewer missed churners, and then take the higher threshold within the candidate. Across candidates, break remaining cost and missed-churn ties by higher pooled ROC-AUC. The same CV predictions guide model and threshold selection, so these metrics describe the selection run and can be optimistic. Phase 5 will use the reserved holdout for the final evaluation.

| Candidate | Threshold | Cost | FN |
| --- | ---: | ---: | ---: |
| KNN k=5, scaled | 0.2 | 338 | 18 |
| KNN k=5, unscaled | 0.2 | 1020 | 58 |
| KNN k=5, scaled, top 6 | 0.2 | 466 | 29 |
| KNN k=1, scaled | 1.0 | 497 | 81 |
| KNN k=3, scaled | 0.3333333333333333 | 362 | 36 |
| KNN k=11, scaled | 0.18181818181818182 | 353 | 19 |
| KNN k=21, scaled | 0.23809523809523808 | 378 | 29 |
| Random Forest depth=3 | 0.1821961628003209 | 695 | 90 |
| Random Forest depth=6 | 0.13022683893826248 | 547 | 35 |
| Random Forest depth=12 | 0.2188690840235245 | 231 | 18 |
| Random Forest depth=None | 0.23 | 226 | 20 |

**Selected pipeline.** Use `candidate_pipelines()["Random Forest depth=None"]` from `model_selection.py`. It uses all ten eligible inputs, no feature selector, seven median-imputed and standardized numeric inputs, and three most-frequent-imputed, one-hot encoded categorical inputs. The forest has 100 trees, unlimited depth, Gini splits, square-root feature sampling, bootstrap sampling, no class weighting, and `random_state=42`. Use the `predict_proba` score for class `1` and predict churn when the score is **at least 0.23**. This score is the model's probability estimate and was not separately calibrated.

| Decision for selected forest | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 0.858 | 0.745 | 0.797 | 0.979 | 2069 | 49 | 101 | 295 | 554 |
| Threshold 0.23 | 0.749 | 0.949 | 0.837 | 0.979 | 1992 | 126 | 20 | 376 | 226 |

Under the assumed costs, the threshold trades 77 extra false alarms for 81 fewer missed churners. ROC-AUC is unchanged because the ranking scores are unchanged.

**Failed trials and reproducibility.** All 11 candidates completed all five folds with the pinned dependencies on Python 3.12.16. A rerun initially returned slightly different KNN metrics under a different thread configuration. The script now limits native thread pools to one thread during scoring, and the tables record that run. The forest and its selected threshold were unchanged.

## Phase 5 · Final holdout evaluation

Run from the project root in PowerShell with the pinned requirements installed:

```powershell
py -3.12 evaluate_model.py
```

The saved grouped split supplies 2,514 fit rows and 636 holdout rows (537 stayed and 99 churned). The loader checks the source CSV SHA-256 against the split before using the saved indices. The pipeline is fitted once on all fit rows using the exact Phase 4 Random Forest candidate: 100 trees, unlimited depth, Gini splits, square-root feature sampling, bootstrap sampling, no class weights, and seed 42. It retains all ten inputs and reuses the Phase 4 preprocessing, with no feature selector. Churn is flagged when the class-1 `predict_proba` score is at least **0.23**. The same fitted pipeline and threshold are used for every check.

### Robustness settings

Each scenario starts from the original holdout inputs and preserves all 636 labels. Perturbations are independent across scenarios.

- **Missing inputs.** NumPy seed 42 uniformly masks 636 of 6,360 input cells (10%) without replacement across all ten inputs. The saved training medians and modes fill the missing numeric and categorical values.
- **Numeric noise.** NumPy seed 43 adds independent zero-mean Gaussian noise to the seven numeric inputs. Its standard deviation is 10% of the respective input's population standard deviation in training. Values are rounded back to integers and floored at zero. Charge codes are also capped at the highest training code (10). Categorical inputs remain as recorded.
- **Reduced voice usage.** Simulate a systematic decline in measured voice activity by halving `Seconds of Use`, `Frequency of use`, and `Distinct Called Numbers` for every holdout row, rounding down. Remaining inputs and labels stay as recorded.

The cost remains illustrative, at five units per missed churner and one per unnecessary outreach. A false positive is a stayer flagged for outreach, which can consume staff time, an incentive, or a limited contact slot. A false negative is a churner who receives no flag, which can leave the team without a chance to intervene.

### Results on the holdout

Precision, recall, and F1 use the frozen decision threshold. ROC-AUC uses the underlying class-1 scores. Cost is `5 × FN + FP`.

| Scenario | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean holdout | 0.808 | 0.980 | 0.886 | 0.992 | 514 | 23 | 2 | 97 | 33 |
| Missing inputs | 0.709 | 0.960 | 0.815 | 0.984 | 498 | 39 | 4 | 95 | 59 |
| Numeric noise | 0.746 | 0.949 | 0.836 | 0.985 | 505 | 32 | 5 | 94 | 57 |
| Reduced voice usage | 0.432 | 0.899 | 0.584 | 0.945 | 420 | 117 | 10 | 89 | 167 |

Clean confusion matrix with actual labels as rows and predicted labels as columns:

| Actual / Predicted | Stayed (0) | Churned (1) |
| --- | ---: | ---: |
| Stayed (0) | 514 | 23 |
| Churned (1) | 2 | 97 |

- **Clean.** The pipeline flagged 97 of 99 churners and 23 of 537 stayers, for 33 cost units.
- **Missing inputs.** Compared with the clean holdout, there were 16 more false positives and two more false negatives. F1 fell from 0.886 to 0.815, and cost rose from 33 to 59.
- **Numeric noise.** There were nine more false positives and three more false negatives. F1 fell to 0.836, and cost rose to 57.
- **Reduced voice usage.** There were 94 more false positives and eight more false negatives. F1 fell to 0.584, and cost rose to 167. The model flagged substantially more stayers in this scenario, which could stretch outreach capacity.

### Saved model

`churn_random_forest.joblib` contains the fitted `pipeline`, inclusive `threshold` (0.23), `feature_columns` in expected order, `positive_label` (1), and `score_method` (`predict_proba`). The future app can pass raw inputs to the saved pipeline using the exact feature headers. The run used Python 3.12.16 with the pinned requirements. All four evaluations completed.
