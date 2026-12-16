# Customer Churn Prediction
## A machine learning decision-support system for retention outreach

An-Najah National University · Computer Engineering · Data Mining and Machine Learning

Team: Raya Barakat; Insherah Dwikat

University IDs: Raya Barakat — 12217279 · Insherah Dwikat — 12217332

Project attribution and AI assistance are documented on the final page.

### Abstract

A telecom retention team has a three-month window to decide whom to contact. This project evaluates whether nine months of customer activity can support that decision. It uses 3,150 records from the UCI Iranian Churn dataset, reserves 636 records by customer profile, and compares five classifiers with a majority baseline using the remaining 2,514 records. Training and validation folds keep identical profiles together. A 100-tree Random Forest ranked churners well and achieved the lowest validation error cost among eleven tuned configurations. When one missed churner counted as five unnecessary contacts, lowering the decision boundary from the forest’s default rule to an inclusive 0.23 reduced pooled validation cost from 554 to 226. A Streamlit form applies this rule to one customer at a time. In a reporting-only simulation on the previously evaluated holdout, halving measured voice activity raised false flags from 23 to 117. The results support a human-reviewed prototype and identify the need for local validation before operational use.

### 1. Problem and engineering objective

The prediction target is whether a customer will have left by the end of month 12. The intended user is a retention analyst working at the end of month 9. A positive decision adds a customer to the list for possible outreach. Staff still decide whether a call or offer is appropriate. The labels record churn, so the model can learn who tends to leave. Estimating who would stay because of a call would require intervention data.

The two errors have different consequences. An unnecessary call uses staff time and may inconvenience a customer. Missing someone who leaves loses an opportunity to intervene. The study therefore evaluates ranking, the errors at a specific decision boundary, and sensitivity to changes in input data. The cost units are illustrative. Neither retention revenue nor actual intervention costs appear in the dataset.

CRISP-DM guides this project: business understanding (Section 1), data understanding (Section 2), data preparation (Section 3), modeling (Sections 4 and 5), evaluation (Sections 6-8), and deployment of a prototype (Section 9).

<!-- pagebreak -->

## 2. Dataset and data understanding

UCI describes records from one Iranian telecom company, with predictors aggregated over the first nine months and churn recorded at month 12. The local CSV contains 13 source predictors and a binary target. Of the 3,150 records, 495 have label 1. The file supplies no customer identifier. This prevents distinguishing repeated observations of a person from different people with the same measured profile. [UCI dataset and documentation](https://doi.org/10.24432/C5JW3Z)

**Table 1. Ten retained inputs and their treatment**

| Inputs | Meaning at the scoring cutoff | Treatment |
| --- | --- | --- |
| Call Failure, Subscription Length | Failed calls and tenure in months | Numeric |
| Charge Amount | Ordered charge band, observed 0–10 | Numeric |
| Seconds of Use, Frequency of use | Call duration and call count | Numeric |
| Frequency of SMS, Distinct Called Numbers | SMS count and recorded distinct calling activity | Numeric |
| Complains, Tariff Plan | Complaint flag and plan type | Categorical |
| Age Group | Source age band, codes 1–5 | Categorical |

Table 1 distinguishes quantities with meaningful differences in units from category codes. One-hot encoding age group avoids assuming equal spacing between undocumented age bands. The CSV uses doubled spaces in several names. The pipeline and form preserve those headers.

Training rows contained 2,118 stayers and 396 churners. Predicting “stayed” for everyone would therefore yield 84.25% accuracy with zero churn recall. The training audit found zero missing cells across all 14 columns. There were 2,256 unique ten-input profiles and 258 repeated rows beyond their first occurrence. Seventeen profiles had both labels, which limits how well any deterministic rule using only these inputs can separate outcomes.

The training-only outlier screen used the interval from Q1 − 1.5 × IQR to Q3 + 1.5 × IQR. It flagged 313 SMS counts and 165 call durations. A high usage count can describe a genuine customer, and these rows were retained. Five training rows used charge code 10, above UCI’s highest documented band of 9. The system accepts the observed code while leaving its meaning unresolved. See the seven numerical summaries in results/training_feature_outliers.csv and field definitions in data_dictionary.md.

<!-- pagebreak -->

## 3. Preprocessing and leakage prevention

The first row-stratified trial allowed 67 identical profiles to appear on both sides of the split. An estimator could then match a validation example to an identical training vector. The revised split uses the complete ten-input profile as the group. Labels guide stratification only. Of five candidate folds generated with seed 42, fold 2 came closest to holding out 20% of each class by the sum of the absolute deviations. This choice used no model scores. Saved indices allocate every source row once, with zero shared profiles. The source fingerprint normalizes CRLF line endings so Windows and Unix checkouts agree.

The 636-row holdout contains 537 stayers and 99 churners. All experiments that choose a model, input set or threshold use the other 2,514 rows. Five new stratified group folds on those rows give validation sizes of 512, 502, 496, 501 and 503, with 70, 80, 85, 91 and 70 churners respectively. Each training row receives one out-of-fold (OOF) prediction per classifier. Grouping protects identical measured profiles. Without identifiers or actual timestamps it cannot enforce a customer-level or future-period split.

Three fields were excluded before comparison. Status may reflect inactivity close to the outcome, and its snapshot timing is ambiguous. Age maps one-to-one to the retained age band in training. Customer Value has an undocumented derivation and cutoff. No result depends on including those fields. Tenure still needs confirmation that it was calculated at the intended observation date.

For each fold, a fresh pipeline learns numeric medians, means and scales from its fit rows. It learns category modes and one-hot categories from the same rows, then transforms the validation inputs with those fitted parameters. The raw numeric experiment bypasses only standardization. The optional supervised selector follows preprocessing in the pipeline and learns its ranking using only the fit labels. The saved final forest includes its own fitted preprocessor. [Scikit-learn composite estimators](https://scikit-learn.org/1.6/modules/compose.html)

### 4. Models and NumPy verification

The majority baseline always predicts the most frequent class. Logistic regression fits a linear log-odds function. A Gini decision tree makes successive splits to create purer groups. The forest averages class scores over 100 bootstrap trees with random feature subsets. An RBF support vector machine (SVM) learns a nonlinear boundary. K-nearest neighbors (KNN) predicts by the labels of nearby fit rows in the transformed space.

The independent NumPy KNN calculates Euclidean distances, takes the first k rows in stable sorted order, and counts their labels. A vote tie goes to the smallest label. Against scikit-learn it agreed on two hand-calculated queries and all 512 predictions in grouped fold 1 at k = 5. Some equally distant boundary neighbors differed between implementations. Their votes gave the same final labels on this fold. This is a correctness check on the tested examples, separate from predictive performance.

<!-- pagebreak -->

## 5. Controlled experiments and model capacity

Each comparison used the same five validation folds. Table 2 reports the arithmetic mean of the five F1 scores evaluated on fit rows and on validation rows. A fit score measures how closely a model describes data supplied to it. The validation column measures performance on profiles withheld from that fold’s fit. The forest rows use all ten inputs.

**Table 2. Fit versus validation F1 for selected candidate settings**

| Candidate | Fit F1 | Validation F1 | Validation AUC |
| --- | ---: | ---: | ---: |
| KNN, k=5, raw numeric inputs | 0.607 | 0.414 | 0.797 |
| KNN, k=5, scaled, all ten | 0.859 | 0.793 | 0.958 |
| KNN, k=5, scaled, selected six | 0.793 | 0.749 | 0.935 |
| KNN, k=1, scaled | 0.955 | 0.784 | 0.875 |
| KNN, k=21, scaled | 0.755 | 0.720 | 0.959 |
| Forest, depth 3 | 0.531 | 0.520 | 0.914 |
| Forest, depth 12 | 0.954 | 0.768 | 0.979 |
| Forest, unlimited depth | 0.964 | 0.793 | 0.979 |

Raw seconds can dominate Euclidean distance because their numeric range greatly exceeds those of many other inputs. Scaling raised validation F1 by 0.379 at k=5. Selecting six original inputs by fit-fold ANOVA F scores reduced F1 by 0.044. For an encoded category, its strongest indicator determines its rank and all its indicators are retained together. A strong individual association need not capture information that becomes useful in combination with other variables.

![Forest training and validation curves](results/figures/random_forest_depth_training_validation.png)

**Figure 1. Forest F1 across four depth settings.** The depth-3 forest fits poorly even on its fit rows, consistent with underfitting. Deeper trees widen the fit–validation gap, although validation F1 also improves on this grid. KNN at k=1 shows a similar generalization gap because fit observations can be their own neighbors. At k=21, votes become smoother and default-rule recall declines. The full eleven settings are in results/tuning_experiments.csv.

<!-- pagebreak -->

## 6. Classifier comparison and error analysis

**Table 3. Pooled OOF results at each classifier’s standard decision rule**

| Model | Precision | Recall | F1 | AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | 0.000 | 0.000 | 0.000 | 0.500 | 2118 | 0 | 396 | 0 |
| KNN | 0.819 | 0.775 | 0.796 | 0.958 | 2050 | 68 | 89 | 307 |
| Logistic | 0.838 | 0.417 | 0.556 | 0.926 | 2086 | 32 | 231 | 165 |
| Tree | 0.767 | 0.750 | 0.759 | 0.881 | 2028 | 90 | 99 | 297 |
| Forest | 0.858 | 0.745 | 0.797 | 0.979 | 2069 | 49 | 101 | 295 |
| RBF SVM | 0.934 | 0.462 | 0.618 | 0.945 | 2105 | 13 | 213 | 183 |

Table 3 pools one validation prediction per training row. TN and TP count correct stayed and churned decisions. Precision measures how often a flagged customer churned, recall measures how many churners were caught, and F1 balances the two. ROC-AUC measures ranking over thresholds. SVM AUC uses the continuous decision margin. For other models the ranking uses the class-1 score. Precision is assigned zero when the baseline makes no positive predictions.

KNN and the forest had similar default-rule F1. The SVM gave only 13 false flags but missed 213 churners. The forest ranked churners best by pooled AUC, making it a promising candidate for a lower threshold. Its selection ultimately depended on comparing achievable validation costs across the tuned candidates.

Fold means and pooled metrics answer different questions. The forest’s unweighted mean validation F1 was 0.793 with a population standard deviation of 0.048 across folds. Its pooled F1 was 0.797. Averaging five F1 values differs from computing one F1 using their summed confusion counts. Likewise a pooled AUC can compare scores from different fitted folds. Neither number is the holdout result.

![OOF ROC curves by classifier](results/figures/grouped_cv_oof_roc_curves.png)

**Figure 2. ROC curves from pooled training-partition OOF scores.** The forest retrieves more churners at low false-positive rates than most alternatives. The diagonal majority baseline gives equal scores to all customers. The curves compare ranking, while the outreach policy requires a single operating point.

<!-- pagebreak -->

## 7. Cost-sensitive threshold selection

The decision objective is FP + 5 × FN. It assigns zero error cost to correct decisions. For each of eleven candidates, the search considered every distinct OOF score as an inclusive threshold and included an all-negative option. Cost ties favor fewer misses, then the higher threshold within a candidate. Across candidates the remaining tie-breaker is pooled AUC. The unlimited-depth forest reached the lowest cost, 226, at 0.23. The depth-12 forest reached 231 at its own boundary. The same validation rows informed both model and threshold selection, so the minimum is an optimistic estimate of future costs.

**Table 4. Forest decisions on the same 2,514 OOF scores**

| Decision rule | TN | FP | FN | TP | Assumed cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default, score > 0.50 | 2069 | 49 | 101 | 295 | 554 |
| Inclusive, score ≥ 0.50 | 2069 | 49 | 99 | 297 | 544 |
| Frozen, score ≥ 0.23 | 1992 | 126 | 20 | 376 | 226 |

Two churners scored exactly 0.50. The default forest resolves that tie in favor of class 0, explaining the first two rows. Switching from its default to the frozen rule caught 81 additional churners and added 77 false flags. The reduction was 328 assumed units, or 59.2%. At 0.23 precision was 0.749, recall 0.949 and F1 0.837. The ranking and AUC were unchanged. A lower threshold also increases queue size, from 344 to 502 flagged validation records.

![Validation cost across inclusive thresholds](results/figures/validation_threshold_error_cost.png)

**Figure 3. Validation cost of inclusive forest thresholds.** The marked boundary is the empirically preferred trade-off under the assumed weights. A different cost ratio or a limit on staff capacity could favor a different policy, requiring independent validation.

For scaled KNN at k=21, a score of 5/21 means five neighbors voted for churn. The inclusive rule gave TN=1,880, FP=238, FN=29 and TP=367. Its cost was 238 + 5 × 29 = 383. The historical cost of 378 and 29 misses imply TN=1,885, FP=233, FN=29 and TP=367 on the same class totals. The original ROC-rate method also returned 383 on current scores. A strict cutoff gave cost 430. Neither check reproduced 378. The historical row scores are unavailable, so the source of the five additional false flags remains unknown.

<!-- pagebreak -->

## 8. Robustness on the previously evaluated holdout

The original saved pipeline scored all four scenarios at 0.23, using the same 636 customers and labels in each case. The missing-input scenario masks exactly 636 of 6,360 input cells without replacement. The noise scenario adds independent Gaussian noise with standard deviation equal to 10% of each numeric field’s training standard deviation, then rounds and clips to valid nonnegative values and caps the charge band. The shift scenario halves call seconds, call frequency and distinct called numbers with integer division. These deterministic simulations describe sensitivity to the chosen changes.

**Table 5. Frozen-model holdout results across input conditions**

| Scenario | Precision | Recall | F1 | AUC | FP | FN | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.808 | 0.980 | 0.886 | 0.992 | 23 | 2 | 33 |
| 10% missing cells | 0.709 | 0.960 | 0.815 | 0.984 | 39 | 4 | 59 |
| Numeric noise | 0.746 | 0.949 | 0.836 | 0.985 | 32 | 5 | 57 |
| Voice activity halved | 0.432 | 0.899 | 0.584 | 0.945 | 117 | 10 | 167 |

On clean inputs the confusion matrix contained 514 true negatives, 23 false positives, two false negatives and 97 true positives. Under reduced voice usage, many stayers moved into regions the fitted forest associates with churn. False flags increased by 94, more than the increase from random missing cells or noise. Scores still ranked customers reasonably well (AUC 0.945), yet precision at the fixed boundary fell to 0.432. A ranking can survive a shift while the workload at an existing threshold changes materially.

### 9. Application and operational limitations

Retention staff enter seven numeric fields and three category codes in a Streamlit form. The application checks completeness, whole-number counts, nonnegative values and allowed codes. It passes columns in the saved training order and displays an uncalibrated class-1 score and a recommendation. A verified example scored 0.380 and triggered outreach review. A second scored 0.020 and received no flag. The complete inputs appear in demo_examples.md. The form requires all inputs even though the fitted pipeline can technically impute missing cells.

The regional dataset cannot establish transportability to another provider or time period. Feature timing and charge code 10 require provider clarification. The score has no demonstrated calibration. Neither analyst capacity, causal retention benefit, fairness across age groups nor financial savings was measured. Future evaluation would require dated, representative data and operational costs. The holdout had already been evaluated before this review and served only for reporting.

<!-- pagebreak -->

## 10. Conclusion

The grouped comparison shows why a retention model should be judged against a decision objective. Default-rule KNN and Random Forest achieved almost identical pooled F1 values, yet the forest supplied the lowest validation cost after threshold selection. It caught 376 of 396 validation churners at the cost of 126 unnecessary flags. This is a concrete decision a retention manager can assess against available staff and the relative harm of each error.

The strongest practical limitation came from changing the inputs in a plausible direction. Halving measured voice activity raised holdout cost from 33 to 167 on the same customers. Before using a policy of this kind, an operator would need to verify feature cutoffs and units, establish costs and capacity, and test on a later cohort. A controlled outreach study would be needed to estimate whether acting on the flags actually prevents churn.

### Reproducibility and sources

The seven current CSVs in results/ come from Python 3.12.10 and scikit-learn 1.6.1. The saved OOF predictions cover the six baseline-comparison pipelines, including the forest used for Table 4. Reproducing scores for a tuned KNN such as k=21 requires fitting that candidate on the saved training folds. The separate python314_rerun directory records an earlier environment that produced different folds and could not load the original estimator.

1. UCI Machine Learning Repository. Iranian Churn, dataset 563 (2020). Dataset description, observation window, category codes and CC BY 4.0 license. [Dataset record and DOI](https://doi.org/10.24432/C5JW3Z)
2. Scikit-learn developers. Pipelines and composite estimators. Version 1.6 documentation. [Preprocessing and estimator composition](https://scikit-learn.org/1.6/modules/compose.html)
3. Scikit-learn developers. Model persistence. Version 1.6 documentation. [Persistence and version compatibility](https://scikit-learn.org/1.6/model_persistence.html)
4. Project evidence. See experiment_log.md for trial history, results/model_comparison.csv for aggregate metrics, results/oof_predictions.csv for row-level evidence, and results/holdout_robustness_metrics.csv for frozen-artifact reporting.

### Individual contributions and AI assistance

The confirmed team members are Raya Barakat (University ID: 12217279) and Insherah Dwikat (University ID: 12217332). Raya is attributed through substantive Git commits 7206b37, 5d6fffa, a9ee7f3 and abb9755 for initial setup, data preparation and splitting, NumPy KNN and verification, model work, the initial app and fingerprint correction. Insherah is attributed through substantive commits 270f844, 8df9486, a4e3359 and f5f34f0 for evaluation enhancements, verification and visualization, app refinement, testing, reproducibility, report preparation and submission review. Across all refs, Git records 7 commits for Raya and 14 for Insherah; counts include 3 Raya merge commits and 10 Insherah automated agent-session checkpoint commits, and are not contribution percentages. Merge and checkpoint commits are excluded from personal implementation claims. The students must personally confirm review and defense understanding in the contribution statement.

The project disclosure credits GitHub Copilot with evaluation, plots, tests and documentation. OpenAI ChatGPT assistance in this review was provided through Codex. Codex revised the evaluation command, checked the figures and metrics against project records, tested the two app decisions, and edited the report and defense materials. AI-generated code and prose are included. Any separate ChatGPT use and each student's personal work require student confirmation.
