# Individual practical defense

Start the demonstration with the two profiles in demo_examples.md. Explain when the prediction is made, who uses the flag, and what data would be required to measure the value of a retention call. Then trace one row from its raw inputs to the displayed score.

## Walk through the code

| File | Inputs → outputs | What to explain at the keyboard |
| --- | --- | --- |
| split_dataset.py | Original CSV bytes → split JSON when run explicitly | FEATURES and TARGET define the schema. csv_fingerprint normalizes line endings. main groups exact ten-input tuples and picks the fold closest to 20% of each class. Point to the saved JSON for the defense. |
| compare_models.py | Saved indices and CSV → three validation CSVs | load_saved_partitions checks source and indices. make_grouped_folds creates shared fit/validation positions. make_preprocessor builds the two numeric/categorical branches. evaluate_classifiers fits each pipeline and records predictions by training position. binary_metrics calculates counts and scores. |
| knn.py | Transformed fit features and labels, transformed queries → distances, indices or predicted labels | KNNClassifier.fit stores copies. kneighbors subtracts a query from every fit row, sums squared differences and orders distances. predict counts neighbor labels. No holdout or disk access. |
| verify_knn.py | Toy arrays and first training CV fold → printed library comparison and tie diagnostics | verify_by_hand checks known labels. verify_grouped_fold fits one preprocessor for both classifiers. compare_predictions distinguishes neighbor ordering, membership and class disagreement. |
| model_selection.py | Training rows and shared folds → tuning_experiments.csv and a printed threshold search | make_candidate adds optional SelectInputGroups after preprocessing. evaluate_candidate clones the estimator per fold and returns fit scores plus OOF scores. find_threshold minimizes integer error cost. main compares candidate costs. |
| evaluate_model.py | Original joblib and saved partitions → four reporting rows | holdout_results loads the trained pipeline. mask_input_values, add_numeric_noise and reduce_voice_usage change the inputs while keeping the labels fixed. The default command only reports. The optional fit-copy command fits to training rows and requires a new path. |
| generate_plots.py | Grouped experiments, training inputs and frozen reporting results → results tables and figures | plot_feature_distributions calculates IQR counts, plot_model_comparison draws six confusion matrices and ROC curves, plot_threshold_cost uses inclusive thresholds, and reporting_holdout_figures consumes the same evaluation as the CLI. |
| churn_prediction.py | Ten raw named values plus saved artifact → score and Boolean recommendation | build_customer_frame checks integer inputs, ranges, category codes and column order. validate_model_artifact checks class and threshold. predict_customer selects the class-1 column and applies the inclusive comparison. |
| churn_app.py | Form inputs plus original joblib → score, warning or outreach recommendation | render_customer_form collects all ten fields. main loads the model, requires a complete form and calls predict_customer. There is no model fitting in the interface. |
| tests/test_churn_prediction.py | Valid/invalid profiles and a fixed-score test pipeline → five unit test outcomes | FixedPipeline makes the score controllable, so an exact tie at 0.23 can be tested. Other cases check ordered features, invalid inputs, schema mismatch and a below-threshold score. |
| tests/test_streamlit_app.py | Real app, original model and two profiles → integration test outcome | AppTest submits both examples, checks the displayed score and recommendation, clears one field and verifies that the previous result disappears. |
| tests/test_evaluate_model.py | Reporting CLI, saved scenario CSV and temporary output → two regression checks | Disallow fitting and dumping during normal reporting. In copy mode, disallow holdout scoring, validate the new artifact and reject occupied filenames. |
| tests/test_verify_knn.py | Two equally close stayers and a deliberately wrong prediction → expected assertion | An equal-distance cutoff can change neighbor membership. Two neighbors who both stayed cannot justify a churn vote. |

## Locate the data and evidence

| Project file | What it contains and how to use it |
| --- | --- |
| `data/Customer Churn.csv`, `data_dictionary.md` | The former is the 3,150-row source, including the target. The latter explains all 14 headers, availability assumptions and the three exclusions. Keep the literal doubled spaces when accessing columns. |
| `data/split_indices.json` | Zero-based indices refer to the original CSV order. It also records seed, grouping columns and source fingerprint. A training position in an OOF table refers to the training partition in source order. |
| `churn_random_forest.joblib` | Fitted preprocessor and 100-tree forest, ordered feature names, positive label, score method and inclusive threshold. This is what the live form scores. |
| `requirements.txt`, `.streamlit/config.toml`, `.gitignore` | The first pins eight dependencies, the second configures Streamlit's viewer toolbar, and the third excludes local environments, editor files, secrets and generated Modernize hooks. |
| `README.md`, `experiment_log.md`, `report_outline.md` | Launch instructions, dated experimental evidence, and the earlier report outline respectively. Use the final pinned results for the live defense. |
| `technical_report.md`, `technical_report.docx`, `technical_report.pdf` | Scientific narrative in source, editable and fixed-page formats. Table 4 explains the decision threshold and Table 5 reports the stress tests. |
| `contribution_statement.md`, `contribution_statement_template.md` | Evidence-based attribution and AI disclosure, followed by a reusable blank template. Neither establishes individual mastery. |
| `requirements_checklist.md`, `demo_examples.md`, `defense_notes.md` | Requirement-to-evidence map, reproducible form inputs, and this guide. |

The following seven CSVs live in `results/`. Each answers a different question.

| File | How to read it |
| --- | --- |
| `fold_metrics.csv` | One set of metrics and four counts per classifier and validation fold. There are 30 rows. |
| `model_comparison.csv` | Six classifiers with fold means, fold population standard deviations and pooled metrics at their default decisions. |
| `oof_predictions.csv` | Training position, fold, label, decision and continuous score for each classifier and row. Its KNN is the comparison model at k=5. |
| `tuning_experiments.csv` | Fit and validation results for 11 configurations. The `oof_*` counts use the default decision. The final three columns describe each candidate's cost-minimizing threshold. |
| `threshold_cost.csv` | Inclusive score boundaries and associated FP, FN and cost for the unlimited-depth forest. Infinity flags nobody. |
| `training_feature_outliers.csv` | Minimum, maximum and 1.5-IQR outlier count for each of the seven numeric training inputs. |
| `holdout_robustness_metrics.csv` | Counts and scores on the same 636 holdout rows under four input conditions. The labels and frozen threshold stay fixed. |

Under `results/figures/`, each filename below ends in `.png`.

| Figure names | What to point out |
| --- | --- |
| `training_class_distribution`, `training_feature_distributions_outliers`, `training_numeric_correlation` | Class counts, numeric distributions and pairwise linear association on training rows. A correlation alone cannot establish leakage or causality. |
| `grouped_cv_classifier_metrics`, `grouped_cv_oof_confusion_matrices`, `grouped_cv_oof_roc_curves` | Compare classifiers, identify missed churners and inspect the ranking/false-alarm trade-off. |
| `knn_scaled_vs_unscaled`, `knn_all_vs_selected_features` | Controlled comparisons at k=5 isolate scaling and feature selection. |
| `knn_k_training_validation`, `random_forest_depth_training_validation` | Follow the fit and validation curves as model capacity changes. |
| `validation_threshold_error_cost` | Read the cost at each inclusive forest cutoff and locate 0.23. |
| `holdout_frozen_model_confusion`, `holdout_robustness_scenarios` | Read the frozen model's clean counts and compare its response to missing cells, noise and reduced usage. |

`results/python314_rerun/` mirrors the seven CSVs and thirteen figures above for an earlier runtime. Its reporting model was refitted because that runtime could not load the original artifact. Use the top-level results for the current conclusions. The ignored `.github/modernize/.runtime/agent-hooks/` folder contains an extension's delegation hook, two telemetry launchers, a sender-path file and a local ignore rule. These have no role in training or prediction.

## Oral questions and answers

1. **What makes this supervised learning?** Training records pair customer inputs with a known later outcome. The algorithm learns from those pairs and scores customers whose future outcome is unknown.
2. **Why binary classification?** Churn has two labels, 0 for stayed and 1 for left. The final decision also has two possible recommendations.
3. **Who acts on the prediction?** A retention analyst reviews the flag and decides whether to contact the customer. The dataset cannot show whether an intervention would work.
4. **Why keep a majority baseline?** It shows what happens with no usable signal. Predicting stayed for everyone gets about 84% training accuracy and misses all 396 churners.
5. **How does KNN classify a customer?** It finds the k closest fit vectors in transformed feature space, then chooses the most common neighbor label.
6. **How does logistic regression work?** It combines weighted inputs linearly and uses a sigmoid to map the result to a class score. Its default decision boundary is linear in the transformed inputs.
7. **What does a decision tree learn?** It repeatedly chooses a feature and cutoff that improve class purity across child nodes. New examples follow the learned splits to a leaf.
8. **Why can a Random Forest help?** Individual trees vary with their bootstrap samples and random feature subsets. Averaging their class scores can reduce the variability of a single deep tree.
9. **What does the RBF SVM do?** It uses similarity to support vectors to form a nonlinear boundary. Its signed decision margin ranks examples for AUC.
10. **Why scale features for KNN?** A difference of 1,000 seconds can outweigh differences in counts or codes. Standardizing numeric fields gave validation F1 of 0.793 versus 0.414 without scaling.
11. **How did you select six inputs?** Within each fit fold the selector ranked original inputs by an ANOVA F statistic. A categorical input used its strongest one-hot statistic and retained its entire encoded group. F1 fell to 0.749.
12. **What is leakage here?** Fitting transforms using validation rows, using a late status field, or placing the same profile in fit and validation can convey information unavailable for a new prediction.
13. **What does stratified grouped CV do?** It keeps a profile together and tries to balance the label proportions between folds. Exact class counts can vary because groups cannot be split.
14. **What is the split unit?** A ten-input profile. A hidden customer identity could still recur under different inputs. The CSV provides no ID to check this.
15. **Why exclude Age, Status and Customer Value?** Age duplicates the age-band information in training. The status snapshot is ambiguous and the value formula may use unavailable information.
16. **What is class imbalance?** One outcome occurs much less frequently. Here churn represents 396 of 2,514 training rows, so accuracy can obscure missed churners.
17. **How do you read a confusion matrix?** With actual rows and predicted columns ordered 0,1, the cells are TN, FP in the first row and FN, TP in the second.
18. **What is precision?** TP divided by TP + FP. It answers how many customers in the flagged queue actually churned.
19. **What is recall?** TP divided by TP + FN. It answers how many actual churners the queue includes.
20. **What does F1 measure?** It is the harmonic mean of precision and recall, equivalently 2TP divided by 2TP + FP + FN. It weights the two types of error differently from our business-cost assumption.
21. **What does ROC-AUC measure?** The probability that a randomly drawn churner scores above a randomly drawn stayer, counting a tie as half. It uses scores across possible decision boundaries.
22. **How do fit, fold-mean, pooled OOF and holdout metrics differ?** Fit evaluates rows used to learn a fold model. Fold-mean averages validation metrics equally. Pooled OOF combines one validation prediction per training row. Holdout uses the single original fitted model on a separate, previously evaluated partition.
23. **Where is underfitting visible?** Depth 3 gives low forest F1 on fit and validation rows (0.531 and 0.520). Limited depth misses patterns even in its fit data.
24. **Where is overfitting visible?** At k=1 the fit F1 is 0.955 and validation F1 is 0.784. A row can be its own nearest neighbor during fit scoring. A wide gap deserves attention even when validation still improves with capacity.
25. **Why select the forest and 0.23?** Of the eleven tuned configurations, this combination minimized validation FP + 5 × FN. It yielded 126 false flags and 20 misses, for 226 units.
26. **Why is the 0.50 cost sometimes 544 and sometimes 554?** Two churners scored exactly 0.50. The inclusive rule catches both. The default forest breaks exact class ties toward 0 and misses both.
27. **Why is a forest score of 0.38 insufficient to promise a 38% churn rate?** It is an average of tree class scores. Assess calibration by comparing scores with observed frequencies on independent representative data.
28. **What did robustness testing reveal?** The frozen forest handled random missing cells better than a systematic reduction in voice activity. Under that shift, false positives rose from 23 to 117 and precision fell to 0.432.
29. **What explains the k=21 disagreement?** The current scores give FP=238 and FN=29 at 5/21. The older cost 378 with 29 misses implies FP=233. Both counting methods agree on current predictions. Historical row-level evidence is missing.
30. **What happens if capacity is limited to 50 calls?** The cost rule alone cannot enforce capacity. A team could evaluate a top-50 policy on separate validation data and measure workload and intervention benefit.
31. **What are the limits of the evidence?** One company, ambiguous timing, undocumented charge code 10 and no prospective or causal evaluation. The holdout was already evaluated. Fresh deployment evidence requires later, representative cases.
32. **Why verify NumPy KNN separately?** Comparing hand calculations and 512 library predictions checks implementation correctness. Measuring recall or cost asks a different question about the utility of the fitted rule.

## Work the arithmetic by hand

- **Euclidean distance.** For query (1, 2) and fit point (4, 6), the differences are 3 and 4. The distance is √(3² + 4²) = 5. These toy coordinates are in comparable units.
- **KNN vote.** Fit coordinates 0, 2, 5, 9 have labels 0, 0, 1, 1. Query 8 has distances 8, 6, 3, 1. At k=3 the nearest labels are 1, 1, 0, so the class is 1. At k=2 on an exactly split vote the implementation chooses the smaller label.
- **Gini impurity.** A node with 3 stayers and 1 churner has impurity 1 − (3/4)² − (1/4)² = 0.375. A split into (2 stay, 0 churn) and (1 stay, 1 churn) gives weighted impurity ½ × 0 + ½ × 0.5 = 0.25. The reduction is 0.125.
- **Confusion matrix.** Actual labels [1, 1, 1, 0, 0, 0] and predictions [1, 1, 0, 1, 0, 0] give TN=2, FP=1, FN=1, TP=2. Draw the two rows as [2,1] and [1,2].
- **Precision, recall and F1.** For TP=6, FP=2 and FN=4, precision is 6/8 = 0.75, recall is 6/10 = 0.60 and F1 is 12/(12+2+4) = 0.667. These three numbers answer different questions about the same decisions.
- **Cost-sensitive threshold.** Scores [0.23, 0.40, 0.80] have actual labels [1, 0, 1]. At inclusive 0.50 only the third is flagged. FP=0, FN=1 and cost=5. At inclusive 0.23 all three are flagged. FP=1, FN=0 and cost=1. The example illustrates a trade-off, not an estimate of monetary savings.

## Five practical exercises on validation data

Open the pinned interpreter from the repository root with `.\.venv312\Scripts\python.exe`. Paste this setup once. All fits are in memory and use the existing grouped training folds. No exercise writes to results or loads the saved artifact or holdout.

```python
from sklearn.metrics import confusion_matrix
from compare_models import load_training_rows, make_grouped_folds
from model_selection import candidate_pipelines, evaluate_candidate
from split_dataset import FEATURES, TARGET

data = load_training_rows()
x, y = data[FEATURES], data[TARGET].to_numpy()
folds = make_grouped_folds(x, y)
candidates = candidate_pipelines()

def compare(candidate):
    result = evaluate_candidate(candidate, x, y, folds)
    print(round(result.train_f1, 3), round(result.fold_f1, 3), round(result.fold_auc, 3))
    return result
```

1. **Change k.** Run `compare(candidates["KNN k=1, scaled"])` and repeat at 5 and 21. Expect smoothing to reduce fit F1. Read validation F1 alongside AUC: a worse majority vote can coexist with a useful ranking.
2. **Change depth.** Run `compare(candidates["Random Forest depth=3"])` and repeat with depth=12 and depth=None. Compare fit and validation F1 to Table 2 of the report. Low scores on both suggest inadequate capacity. A larger gap alone does not prove that deeper trees perform worse on new profiles.
3. **Remove one input.** Run the snippet below. It excludes SMS from the model while keeping the original ten-input fold assignments. Compare the two validation F1 values. A fall suggests useful incremental signal at this k. A rise could reflect noise, redundancy or fold variation. Inspect fold variation before generalizing either result.

```python
from sklearn.base import clone

full = candidates["KNN k=5, scaled"]
reduced = clone(full)
preprocess = reduced.named_steps["preprocess"]
preprocess.set_params(transformers=[
    (name, transform, [col for col in columns if col != "Frequency of SMS"])
    for name, transform, columns in preprocess.transformers
])
baseline = compare(full)
without_sms = compare(reduced)
```

In the pinned environment, removing SMS changed the fit/validation/AUC triplet from 0.859/0.793/0.958 to 0.859/0.785/0.955. This is a small validation decline for this particular ablation.

4. **Compare raw and scaled.** Run `compare(candidates["KNN k=5, unscaled"])` and compare with the scaled run above. Both still impute and encode. A large raw-score decline points to sensitivity to units.
5. **Change the operating threshold.** Run the code below. Lower boundaries can only add flags when scores stay fixed. Inspect whether the misses avoided justify the extra calls. Confirm the 0.50 tie convention before comparing with the default forest output.

```python
forest = compare(candidates["Random Forest depth=None"])
for boundary in (0.50, 0.23, 0.15):
    tn, fp, fn, tp = confusion_matrix(y, forest.scores >= boundary, labels=[0, 1]).ravel()
    print(boundary, "flagged", fp + tp, "FP", fp, "FN", fn, "cost", fp + 5 * fn)
```

In an individual defense, state the change you made, the rows used to fit and validate it, the metric you expected to move and the actual result. Keep the original saved model and 0.23 deployment rule for the demonstration.
