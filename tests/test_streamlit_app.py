import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import churn_app as dashboard
from compare_models import load_saved_partitions
from split_dataset import NUMERIC


def click_button(app, label):
    next(button for button in app.button if button.label == label).click()


class OutreachFormTests(unittest.TestCase):
    def test_demo_buttons_reset_navigation_and_missing_inputs(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "churn_app.py"))
        app.run(timeout=60)
        self.assertEqual([tab.label for tab in app.tabs],
                         ["Customer Prediction", "Model Performance", "Dataset Overview"])
        click_button(app, "Load flagged example")
        app.run(timeout=60)
        self.assertEqual([widget.value for widget in app.number_input], [2, 400, 30, 15, 8, 12, 5])
        click_button(app, "Analyze Customer")
        app.run(timeout=60)
        self.assertEqual(app.metric[0].value, "0.380")
        click_button(app, "Reset")
        app.run(timeout=60)
        self.assertFalse(app.metric)
        click_button(app, "Load no-flag example")
        app.run(timeout=60)
        click_button(app, "Analyze Customer")
        app.run(timeout=60)
        self.assertEqual(app.metric[0].value, "0.020")
        click_button(app, "Reset")
        app.run(timeout=60)
        self.assertTrue(all(widget.value is None for widget in app.number_input))
        self.assertTrue(all(widget.value is None for widget in app.selectbox))
        self.assertFalse(app.metric)
        click_button(app, "Analyze Customer")
        app.run(timeout=60)
        self.assertIn("Fill in all ten inputs", app.warning[0].value)
        self.assertFalse(app.exception)

    def test_original_model_scores_both_examples_and_clears_incomplete_result(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "churn_app.py"))
        app.run(timeout=60)
        examples = [
            ([2, 400, 30, 15, 8, 12, 5], [0, 3, 1], "0.380", "Flag for outreach"),
            ([0, 318, 5, 7, 4, 39, 0], [0, 2, 1], "0.020", "No outreach flag"),
        ]
        for counts, codes, score, decision in examples:
            for widget, value in zip(app.number_input, counts, strict=True):
                widget.set_value(value)
            for widget, code in zip(app.selectbox, codes, strict=True):
                widget.set_value(code)
            click_button(app, "Analyze Customer")
            app.run(timeout=60)
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, score)
            self.assertIn(decision, [message.value for message in [*app.warning, *app.success]])

        app.number_input[0].set_value(None)
        click_button(app, "Analyze Customer")
        app.run(timeout=60)
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertIn("Fill in all ten inputs", app.warning[0].value)


class DashboardVisualizationTests(unittest.TestCase):
    def test_pooled_oof_metrics_are_grouped_and_use_a_fixed_metric_axis(self):
        comparison = pd.read_csv(dashboard.RESULTS / "model_comparison.csv")
        chart_data = dashboard.metric_chart_data(
            comparison,
            "model",
            list(dashboard.OOF_METRICS),
        )
        self.assertEqual(len(chart_data), len(comparison) * 4)
        self.assertIn("Majority baseline", chart_data["Group"].unique())
        self.assertEqual(set(chart_data["Metric"]), set(dashboard.METRIC_ORDER))
        knn_auc = chart_data.loc[
            (chart_data["Group"] == "KNN") & (chart_data["Metric"] == "ROC-AUC"),
            "Score",
        ].iloc[0]
        self.assertEqual(
            knn_auc,
            comparison.loc[comparison["model"] == "KNN", "oof_roc_auc"].iloc[0],
        )

        specification = dashboard.grouped_metric_chart(chart_data, "Classifier").to_dict()
        self.assertEqual(specification["encoding"]["x"]["scale"]["domain"], [0, 1])
        self.assertIn("yOffset", specification["encoding"])
        self.assertNotIn("stack", specification["encoding"]["x"])
        self.assertIn("tooltip", specification["encoding"])

    def test_chart_inputs_preserve_saved_oof_holdout_and_training_data(self):
        comparison = pd.read_csv(dashboard.RESULTS / "model_comparison.csv")
        predictions = pd.read_csv(dashboard.RESULTS / "oof_predictions.csv")
        curves = dashboard.pooled_roc_data(predictions, comparison)
        self.assertEqual(curves["Series"].nunique(), len(comparison))

        holdout = pd.read_csv(dashboard.RESULTS / "holdout_robustness_metrics.csv")
        confusion = dashboard.holdout_confusion_data(holdout)
        clean = holdout.loc[holdout["scenario"] == "Clean holdout"].iloc[0]
        self.assertEqual(
            int(confusion["Count"].sum()),
            int(clean[["tn", "fp", "fn", "tp"]].sum()),
        )

        training, _ = load_saved_partitions("train_indices", "test_indices")
        histograms = dashboard.feature_histogram_data(training)
        labels = {name: label for name, label, _ in dashboard.FIELDS}
        for feature in NUMERIC:
            self.assertEqual(
                int(histograms.loc[histograms["Feature"] == labels[feature], "Records"].sum()),
                int(training[feature].notna().sum()),
            )


if __name__ == "__main__":
    unittest.main()
