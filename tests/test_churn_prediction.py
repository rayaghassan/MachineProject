import unittest

import numpy as np

from churn_prediction import build_customer_frame, predict_customer, validate_model_artifact
from split_dataset import FEATURES


class FixedPipeline:
    classes_ = np.array([0, 1])

    def __init__(self, churn_score):
        self.churn_score = churn_score
        self.seen_columns = None

    def predict_proba(self, features):
        self.seen_columns = list(features.columns)
        return np.array([[1 - self.churn_score, self.churn_score]])


def valid_customer():
    return {
        "Call  Failure": 2,
        "Subscription  Length": 12,
        "Charge  Amount": 5,
        "Seconds of Use": 400,
        "Frequency of use": 30,
        "Frequency of SMS": 15,
        "Distinct Called Numbers": 8,
        "Complains": 0,
        "Age Group": 3,
        "Tariff Plan": 1,
    }


def artifact(score=0.23, threshold=0.23):
    return {
        "pipeline": FixedPipeline(score),
        "threshold": threshold,
        "feature_columns": FEATURES.copy(),
        "positive_label": 1,
    }


class ChurnPredictionTests(unittest.TestCase):
    def test_orders_all_ten_inputs_as_the_pipeline_expects(self):
        customer = dict(reversed(list(valid_customer().items())))
        frame = build_customer_frame(customer)
        self.assertEqual(list(frame.columns), FEATURES)
        self.assertEqual(len(frame), 1)

    def test_threshold_is_inclusive(self):
        model = artifact()
        score, outreach = predict_customer(model, valid_customer())
        self.assertEqual(score, 0.23)
        self.assertTrue(outreach)
        self.assertEqual(model["pipeline"].seen_columns, FEATURES)

    def test_score_below_threshold_does_not_flag_outreach(self):
        self.assertFalse(predict_customer(artifact(score=0.22), valid_customer())[1])

    def test_rejects_missing_extra_and_invalid_values(self):
        customer = valid_customer()
        customer.pop("Age Group")
        with self.assertRaisesRegex(ValueError, "exactly the ten"):
            build_customer_frame(customer)

        customer = valid_customer()
        customer["Unexpected"] = 1
        with self.assertRaisesRegex(ValueError, "exactly the ten"):
            build_customer_frame(customer)

        customer = valid_customer()
        customer["Seconds of Use"] = -1
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            build_customer_frame(customer)

        customer = valid_customer()
        customer["Tariff Plan"] = 3
        with self.assertRaisesRegex(ValueError, "must be one of"):
            build_customer_frame(customer)

        customer = valid_customer()
        customer["Call  Failure"] = None
        with self.assertRaisesRegex(ValueError, "numeric value"):
            build_customer_frame(customer)

    def test_rejects_incompatible_artifact(self):
        model = artifact()
        model["feature_columns"] = list(reversed(FEATURES))
        with self.assertRaisesRegex(ValueError, "feature names or order"):
            validate_model_artifact(model)

        with self.assertRaisesRegex(ValueError, "frozen outreach threshold"):
            validate_model_artifact(artifact(threshold=0.50))
        model = artifact()
        model["positive_label"] = 0
        with self.assertRaisesRegex(ValueError, "positive label 1"):
            validate_model_artifact(model)


if __name__ == "__main__":
    unittest.main()
