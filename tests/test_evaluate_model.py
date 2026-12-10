import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import pandas as pd

import evaluate_model as evaluation
from churn_prediction import validate_model_artifact
from split_dataset import PROJECT_DIR


class FrozenEvaluationTests(unittest.TestCase):
    def test_normal_evaluation_reports_saved_results_without_fitting_or_writing(self):
        expected = pd.read_csv(PROJECT_DIR / "results/holdout_robustness_metrics.csv")
        with (
            patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError("unexpected fit")),
            patch.object(joblib, "dump", side_effect=AssertionError("unexpected write")),
        ):
            pd.testing.assert_frame_equal(evaluation.holdout_results(), expected)
            with redirect_stdout(io.StringIO()) as stdout:
                evaluation.main([])
            self.assertIn("Clean holdout", stdout.getvalue())

    def test_explicit_copy_trains_without_holdout_and_refuses_overwrite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "copy.joblib"
            with (
                patch.object(evaluation, "holdout_results", side_effect=AssertionError("holdout")),
                redirect_stdout(io.StringIO()),
            ):
                evaluation.main(["--fit-copy", str(path)])
            validate_model_artifact(joblib.load(path))
            with patch.object(evaluation, "load_training_rows", side_effect=AssertionError("fit")):
                for existing in (path, evaluation.ARTIFACT_PATH):
                    with self.subTest(path=existing), self.assertRaises(FileExistsError):
                        evaluation.fit_copy(existing)


if __name__ == "__main__":
    unittest.main()
