import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class OutreachFormTests(unittest.TestCase):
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
            app.button[0].click().run(timeout=60)
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, score)
            self.assertIn(decision, [message.value for message in [*app.warning, *app.success]])

        app.number_input[0].set_value(None)
        app.button[0].click().run(timeout=60)
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertIn("Fill in all ten inputs", app.warning[0].value)


if __name__ == "__main__":
    unittest.main()
