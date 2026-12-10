import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from verify_knn import KNNClassifier, compare_predictions


class NeighborTieTests(unittest.TestCase):
    def test_equal_distances_do_not_excuse_an_incorrect_vote(self):
        training = np.array([[0.0], [2.0]])
        labels = np.array([0, 0])
        with (
            patch.object(KNNClassifier, "predict", return_value=np.array([1])),
            redirect_stdout(io.StringIO()),
            self.assertRaises(AssertionError),
        ):
            compare_predictions("tie", training, labels, np.array([[1.0]]), k=1)
