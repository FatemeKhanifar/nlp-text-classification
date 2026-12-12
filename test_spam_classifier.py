from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB

from spam_classifier import MultinomialBayes, normalize, read_collection


class ClassifierTests(unittest.TestCase):
    def test_normalizes_and_stems(self):
        value = normalize("RUNNING 123456 https://example.test/x A@B.org")
        self.assertIn("run", value.split())
        for original in ("123456", "example", "b.org"):
            self.assertNotIn(original, value)

    def test_custom_model_matches_reference(self):
        x = csr_matrix([[4, 0], [3, 0], [0, 3], [0, 4]])
        targets = ["ham", "ham", "spam", "spam"]
        test = csr_matrix([[1, 0], [0, 1], [1, 1], [0, 0]])
        model = MultinomialBayes().fit(x, targets)
        np.testing.assert_allclose(model.predict_proba(test), MultinomialNB().fit(x, targets).predict_proba(test))
        self.assertEqual(list(model.predict(test)[:2]), ["ham", "spam"])

    def test_conflicting_duplicates_are_excluded(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "fixture.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("SMSSpamCollection", "ham\thello 123\nham\thello 456\nspam\twin!\nham\twin!\n")
            rows, summary = read_collection(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(summary, {"conflicting_groups_excluded": 1, "repeated_rows_collapsed": 1})
