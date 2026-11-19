import tomllib
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from dataset import load_data, split_indices
from experiments import run_one
from main import CONFIG
from models import build_model


class ModelTests(unittest.TestCase):
    def test_fit_predict_and_scaling_on_the_shared_holdout(self):
        config = tomllib.loads(CONFIG.read_text())
        X, y = load_data()
        train, test = split_indices(y, 42, 20, X=X)
        for name in config["experiment"]["models"]:
            with self.subTest(model=name), threadpool_limits(limits=1):
                estimator = build_model(name, config, 42)
                with patch("experiments.build_model", return_value=estimator):
                    row = run_one(config, name, 42, 20, resources=False)
                prediction = estimator.predict(X[test])
                self.assertEqual(len(prediction), len(test))
                counts = confusion_matrix(y[test], prediction, labels=["h", "g"]).ravel()
                np.testing.assert_array_equal(counts, [row[k] for k in ("tn", "fp", "fn", "tp")])
                self.assertAlmostEqual(row["accuracy"], np.mean(prediction == y[test]))
                self.assertGreater(row["train_seconds"], 0)
                self.assertGreater(row["inference_seconds"], 0)
                if name in ("logistic_regression", "knn"):
                    scaler = estimator.named_steps["standardscaler"]
                    self.assertEqual(scaler.n_samples_seen_, len(train))
                    np.testing.assert_allclose(scaler.mean_, X[train].mean(axis=0))
                    np.testing.assert_allclose(scaler.var_, X[train].var(axis=0))
