import unittest

import numpy as np

from src.time_aware_evaluation import POST_ORDER_FEATURES, regression_metrics
from src.advanced_model_benchmark import load_data, revenue_bucket_metrics


class TimeAwareEvaluationTests(unittest.TestCase):
    def test_post_order_features_are_explicit(self):
        self.assertIn("rating", POST_ORDER_FEATURES)
        self.assertIn("delivery_days", POST_ORDER_FEATURES)
        self.assertIn("shipping_cost_usd", POST_ORDER_FEATURES)

    def test_perfect_predictions_return_zero_error(self):
        y_true = np.array([10.0, 20.0, 30.0])
        metrics = regression_metrics(y_true, y_true)

        self.assertEqual(metrics["MAE"], 0.0)
        self.assertEqual(metrics["RMSE"], 0.0)
        self.assertEqual(metrics["R2"], 1.0)

    def test_revenue_buckets_cover_predictions(self):
        y_true = np.array([50.0, 200.0, 500.0, 1200.0])
        y_pred = np.array([45.0, 220.0, 480.0, 1100.0])
        buckets = revenue_bucket_metrics(y_true, y_pred)

        self.assertGreater(sum(bucket["rows"] for bucket in buckets.values()), 0)
        self.assertTrue(all(bucket["MAE"] >= 0 for bucket in buckets.values()))

    def test_load_data_excludes_post_order_features(self):
        data, feature_columns = load_data()
        self.assertGreater(len(data), 1_000_000)
        self.assertNotIn("rating", feature_columns)
        self.assertNotIn("delivery_days", feature_columns)


if __name__ == "__main__":
    unittest.main()
