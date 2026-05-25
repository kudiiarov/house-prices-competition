import logging
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import main
from src.housing_prices.pipeline import (
    BASE_NUMERIC,
    build_pipeline,
    impute_lot_frontage,
    impute_mas_vnr_area,
    prepare_prediction_data,
    prepare_training_data,
    train_and_evaluate,
)


class PipelineTests(unittest.TestCase):
    def make_training_data(self) -> pd.DataFrame:
        """Minimal synthetic data that covers all 23 base numeric columns."""
        return pd.DataFrame(
            {
                "Id": [1, 2, 3, 4, 5, 6],
                "OverallQual": [5, 6, 6, 7, 8, 9],
                "OverallCond": [5, 5, 6, 6, 7, 8],
                "GrLivArea": [1200, 1400, 1600, 1800, 2000, 2400],
                "TotalBsmtSF": [800, 900, 1000, 1100, 1200, 1300],
                "GarageArea": [400, 450, 500, 550, 600, 700],
                "1stFlrSF": [900, 950, 1000, 1100, 1200, 1300],
                "2ndFlrSF": [0, 500, 0, 600, 0, 700],
                "YearBuilt": [1990, 1995, 2000, 2005, 2010, 2015],
                "YearRemodAdd": [1995, 1995, 2001, 2008, 2010, 2018],
                "YrSold": [2020, 2020, 2020, 2020, 2020, 2020],
                "FullBath": [1, 1, 2, 2, 2, 3],
                "HalfBath": [0, 1, 0, 1, 1, 0],
                "BsmtFullBath": [0, 1, 0, 1, 1, 1],
                "BsmtHalfBath": [0, 0, 1, 0, 0, 1],
                "TotRmsAbvGrd": [5, 6, 6, 7, 7, 8],
                "BedroomAbvGr": [2, 3, 3, 3, 4, 4],
                "KitchenAbvGr": [1, 1, 1, 1, 1, 1],
                "LotArea": [5000, 6200, 7100, 8300, 9100, 12000],
                "LotFrontage": [65, 70, None, 75, 90, 100],
                "Fireplaces": [0, 1, 1, 1, 2, 2],
                "MasVnrArea": [0, 10, None, 30, 40, 50],
                "WoodDeckSF": [0, 50, 100, 150, 200, 250],
                "OpenPorchSF": [10, 20, 30, 40, 50, 60],
                "Neighborhood": ["A", "A", "B", "B", "C", "C"],
                "SalePrice": [120000, 145000, 160000, 210000, 260000, 320000],
            }
        )

    def test_train_and_evaluate_returns_expected_metrics(self) -> None:
        data = self.make_training_data()

        result = train_and_evaluate(data, test_size=0.33)

        self.assertIn("cv_rmse_log", result.metrics)
        self.assertIn("mae", result.metrics)
        self.assertIn("rmse", result.metrics)
        self.assertIn("r2", result.metrics)
        self.assertEqual(2, len(result.predictions))

    def test_pipeline_uses_standard_scaler_and_ridge(self) -> None:
        model = build_pipeline()

        self.assertIsInstance(model.named_steps["scaler"], StandardScaler)
        self.assertIsInstance(model.named_steps["model"], Ridge)
        self.assertEqual(10.0, model.named_steps["model"].alpha)

    def test_prepare_training_data_returns_log_target(self) -> None:
        data = self.make_training_data()

        X, y_log = prepare_training_data(data)

        self.assertEqual(list(BASE_NUMERIC), list(X.columns))
        self.assertTrue(np.allclose(y_log.values, np.log1p(data["SalePrice"].values)))

    def test_prepare_training_data_imputes_lot_frontage_by_neighborhood(self) -> None:
        data = self.make_training_data()

        X, _ = prepare_training_data(data)

        # Neighborhood A has LotFrontage [65, 70] — no NaNs, stays unchanged
        # Neighborhood B has LotFrontage [None, 75] — imputed with median 75
        # Neighborhood C has LotFrontage [90, 100] — no NaNs, stays unchanged
        self.assertEqual(65.0, X.loc[0, "LotFrontage"])
        self.assertEqual(70.0, X.loc[1, "LotFrontage"])
        self.assertEqual(75.0, X.loc[2, "LotFrontage"])
        self.assertEqual(75.0, X.loc[3, "LotFrontage"])
        self.assertEqual(90.0, X.loc[4, "LotFrontage"])
        self.assertEqual(100.0, X.loc[5, "LotFrontage"])

    def test_prepare_training_data_fills_mas_vnr_area_with_zero(self) -> None:
        data = self.make_training_data()

        X, _ = prepare_training_data(data)

        self.assertEqual(0, X.loc[0, "MasVnrArea"])
        self.assertEqual(10, X.loc[1, "MasVnrArea"])
        self.assertEqual(0, X.loc[2, "MasVnrArea"])

    def test_prepare_training_data_raises_on_missing_columns(self) -> None:
        data = pd.DataFrame({"SalePrice": [100000], "OverallQual": [5]})

        with self.assertRaises(ValueError) as ctx:
            prepare_training_data(data)

        self.assertIn("Missing expected columns", str(ctx.exception))

    def test_prepare_prediction_data_applies_same_imputations(self) -> None:
        data = self.make_training_data().drop(columns=["SalePrice"])

        X = prepare_prediction_data(data)

        self.assertEqual(list(BASE_NUMERIC), list(X.columns))
        self.assertFalse(X.isnull().any().any())

    def test_impute_lot_frontage_fallback_to_global_median(self) -> None:
        data = pd.DataFrame(
            {
                "LotFrontage": [None, None, None],
                "Neighborhood": ["A", "A", "A"],
            }
        )

        result = impute_lot_frontage(data)

        self.assertTrue(result["LotFrontage"].isnull().any())  # all NaN stays NaN when no median

    def test_impute_mas_vnr_area_fills_na(self) -> None:
        data = pd.DataFrame({"MasVnrArea": [10.0, None, 20.0]})

        result = impute_mas_vnr_area(data)

        self.assertEqual(10.0, result.loc[0, "MasVnrArea"])
        self.assertEqual(0.0, result.loc[1, "MasVnrArea"])
        self.assertEqual(20.0, result.loc[2, "MasVnrArea"])

    def test_configure_logging_sets_readable_format(self) -> None:
        main.configure_logging(verbose=False)
        logger = logging.getLogger("housing_prices")

        self.assertEqual(logging.INFO, logger.level)
        self.assertTrue(logger.handlers)
        self.assertIn("%(levelname)s", logger.handlers[0].formatter._fmt)

    def test_record_metrics_appends_run_to_history_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            history_path = Path(tmp_dir) / "metrics_history.csv"

            main.record_metrics(
                history_path=history_path,
                metrics={"cv_rmse_log": 0.15, "mae": 15000.0, "rmse": 22000.0, "r2": 0.85},
                train_path=Path("data/raw/train.csv"),
                validation_path=Path("reports/validation_predictions.csv"),
                model_path=Path("models/house_price_model.joblib"),
                submission_path=None,
                training_rows=1452,
                feature_count=23,
            )

            history = pd.read_csv(history_path)

        self.assertEqual(1, len(history))
        self.assertEqual("Ridge(alpha=10.0) with StandardScaler, log-target", history.loc[0, "model"])
        self.assertEqual("v2-numeric (23 base numeric columns)", history.loc[0, "features"])
        self.assertEqual(0.15, history.loc[0, "cv_rmse_log"])
        self.assertEqual(0.85, history.loc[0, "r2"])


if __name__ == "__main__":
    unittest.main()
