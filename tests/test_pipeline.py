import logging
from pathlib import Path
import tempfile
import unittest

import pandas as pd

import main
from sklearn.linear_model import Ridge

from src.housing_prices.pipeline import (
    CATEGORICAL_FEATURES,
    build_pipeline,
    prepare_training_data,
    train_and_evaluate,
)


class PipelineTests(unittest.TestCase):
    def make_training_data(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Id": [1, 2, 3, 4, 5, 6],
                "LotFrontage": [65, 70, 80, 75, 90, 100],
                "LotArea": [5000, 6200, 7100, 8300, 9100, 12000],
                "OverallQual": [5, 6, 6, 7, 8, 9],
                "YearBuilt": [1990, 1995, 2000, 2005, 2010, 2015],
                "YearRemodAdd": [1995, 1995, 2001, 2008, 2010, 2018],
                "YrSold": [2020, 2020, 2020, 2020, 2020, 2020],
                "TotalBsmtSF": [800, 900, 1000, 1100, 1200, 1300],
                "1stFlrSF": [900, 950, 1000, 1100, 1200, 1300],
                "2ndFlrSF": [0, 500, 0, 600, 0, 700],
                "FullBath": [1, 1, 2, 2, 2, 3],
                "HalfBath": [0, 1, 0, 1, 1, 0],
                "BsmtFullBath": [0, 1, 0, 1, 1, 1],
                "BsmtHalfBath": [0, 0, 1, 0, 0, 1],
                "OpenPorchSF": [10, 20, 30, 40, 50, 60],
                "EnclosedPorch": [0, 5, 0, 10, 0, 15],
                "3SsnPorch": [0, 0, 5, 0, 10, 0],
                "ScreenPorch": [0, 10, 0, 20, 0, 30],
                "GarageYrBlt": [2000, None, 2005, 2008, 2010, 2015],
                "MasVnrArea": [0, 10, 20, 30, 40, 50],
                "MSZoning": ["RL", "RL", "RM", "RM", "RL", "FV"],
                "Alley": [None, "Grvl", None, "Pave", None, None],
                "LandContour": ["Lvl", "Bnk", "Lvl", "HLS", "Low", "Lvl"],
                "LotConfig": ["Inside", "FR2", "Corner", "Inside", "CulDSac", "Inside"],
                "Neighborhood": ["A", "A", "B", "B", "C", "C"],
                "Condition1": ["Norm", "Feedr", "Norm", "Artery", "Norm", "PosN"],
                "BldgType": ["1Fam", "1Fam", "Duplex", "1Fam", "TwnhsE", "1Fam"],
                "HouseStyle": ["1Story", "2Story", "1Story", "2Story", "1Story", "2Story"],
                "RoofStyle": ["Gable", "Hip", "Gable", "Flat", "Hip", "Gable"],
                "Exterior1st": ["VinylSd", "MetalSd", "Wd Sdng", "VinylSd", "BrkFace", "VinylSd"],
                "Exterior2nd": ["VinylSd", "MetalSd", "Wd Sdng", "VinylSd", "BrkFace", "VinylSd"],
                "MasVnrType": ["None", "BrkFace", "None", "Stone", "BrkFace", "None"],
                "Foundation": ["PConc", "CBlock", "BrkTil", "PConc", "PConc", "CBlock"],
                "Heating": ["GasA", "GasA", "GasW", "GasA", "Grav", "GasA"],
                "Electrical": ["SBrkr", "FuseA", "SBrkr", "FuseF", "SBrkr", "SBrkr"],
                "GarageType": ["Attchd", "Detchd", "BuiltIn", "Attchd", "Basment", "Attchd"],
                "SaleType": ["WD", "WD", "New", "COD", "WD", "New"],
                "SaleCondition": ["Normal", "Normal", "Partial", "Abnorml", "Normal", "Partial"],
                "KitchenQual": ["TA", "Gd", "TA", "Ex", "Gd", "TA"],
                "SalePrice": [120000, 145000, 160000, 210000, 260000, 320000],
            }
        )

    def test_train_and_evaluate_returns_expected_metrics(self) -> None:
        data = self.make_training_data()

        result = train_and_evaluate(data, test_size=0.33)

        self.assertEqual({"mae", "rmse", "r2"}, set(result.metrics))
        self.assertEqual(2, len(result.predictions))

    def test_pipeline_uses_numeric_features_only(self) -> None:
        data = self.make_training_data()
        X, _ = prepare_training_data(data)
        model = build_pipeline(X)

        preprocessor = model.named_steps["preprocessor"]
        numeric_features = preprocessor.transformers[0][2]
        categorical_features = preprocessor.transformers[1][2]

        self.assertIsInstance(model.named_steps["model"], Ridge)
        self.assertEqual(10.0, model.named_steps["model"].alpha)
        expected_categorical_features = ["Neighborhood", "SaleCondition", "SaleType"]

        self.assertEqual(expected_categorical_features, CATEGORICAL_FEATURES)
        self.assertEqual(2, len(preprocessor.transformers))
        self.assertEqual(expected_categorical_features, categorical_features)
        self.assertNotIn("Neighborhood", numeric_features)
        self.assertNotIn("SaleCondition", numeric_features)
        self.assertNotIn("SaleType", numeric_features)
        self.assertNotIn("LotFrontage", numeric_features)

    def test_prepare_training_data_adds_group_1_engineered_features(self) -> None:
        data = self.make_training_data()

        X, _ = prepare_training_data(data)

        self.assertIn("TotalSF", X.columns)
        self.assertIn("TotalBath", X.columns)
        self.assertIn("HouseAge", X.columns)
        self.assertIn("RemodAge", X.columns)
        self.assertIn("TotalPorchSF", X.columns)
        self.assertIn("QualityTotalSF", X.columns)
        self.assertIn("Neighborhood", X.columns)
        self.assertIn("SaleCondition", X.columns)
        self.assertIn("SaleType", X.columns)
        self.assertEqual(1700, X.loc[0, "TotalSF"])
        self.assertEqual(1.0, X.loc[0, "TotalBath"])
        self.assertEqual(30, X.loc[0, "HouseAge"])
        self.assertEqual(25, X.loc[0, "RemodAge"])
        self.assertEqual(10, X.loc[0, "TotalPorchSF"])
        self.assertEqual(8500, X.loc[0, "QualityTotalSF"])

    def test_prepare_training_data_removes_source_columns_for_engineered_totals(self) -> None:
        data = self.make_training_data()

        X, _ = prepare_training_data(data)

        removed_source_columns = {
            "TotalBsmtSF",
            "1stFlrSF",
            "2ndFlrSF",
            "FullBath",
            "HalfBath",
            "BsmtFullBath",
            "BsmtHalfBath",
            "YearBuilt",
            "YearRemodAdd",
            "OpenPorchSF",
            "EnclosedPorch",
            "3SsnPorch",
            "ScreenPorch",
        }

        self.assertTrue(removed_source_columns.isdisjoint(X.columns))

    def test_prepare_training_data_uses_notebook_cleaning(self) -> None:
        data = pd.DataFrame(
            {
                "Id": [1, 2],
                "LotFrontage": [65, None],
                "LotArea": [5000, 6200],
                "OverallQual": [5, 6],
                "YearBuilt": [1990, 2000],
                "YearRemodAdd": [1995, 2005],
                "YrSold": [2020, 2020],
                "TotalBsmtSF": [800, 900],
                "1stFlrSF": [900, 950],
                "2ndFlrSF": [0, 500],
                "FullBath": [1, 2],
                "HalfBath": [0, 1],
                "BsmtFullBath": [0, 1],
                "BsmtHalfBath": [0, 0],
                "OpenPorchSF": [10, 20],
                "EnclosedPorch": [0, 5],
                "3SsnPorch": [0, 0],
                "ScreenPorch": [0, 10],
                "GarageYrBlt": [None, 2002],
                "MasVnrArea": [0, None],
                "MSZoning": ["RL", "RM"],
                "Alley": [None, "Grvl"],
                "LandContour": ["Lvl", "Bnk"],
                "LotConfig": ["Inside", "Corner"],
                "Neighborhood": ["A", "B"],
                "Condition1": ["Norm", "Feedr"],
                "BldgType": ["1Fam", "Duplex"],
                "HouseStyle": ["1Story", "2Story"],
                "RoofStyle": ["Gable", "Hip"],
                "Exterior1st": ["VinylSd", "MetalSd"],
                "Exterior2nd": ["VinylSd", "MetalSd"],
                "MasVnrType": ["None", "BrkFace"],
                "Foundation": ["PConc", "CBlock"],
                "Heating": ["GasA", "GasW"],
                "Electrical": ["SBrkr", "FuseA"],
                "GarageType": ["Attchd", "Detchd"],
                "SaleType": ["WD", "New"],
                "SaleCondition": ["Normal", "Partial"],
                "SalePrice": [120000, 145000],
            }
        )

        X, y = prepare_training_data(data)

        self.assertEqual(1, len(X))
        self.assertEqual(1, len(y))
        self.assertNotIn("Id", X.columns)
        self.assertNotIn("LotFrontage", X.columns)
        self.assertEqual(0, X.loc[0, "GarageYrBlt"])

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
                metrics={"mae": 10.0, "rmse": 20.0, "r2": 0.9},
                train_path=Path("data/raw/train.csv"),
                validation_path=Path("reports/validation_predictions.csv"),
                model_path=Path("models/house_price_model.joblib"),
                submission_path=None,
                training_rows=1452,
                feature_count=36,
            )

            history = pd.read_csv(history_path)

        self.assertEqual(1, len(history))
        self.assertEqual("Ridge(alpha=10.0)", history.loc[0, "model"])
        self.assertEqual("group 2 pruned + Neighborhood + sale context + Ridge", history.loc[0, "features"])
        self.assertEqual(0.9, history.loc[0, "r2"])


if __name__ == "__main__":
    unittest.main()
