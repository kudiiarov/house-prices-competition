import logging
from pathlib import Path
import tempfile
import unittest

import pandas as pd

import main
from sklearn.linear_model import LinearRegression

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

    def test_pipeline_uses_selected_categorical_features_only(self) -> None:
        data = self.make_training_data()
        X, _ = prepare_training_data(data)
        model = build_pipeline(X)

        preprocessor = model.named_steps["preprocessor"]
        categorical_features = preprocessor.transformers[1][2]

        self.assertIsInstance(model.named_steps["model"], LinearRegression)
        self.assertEqual(CATEGORICAL_FEATURES, categorical_features)
        self.assertIn("Neighborhood", categorical_features)
        self.assertIn("HouseStyle", categorical_features)
        self.assertNotIn("KitchenQual", categorical_features)
        self.assertNotIn("LotFrontage", preprocessor.transformers[0][2])

    def test_prepare_training_data_uses_notebook_cleaning(self) -> None:
        data = pd.DataFrame(
            {
                "Id": [1, 2],
                "LotFrontage": [65, None],
                "LotArea": [5000, 6200],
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
        self.assertEqual("LinearRegression", history.loc[0, "model"])
        self.assertEqual("numeric + selected nominal categories", history.loc[0, "features"])
        self.assertEqual(0.9, history.loc[0, "r2"])


if __name__ == "__main__":
    unittest.main()
