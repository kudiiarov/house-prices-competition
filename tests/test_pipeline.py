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
    ENGINEERED_FEATURES,
    OHE_FEATURES,
    ORDINAL_MAP,
    STAGE_4_ENGINEERED_FEATURES,
    STAGE_4_RAW_FEATURES,
    add_engineered_features,
    add_stage_4_features,
    build_pipeline,
    encode_binary,
    encode_one_hot,
    encode_ordinal,
    encode_target,
    fill_categorical_na,
    impute_lot_frontage,
    impute_mas_vnr_area,
    prepare_prediction_data,
    prepare_training_data,
    train_and_evaluate,
)


class PipelineTests(unittest.TestCase):
    def make_training_data(self) -> pd.DataFrame:
        """Minimal synthetic data covering all stage-4 columns."""
        return pd.DataFrame(
            {
                # Identifiers & target
                "Id": [1, 2, 3, 4, 5, 6],
                "SalePrice": [120000, 145000, 160000, 210000, 260000, 320000],
                "Neighborhood": ["A", "A", "B", "B", "C", "C"],
                # BASE_NUMERIC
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
                # Additional raw columns for engineered features
                "EnclosedPorch": [0, 5, 0, 10, 0, 15],
                "3SsnPorch": [0, 0, 5, 0, 10, 0],
                "ScreenPorch": [0, 10, 0, 20, 0, 30],
                "PoolArea": [0, 100, 0, 200, 0, 300],
                "GarageYrBlt": [2000, None, 2005, 2008, 2010, 2015],
                "BsmtFinSF1": [600, 700, 800, 900, 1000, 1100],
                "BsmtFinSF2": [100, 100, 100, 100, 100, 100],
                "LowQualFinSF": [0, 50, 0, 100, 0, 150],
                # Categorical NA fill columns
                "PoolQC": [None, "Ex", None, "Gd", None, None],
                "MiscFeature": [None, "Shed", None, "Gar2", None, None],
                "Alley": [None, "Grvl", None, "Pave", None, None],
                "Fence": [None, "GdPrv", None, "MnPrv", None, None],
                "FireplaceQu": [None, "Ex", None, "Gd", "TA", None],
                "GarageType": ["Attchd", "Detchd", "BuiltIn", "Attchd", "Basment", "Attchd"],
                "GarageFinish": ["Fin", "RFn", "Unf", "Fin", "Unf", "RFn"],
                "GarageQual": ["TA", "Fa", "Gd", "Ex", "TA", "Gd"],
                "GarageCond": ["TA", "Fa", "Gd", "Ex", "TA", "Gd"],
                "BsmtQual": ["TA", "Gd", "Ex", "Fa", "TA", "Gd"],
                "BsmtCond": ["TA", "Gd", "Ex", "Fa", "TA", "Gd"],
                "BsmtExposure": ["No", "Av", "Gd", "Mn", "No", "Av"],
                "BsmtFinType1": ["GLQ", "ALQ", "BLQ", "Rec", "LwQ", "Unf"],
                "BsmtFinType2": ["Unf", "Rec", "LwQ", "BLQ", "ALQ", "GLQ"],
                "MasVnrType": ["None", "BrkFace", "None", "Stone", "BrkFace", "None"],
                "Electrical": ["SBrkr", "FuseA", "SBrkr", "FuseF", "SBrkr", "SBrkr"],
                # Ordinal source columns
                "ExterQual": ["TA", "Gd", "Ex", "Fa", "TA", "Gd"],
                "ExterCond": ["TA", "Gd", "Ex", "Fa", "TA", "Gd"],
                "HeatingQC": ["TA", "Gd", "Ex", "Fa", "TA", "Gd"],
                "KitchenQual": ["TA", "Gd", "Ex", "Fa", "TA", "Gd"],
                # Other ordinal / binary / OHE source columns
                "Functional": ["Typ", "Min1", "Min2", "Mod", "Maj1", "Maj2"],
                "LandSlope": ["Gtl", "Mod", "Sev", "Gtl", "Mod", "Sev"],
                "PavedDrive": ["Y", "P", "N", "Y", "P", "N"],
                "CentralAir": ["Y", "N", "Y", "N", "Y", "N"],
                # OHE source columns
                "MSZoning": ["RL", "RL", "RM", "RM", "RL", "FV"],
                "BldgType": ["1Fam", "1Fam", "Duplex", "1Fam", "TwnhsE", "1Fam"],
                "HouseStyle": ["1Story", "2Story", "1Story", "2Story", "1Story", "2Story"],
                "Foundation": ["PConc", "CBlock", "BrkTil", "PConc", "PConc", "CBlock"],
                "RoofStyle": ["Gable", "Hip", "Gable", "Flat", "Hip", "Gable"],
                "Heating": ["GasA", "GasA", "GasW", "GasA", "Grav", "GasA"],
                "SaleCondition": ["Normal", "Normal", "Partial", "Abnorml", "Normal", "Partial"],
                # Stage 4 raw columns
                "SaleType": ["WD", "WD", "New", "COD", "WD", "New"],
                "GarageCars": [1, 2, 1, 2, 3, 2],
                "BsmtUnfSF": [200, 100, 0, 200, 100, 0],
                "MoSold": [1, 4, 7, 10, 3, 6],
                "MiscVal": [0, 500, 0, 1000, 0, 2000],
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
        self.assertTrue(np.allclose(y_log.values, np.log1p(data["SalePrice"].values)))

    def test_prepare_training_data_imputes_lot_frontage_by_neighborhood(self) -> None:
        data = self.make_training_data()
        X, _ = prepare_training_data(data)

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

    def test_fill_categorical_na_fills_none_and_mode(self) -> None:
        data = pd.DataFrame(
            {
                "PoolQC": [None, "Ex"],
                "Electrical": [None, "SBrkr"],
                "Alley": [None, "Grvl"],
            }
        )
        result = fill_categorical_na(data)
        self.assertEqual("None", result.loc[0, "PoolQC"])
        self.assertEqual("SBrkr", result.loc[0, "Electrical"])
        self.assertEqual("None", result.loc[0, "Alley"])

    def test_encode_ordinal_maps_quality_correctly(self) -> None:
        data = pd.DataFrame(
            {
                "ExterQual": ["Po", "TA", "Ex"],
                "BsmtExposure": ["None", "Av", "Gd"],
                "GarageFinish": ["None", "Unf", "Fin"],
                "Functional": ["Sal", "Typ", "Mod"],
                "LandSlope": ["Gtl", "Mod", "Sev"],
                "PavedDrive": ["N", "P", "Y"],
            }
        )
        result = encode_ordinal(data)
        self.assertEqual(1, result.loc[0, "ExterQual_ord"])
        self.assertEqual(3, result.loc[1, "ExterQual_ord"])
        self.assertEqual(5, result.loc[2, "ExterQual_ord"])
        self.assertEqual(0, result.loc[0, "BsmtExposure_ord"])
        self.assertEqual(3, result.loc[1, "BsmtExposure_ord"])
        self.assertEqual(4, result.loc[2, "BsmtExposure_ord"])
        self.assertEqual(0, result.loc[0, "GarageFinish_ord"])
        self.assertEqual(1, result.loc[1, "GarageFinish_ord"])
        self.assertEqual(3, result.loc[2, "GarageFinish_ord"])
        self.assertEqual(0, result.loc[0, "Functional_ord"])
        self.assertEqual(7, result.loc[1, "Functional_ord"])
        self.assertEqual(4, result.loc[2, "Functional_ord"])
        self.assertEqual(1, result.loc[0, "LandSlope_ord"])
        self.assertEqual(2, result.loc[1, "LandSlope_ord"])
        self.assertEqual(3, result.loc[2, "LandSlope_ord"])
        self.assertEqual(0, result.loc[0, "PavedDrive_ord"])
        self.assertEqual(1, result.loc[1, "PavedDrive_ord"])
        self.assertEqual(2, result.loc[2, "PavedDrive_ord"])

    def test_encode_binary_creates_correct_columns(self) -> None:
        data = pd.DataFrame(
            {
                "CentralAir": ["Y", "N", "Y"],
                "Fireplaces": [0, 1, 2],
            }
        )
        result = encode_binary(data)
        self.assertListEqual([1, 0, 1], result["CentralAir_bin"].tolist())
        self.assertListEqual([0, 1, 1], result["HasFireplace"].tolist())

    def test_encode_one_hot_creates_dummy_columns(self) -> None:
        data = pd.DataFrame({"MSZoning": ["RL", "RM", "RL"], "BldgType": ["1Fam", "Duplex", "1Fam"]})
        result = encode_one_hot(data)
        self.assertIn("MSZoning_RL", result.columns)
        self.assertIn("MSZoning_RM", result.columns)
        self.assertIn("BldgType_1Fam", result.columns)
        self.assertIn("BldgType_Duplex", result.columns)
        self.assertEqual(1, result.loc[0, "MSZoning_RL"])
        self.assertEqual(0, result.loc[0, "MSZoning_RM"])

    def test_encode_target_computes_smoothed_mean(self) -> None:
        data = pd.DataFrame({"Neighborhood": ["A", "A", "B", "B", "C"]})
        y = pd.Series([100000, 120000, 200000, 220000, 300000])
        result = encode_target(data, y=y)
        self.assertIn("Neighborhood_te", result.columns)
        self.assertEqual(175000.0, result.loc[0, "Neighborhood_te"])
        self.assertAlmostEqual(191666.67, result.loc[2, "Neighborhood_te"], places=-1)

    def test_add_engineered_features_creates_expected_columns(self) -> None:
        data = self.make_training_data()
        data = encode_ordinal(data)
        result = add_engineered_features(data)

        for col in ENGINEERED_FEATURES:
            self.assertIn(col, result.columns, f"Missing engineered feature: {col}")

    def test_add_engineered_features_computes_totals_correctly(self) -> None:
        data = self.make_training_data()
        data = encode_ordinal(data)
        result = add_engineered_features(data)

        # Row 0: TotalBsmtSF=800, 1stFlrSF=900, 2ndFlrSF=0 -> TotalSF=1700
        self.assertEqual(1700, result.loc[0, "TotalSF"])
        self.assertEqual(900, result.loc[0, "TotalSF_above"])
        # TotalBath = 1 + 0 + 0 + 0 = 1
        self.assertEqual(1.0, result.loc[0, "TotalBath"])
        # BathPerBed = 1 / (2+1) = 0.333...
        self.assertAlmostEqual(1 / 3, result.loc[0, "BathPerBed"], places=5)
        # OutdoorSF = 0 + 10 + 0 + 0 + 0 = 10
        self.assertEqual(10, result.loc[0, "OutdoorSF"])

    def test_add_engineered_features_computes_age_correctly(self) -> None:
        data = self.make_training_data()
        data = encode_ordinal(data)
        result = add_engineered_features(data)

        # Row 0: YrSold=2020, YearBuilt=1990 -> HouseAge=30
        self.assertEqual(30, result.loc[0, "HouseAge"])
        # RemodAge = 2020 - 1995 = 25
        self.assertEqual(25, result.loc[0, "RemodAge"])
        # IsNew = 0, IsRemod = 1
        self.assertEqual(0, result.loc[0, "IsNew"])
        self.assertEqual(1, result.loc[0, "IsRemod"])
        # GarageAge = 2020 - 2000 = 20
        self.assertEqual(20, result.loc[0, "GarageAge"])
        # Row 1: GarageYrBlt is None -> GarageAge = HouseAge = 25
        self.assertEqual(25, result.loc[1, "GarageAge"])

    def test_add_engineered_features_computes_binary_indicators(self) -> None:
        data = self.make_training_data()
        data = encode_ordinal(data)
        result = add_engineered_features(data)

        self.assertEqual(1, result.loc[0, "HasGarage"])
        self.assertEqual(1, result.loc[0, "HasBasement"])
        self.assertEqual(0, result.loc[0, "Has2ndFloor"])
        self.assertEqual(0, result.loc[0, "HasDeck"])
        self.assertEqual(1, result.loc[0, "HasPorch"])
        self.assertEqual(0, result.loc[0, "HasPool"])
        self.assertEqual(0, result.loc[0, "HasEnclosedPorch"])
        self.assertEqual(0, result.loc[0, "Has3SsnPorch"])
        self.assertEqual(0, result.loc[0, "HasScreenPorch"])
        self.assertEqual(1, result.loc[1, "HasDeck"])
        self.assertEqual(1, result.loc[1, "HasPool"])
        self.assertEqual(1, result.loc[1, "HasScreenPorch"])

    def test_add_engineered_features_computes_quality_composites(self) -> None:
        data = self.make_training_data()
        data = encode_ordinal(data)
        result = add_engineered_features(data)

        # Row 0: OverallQual=5, OverallCond=5 -> QualScore=25
        self.assertEqual(25, result.loc[0, "QualScore"])
        # ExterQual_ord=3, ExterCond_ord=3 -> ExterScore=9
        self.assertEqual(9, result.loc[0, "ExterScore"])
        # AvgQual = (5 + 3 + 3) / 3 = 11/3
        self.assertAlmostEqual(11 / 3, result.loc[0, "AvgQual"], places=5)
        # Qual_x_TotalSF = 5 * 1700 / 1000 = 8.5
        self.assertAlmostEqual(8.5, result.loc[0, "Qual_x_TotalSF"], places=5)
        # Qual_x_Area = 5 * 1200 / 1000 = 6.0
        self.assertAlmostEqual(6.0, result.loc[0, "Qual_x_Area"], places=5)
        # Age_x_Qual = 30 * 5 = 150
        self.assertEqual(150, result.loc[0, "Age_x_Qual"])
        # BsmtFinRatio = (600+100)/(800+1) = 700/801
        self.assertAlmostEqual(700 / 801, result.loc[0, "BsmtFinRatio"], places=5)
        # LowQualRatio = 0/(1700+1) = 0
        self.assertEqual(0.0, result.loc[0, "LowQualRatio"])

    def test_add_stage_4_features_creates_expected_columns(self) -> None:
        data = self.make_training_data()
        data = fill_categorical_na(data)
        data = encode_ordinal(data)
        data = add_engineered_features(data)
        data = add_stage_4_features(data)
        data = encode_one_hot(data)

        for col in STAGE_4_RAW_FEATURES:
            self.assertIn(col, data.columns)
        for col in STAGE_4_ENGINEERED_FEATURES:
            self.assertIn(col, data.columns)
        # SaleType should be one-hot encoded
        self.assertIn("SaleType_WD", data.columns)

    def test_add_stage_4_features_computes_logs_and_polynomials(self) -> None:
        data = self.make_training_data()
        data = encode_ordinal(data)
        data = add_engineered_features(data)
        result = add_stage_4_features(data)

        # Row 0: LotArea=5000 -> Log_LotArea=log(5001)
        self.assertAlmostEqual(np.log1p(5000), result.loc[0, "Log_LotArea"], places=5)
        # TotalSF=1700 -> Log_TotalSF=log(1701)
        self.assertAlmostEqual(np.log1p(1700), result.loc[0, "Log_TotalSF"], places=5)
        # OverallQual=5 -> OverallQual_sq=25
        self.assertEqual(25, result.loc[0, "OverallQual_sq"])
        # GrLivArea=1200 -> GrLivArea_sq=(1.2)^2=1.44
        self.assertAlmostEqual(1.44, result.loc[0, "GrLivArea_sq"], places=5)

    def test_add_stage_4_features_computes_interactions(self) -> None:
        data = self.make_training_data()
        data = encode_ordinal(data)
        data = add_engineered_features(data)
        result = add_stage_4_features(data)

        # Row 0: OverallQual=5, HouseAge=30 -> Qual_x_Age = 5 * log(31)
        self.assertAlmostEqual(5 * np.log1p(30), result.loc[0, "Qual_x_Age"], places=5)
        # TotalSF=1700, HouseAge=30 -> SF_x_Age = 1700 * log(31)
        self.assertAlmostEqual(1700 * np.log1p(30), result.loc[0, "SF_x_Age"], places=5)

    def test_add_stage_4_features_computes_cyclical_mosold(self) -> None:
        data = self.make_training_data()
        result = add_stage_4_features(data)

        # MoSold values: [1, 4, 7, 10, 3, 6]
        # sin(2*pi*1/12) = sin(pi/6) = 0.5
        self.assertAlmostEqual(0.5, result.loc[0, "MoSold_sin"], places=5)
        # cos(2*pi*1/12) = cos(pi/6) = sqrt(3)/2
        self.assertAlmostEqual(np.sqrt(3) / 2, result.loc[0, "MoSold_cos"], places=5)

    def test_add_stage_4_features_imputes_missing_raw(self) -> None:
        data = pd.DataFrame({"GarageCars": [1, None, 2], "BsmtUnfSF": [100, 200, None], "MiscVal": [0, None, 500]})
        result = add_stage_4_features(data)
        self.assertEqual(1, result.loc[0, "GarageCars"])
        self.assertEqual(0, result.loc[1, "GarageCars"])
        self.assertEqual(100, result.loc[0, "BsmtUnfSF"])
        self.assertEqual(0, result.loc[2, "BsmtUnfSF"])
        self.assertEqual(0, result.loc[1, "MiscVal"])

    def test_prepare_prediction_data_aligns_to_training_columns(self) -> None:
        train_data = self.make_training_data()
        X_train, _ = prepare_training_data(train_data)
        train_cols = list(X_train.columns)

        test_data = self.make_training_data().iloc[:3].drop(columns=["SalePrice"])
        test_data.loc[test_data.index, "MSZoning"] = ["RL", "RL", "RL"]

        X_test = prepare_prediction_data(test_data)

        self.assertEqual(train_cols, list(X_test.columns))
        self.assertFalse(X_test.isnull().any().any())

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
                metrics={"cv_rmse_log": 0.15, "mae": 15000.0, "rmse": 22000.0, "r2": 0.9},
                train_path=Path("data/raw/train.csv"),
                validation_path=Path("reports/validation_predictions.csv"),
                model_path=Path("models/house_price_model.joblib"),
                submission_path=None,
                training_rows=1452,
                feature_count=120,
            )
            history = pd.read_csv(history_path)

        self.assertEqual(1, len(history))
        self.assertEqual(
            "Ridge(alpha=10.0) with StandardScaler, log-target, stage-4 features",
            history.loc[0, "model"],
        )
        self.assertEqual(
            "v2-stage-4 (stage-3 + GarageCars/SaleType/logs/polynomials/interactions)",
            history.loc[0, "features"],
        )
        self.assertEqual(0.15, history.loc[0, "cv_rmse_log"])
        self.assertEqual(0.9, history.loc[0, "r2"])


if __name__ == "__main__":
    unittest.main()
