from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET = "SalePrice"
ID_COLUMN = "Id"
RANDOM_STATE = 42
LOGGER = logging.getLogger("housing_prices")

# Outlier IDs to exclude — distressed/unfinished mansion sales in cheap neighborhoods
# that don't reflect market prices (data errors or non-market transactions)
EXCLUDED_IDS = [1299, 524]

# Stage 1: base numeric columns (23)
BASE_NUMERIC = [
    "OverallQual", "OverallCond",
    "GrLivArea", "TotalBsmtSF", "GarageArea", "1stFlrSF", "2ndFlrSF",
    "YearBuilt", "YearRemodAdd", "YrSold",
    "FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath",
    "TotRmsAbvGrd", "BedroomAbvGr", "KitchenAbvGr",
    "LotArea", "LotFrontage",
    "Fireplaces", "MasVnrArea",
    "WoodDeckSF", "OpenPorchSF",
]

# Ordinal encoding maps
QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
EXPOSURE_MAP = {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4}
FINTYPE_MAP = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}
GARAGE_FINISH_MAP = {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3}

ORDINAL_MAP = {
    "ExterQual": QUALITY_MAP,
    "ExterCond": QUALITY_MAP,
    "BsmtQual": QUALITY_MAP,
    "BsmtCond": QUALITY_MAP,
    "HeatingQC": QUALITY_MAP,
    "KitchenQual": QUALITY_MAP,
    "FireplaceQu": QUALITY_MAP,
    "GarageQual": QUALITY_MAP,
    "GarageCond": QUALITY_MAP,
    "PoolQC": QUALITY_MAP,
    "BsmtExposure": EXPOSURE_MAP,
    "BsmtFinType1": FINTYPE_MAP,
    "BsmtFinType2": FINTYPE_MAP,
    "GarageFinish": GARAGE_FINISH_MAP,
}

# One-hot features
OHE_FEATURES = [
    "MSZoning", "BldgType", "HouseStyle", "Foundation",
    "RoofStyle", "Heating", "GarageType", "SaleCondition",
    "SaleType",
]

# Categorical columns filled with 'None'
CAT_FILL_NONE = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "MasVnrType",
]

# Stage 3: engineered features
ENGINEERED_FEATURES = [
    "TotalSF", "TotalSF_above", "TotalBath", "BathPerBed", "OutdoorSF",
    "HouseAge", "RemodAge", "IsNew", "IsRemod", "GarageAge",
    "HasGarage", "HasBasement", "Has2ndFloor", "HasDeck", "HasPorch",
    "HasPool", "HasEnclosedPorch", "Has3SsnPorch", "HasScreenPorch",
    "QualScore", "ExterScore", "AvgQual", "Qual_x_TotalSF", "Qual_x_Area",
    "Age_x_Qual", "BsmtFinRatio", "LowQualRatio",
]

# Stage 4: raw signals + polynomial + interaction features
STAGE_4_RAW_FEATURES = ["GarageCars", "BsmtUnfSF", "MiscVal", "PoolArea"]
STAGE_4_ENGINEERED_FEATURES = [
    "Log_LotArea", "Log_TotalSF", "Log_GrLivArea",
    "OverallQual_sq", "GrLivArea_sq",
    "Qual_x_Age", "SF_x_Age",
    "MoSold_sin", "MoSold_cos",
]

# Features dropped due to multicollinearity (|r| > 0.9 with another feature
# or wrong-sign coefficient caused by collinearity)
COLLINEAR_DROP_FEATURES = [
    "HasGarage",             # -1.000 with GarageType_None
    "YearBuilt",             # -0.999 with HouseAge
    "YearRemodAdd",          # -0.998 with RemodAge
    "TotalSF_above",         # +0.996 with GrLivArea
    "HasPool",               # +0.990 with PoolArea
    "OverallQual",           # +0.988 with OverallQual_sq; sq term stronger
    "GrLivArea",             # +0.966 with Log_GrLivArea
    "TotalSF",               # +0.954 with Log_TotalSF
    "GarageCond_ord",        # +0.959 with GarageQual_ord
    "HasFireplace",          # +0.955 with FireplaceQu_ord
    "PoolQC_ord",            # +0.937 with PoolArea
    "Qual_x_TotalSF",        # +0.945 with Qual_x_Area
    "Has2ndFloor",           # +0.911 with 2ndFlrSF
    "SaleCondition_Partial", # +0.987 with SaleType_New
    "AvgQual",               # +0.949 with OverallQual_sq
    "Qual_x_Age",            # wrong sign (-0.048), collinear with HouseAge
]

# Module-level state set during training and restored on load
_FEATURE_COLUMNS: list[str] | None = None
_NEIGHBORHOOD_STATS: pd.DataFrame | None = None


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts produced by one train/validation run.

    Attributes:
        model: Fitted sklearn pipeline.
        metrics: Validation metrics. cv_rmse_log is the CV RMSE on log1p(SalePrice).
        predictions: Actual vs predicted validation rows for manual review.
    """

    model: Pipeline
    metrics: dict[str, float]
    predictions: pd.DataFrame


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV and fail with a clear message if the file is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}")
    return pd.read_csv(path)


def impute_lot_frontage(data: pd.DataFrame) -> pd.DataFrame:
    """Impute LotFrontage by Neighborhood median, then global median fallback."""
    data = data.copy()
    if "LotFrontage" in data.columns:
        if "Neighborhood" in data.columns:
            data["LotFrontage"] = data.groupby("Neighborhood")["LotFrontage"].transform(
                lambda x: x.fillna(x.median())
            )
        data["LotFrontage"] = data["LotFrontage"].fillna(data["LotFrontage"].median())
    return data


def impute_mas_vnr_area(data: pd.DataFrame) -> pd.DataFrame:
    """Fill missing MasVnrArea with 0."""
    data = data.copy()
    if "MasVnrArea" in data.columns:
        data["MasVnrArea"] = data["MasVnrArea"].fillna(0)
    return data


def fill_categorical_na(data: pd.DataFrame) -> pd.DataFrame:
    """Fill missing categorical values with 'None' or mode as specified."""
    data = data.copy()
    for col in CAT_FILL_NONE:
        if col in data.columns:
            data[col] = data[col].fillna("None")
    if "Electrical" in data.columns:
        mode_val = data["Electrical"].mode()
        if len(mode_val) > 0:
            data["Electrical"] = data["Electrical"].fillna(mode_val[0])
    if "KitchenQual" in data.columns:
        data["KitchenQual"] = data["KitchenQual"].fillna("TA")
    if "Functional" in data.columns:
        data["Functional"] = data["Functional"].fillna("Typ")
    return data


def impute_numeric_na(data: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values that appear in test data."""
    data = data.copy()
    for col in ["TotalBsmtSF", "GarageArea", "BsmtFullBath", "BsmtHalfBath", "BsmtFinSF1", "BsmtFinSF2"]:
        if col in data.columns:
            data[col] = data[col].fillna(0)
    return data


def encode_ordinal(data: pd.DataFrame) -> pd.DataFrame:
    """Create ordinal encoded columns from categorical quality/finish/exposure maps."""
    data = data.copy()
    for col, mapping in ORDINAL_MAP.items():
        if col in data.columns:
            data[f"{col}_ord"] = data[col].map(mapping)
    if "Functional" in data.columns:
        data["Functional_ord"] = data["Functional"].map(
            {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7}
        )
    if "LandSlope" in data.columns:
        data["LandSlope_ord"] = data["LandSlope"].map({"Gtl": 1, "Mod": 2, "Sev": 3})
    if "PavedDrive" in data.columns:
        data["PavedDrive_ord"] = data["PavedDrive"].map({"N": 0, "P": 1, "Y": 2})
    return data


def encode_binary(data: pd.DataFrame) -> pd.DataFrame:
    """Create binary indicator columns."""
    data = data.copy()
    if "CentralAir" in data.columns:
        data["CentralAir_bin"] = (data["CentralAir"] == "Y").astype(int)
    if "Fireplaces" in data.columns:
        data["HasFireplace"] = (data["Fireplaces"] > 0).astype(int)
    return data


def encode_one_hot(data: pd.DataFrame) -> pd.DataFrame:
    """Create one-hot encoded columns for categorical features."""
    data = data.copy()
    for col in OHE_FEATURES:
        if col in data.columns:
            dummies = pd.get_dummies(data[col], prefix=col, drop_first=False)
            data = pd.concat([data, dummies], axis=1)
    return data


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add stage-3 engineered aggregate, age, binary, and quality composite features."""
    data = data.copy()

    # 3.1 Aggregates
    data["TotalSF"] = data["TotalBsmtSF"] + data["1stFlrSF"] + data["2ndFlrSF"]
    data["TotalSF_above"] = data["1stFlrSF"] + data["2ndFlrSF"]
    data["TotalBath"] = (
        data["FullBath"]
        + 0.5 * data["HalfBath"]
        + data["BsmtFullBath"]
        + 0.5 * data["BsmtHalfBath"]
    )
    data["BathPerBed"] = data["TotalBath"] / (data["BedroomAbvGr"] + 1)

    porch_cols = ["WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
    data["OutdoorSF"] = sum(data[col] for col in porch_cols if col in data.columns)

    # 3.2 Age & Timing
    data["HouseAge"] = (data["YrSold"] - data["YearBuilt"]).clip(lower=0)
    data["RemodAge"] = data["YrSold"] - data["YearRemodAdd"]
    data["IsNew"] = (data["YearBuilt"] == data["YrSold"]).astype(int)
    data["IsRemod"] = (data["YearRemodAdd"] != data["YearBuilt"]).astype(int)

    if "GarageYrBlt" in data.columns:
        data["GarageAge"] = (data["YrSold"] - data["GarageYrBlt"]).clip(upper=200)
        data["GarageAge"] = data["GarageAge"].fillna(data["HouseAge"])
    else:
        data["GarageAge"] = data["HouseAge"]

    # 3.3 Binary Indicators
    data["HasGarage"] = (data["GarageArea"] > 0).astype(int)
    data["HasBasement"] = (data["TotalBsmtSF"] > 0).astype(int)
    data["Has2ndFloor"] = (data["2ndFlrSF"] > 0).astype(int)
    data["HasDeck"] = (data["WoodDeckSF"] > 0).astype(int)
    data["HasPorch"] = (data["OpenPorchSF"] > 0).astype(int)

    if "PoolArea" in data.columns:
        data["HasPool"] = (data["PoolArea"] > 0).astype(int)
    else:
        data["HasPool"] = 0

    if "EnclosedPorch" in data.columns:
        data["HasEnclosedPorch"] = (data["EnclosedPorch"] > 0).astype(int)
    else:
        data["HasEnclosedPorch"] = 0

    if "3SsnPorch" in data.columns:
        data["Has3SsnPorch"] = (data["3SsnPorch"] > 0).astype(int)
    else:
        data["Has3SsnPorch"] = 0

    if "ScreenPorch" in data.columns:
        data["HasScreenPorch"] = (data["ScreenPorch"] > 0).astype(int)
    else:
        data["HasScreenPorch"] = 0

    # 3.4 Quality Composites
    data["QualScore"] = data["OverallQual"] * data["OverallCond"]
    data["ExterScore"] = data["ExterQual_ord"] * data["ExterCond_ord"]
    data["AvgQual"] = (data["OverallQual"] + data["ExterQual_ord"] + data["KitchenQual_ord"]) / 3
    data["Qual_x_TotalSF"] = data["OverallQual"] * data["TotalSF"] / 1000
    data["Qual_x_Area"] = data["OverallQual"] * data["GrLivArea"] / 1000
    data["Age_x_Qual"] = data["HouseAge"] * data["OverallQual"]

    if "BsmtFinSF1" in data.columns and "BsmtFinSF2" in data.columns:
        data["BsmtFinRatio"] = (data["BsmtFinSF1"] + data["BsmtFinSF2"]) / (data["TotalBsmtSF"] + 1)
    else:
        data["BsmtFinRatio"] = 0

    if "LowQualFinSF" in data.columns:
        data["LowQualRatio"] = data["LowQualFinSF"] / (data["TotalSF"] + 1)
    else:
        data["LowQualRatio"] = 0

    return data


def add_stage_4_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add stage-4 raw signals, log transforms, polynomials, and interactions."""
    data = data.copy()

    # 4.1 Impute raw signals
    for col in STAGE_4_RAW_FEATURES:
        if col in data.columns:
            data[col] = data[col].fillna(0)

    # 4.2 Cyclical month encoding
    if "MoSold" in data.columns:
        data["MoSold_sin"] = np.sin(2 * np.pi * data["MoSold"] / 12)
        data["MoSold_cos"] = np.cos(2 * np.pi * data["MoSold"] / 12)

    # 4.3 Log transforms
    if "LotArea" in data.columns:
        data["Log_LotArea"] = np.log1p(data["LotArea"])
    if "TotalSF" in data.columns:
        data["Log_TotalSF"] = np.log1p(data["TotalSF"])
    if "GrLivArea" in data.columns:
        data["Log_GrLivArea"] = np.log1p(data["GrLivArea"])

    # 4.4 Polynomial terms
    if "OverallQual" in data.columns:
        data["OverallQual_sq"] = data["OverallQual"] ** 2
    if "GrLivArea" in data.columns:
        data["GrLivArea_sq"] = (data["GrLivArea"] / 1000) ** 2

    # 4.5 Non-collinear interactions
    if "OverallQual" in data.columns and "HouseAge" in data.columns:
        data["Qual_x_Age"] = data["OverallQual"] * np.log1p(data["HouseAge"])
    if "TotalSF" in data.columns and "HouseAge" in data.columns:
        data["SF_x_Age"] = data["TotalSF"] * np.log1p(data["HouseAge"])

    return data


def encode_target(data: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
    """Create neighborhood target encoding with smoothing.

    During training (y provided) the stats are computed and cached globally.
    During prediction (y is None) cached stats are reused.
    """
    global _NEIGHBORHOOD_STATS
    data = data.copy()
    if "Neighborhood" not in data.columns:
        raise ValueError("Neighborhood column required for target encoding")

    if y is not None:
        target_mean = y.mean()
        temp = pd.DataFrame({"Neighborhood": data["Neighborhood"], "SalePrice": y})
        neigh_stats = temp.groupby("Neighborhood")["SalePrice"].agg(["mean", "count"])
        neigh_stats["smoothed"] = (
            neigh_stats["mean"] * neigh_stats["count"] + target_mean * 10
        ) / (neigh_stats["count"] + 10)
        _NEIGHBORHOOD_STATS = neigh_stats

    if _NEIGHBORHOOD_STATS is None:
        raise RuntimeError(
            "Neighborhood stats not computed. Run prepare_training_data first."
        )

    data["Neighborhood_te"] = data["Neighborhood"].map(_NEIGHBORHOOD_STATS["smoothed"])
    return data


def _assemble_features(data: pd.DataFrame) -> pd.DataFrame:
    """Assemble the final feature matrix from preprocessed data."""
    ordinal_cols = [f"{col}_ord" for col in ORDINAL_MAP.keys()] + [
        "Functional_ord", "LandSlope_ord", "PavedDrive_ord"
    ]
    binary_cols = ["CentralAir_bin", "HasFireplace"]
    ohe_cols = [c for c in data.columns if any(c.startswith(f"{f}_") for f in OHE_FEATURES)]
    te_cols = ["Neighborhood_te"]

    stage4_features = (
        BASE_NUMERIC
        + ENGINEERED_FEATURES
        + STAGE_4_RAW_FEATURES
        + STAGE_4_ENGINEERED_FEATURES
        + ordinal_cols
        + binary_cols
        + ohe_cols
        + te_cols
    )
    available = [c for c in stage4_features if c in data.columns and c not in COLLINEAR_DROP_FEATURES]
    missing = [c for c in stage4_features if c not in data.columns]
    if missing:
        LOGGER.debug("Missing expected features (will be zero-filled): %s", missing)
    return data[available].copy()


def prepare_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare training data for the v2-stage-4 pipeline.

    Applies stage-1 imputation, stage-2 encodings, stage-3 engineered features,
    stage-4 raw signals/polynomials/interactions, and assembles the final feature
    matrix. Target is log1p(SalePrice).
    """
    global _FEATURE_COLUMNS
    data = data.copy()
    if ID_COLUMN in data.columns:
        excluded = data[data[ID_COLUMN].isin(EXCLUDED_IDS)]
        if not excluded.empty:
            LOGGER.debug("Excluding outlier IDs: %s", excluded[ID_COLUMN].tolist())
        data = data[~data[ID_COLUMN].isin(EXCLUDED_IDS)]
    data = impute_lot_frontage(data)
    data = impute_mas_vnr_area(data)
    data = fill_categorical_na(data)
    data = impute_numeric_na(data)
    data = encode_ordinal(data)
    data = add_engineered_features(data)
    data = add_stage_4_features(data)
    data = encode_binary(data)
    data = encode_one_hot(data)
    data = encode_target(data, y=data[TARGET])

    X = _assemble_features(data)
    _FEATURE_COLUMNS = X.columns.tolist()

    y_log = np.log1p(data[TARGET])
    LOGGER.debug("Prepared feature matrix shape: %s", X.shape)
    return X, y_log


def prepare_prediction_data(data: pd.DataFrame) -> pd.DataFrame:
    """Prepare unlabeled rows for prediction using the v2-stage-4 feature set."""
    global _FEATURE_COLUMNS
    data = data.copy()
    data = impute_lot_frontage(data)
    data = impute_mas_vnr_area(data)
    data = fill_categorical_na(data)
    data = impute_numeric_na(data)
    data = encode_ordinal(data)
    data = add_engineered_features(data)
    data = add_stage_4_features(data)
    data = encode_binary(data)
    data = encode_one_hot(data)
    data = encode_target(data, y=None)

    X = _assemble_features(data)
    if _FEATURE_COLUMNS is not None:
        X = X.reindex(columns=_FEATURE_COLUMNS, fill_value=0)
    return X


def build_pipeline() -> Pipeline:
    """Create preprocessing and model steps for the v2-stage-4 pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=300.0)),
        ]
    )


def train_and_evaluate(data: pd.DataFrame, test_size: float = 0.2) -> TrainingResult:
    """Train on part of the data and evaluate on a held-out validation split.

    Computes 5-fold CV RMSE on the log target as the primary metric, and
    also reports validation metrics in dollar space for interpretability.
    """
    X, y_log = prepare_training_data(data)
    LOGGER.debug("Feature matrix shape before split: %s", X.shape)

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        build_pipeline(),
        X,
        y_log,
        cv=kf,
        scoring="neg_root_mean_squared_error",
    )
    cv_rmse_log = float(-cv_scores.mean())
    LOGGER.debug("CV RMSE (log): %.5f", cv_rmse_log)

    X_train, X_valid, y_train_log, y_valid_log = train_test_split(
        X,
        y_log,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )
    LOGGER.debug(
        "Training split shape: %s; validation split shape: %s", X_train.shape, X_valid.shape
    )

    model = build_pipeline()
    model.fit(X_train, y_train_log)

    y_pred_log = model.predict(X_valid)
    y_valid_dollars = np.expm1(y_valid_log)
    y_pred_dollars = np.expm1(y_pred_log)

    metrics = {
        "cv_rmse_log": cv_rmse_log,
        "mae": mean_absolute_error(y_valid_dollars, y_pred_dollars),
        "rmse": mean_squared_error(y_valid_dollars, y_pred_dollars) ** 0.5,
        "r2": r2_score(y_valid_dollars, y_pred_dollars),
    }

    predictions = pd.DataFrame(
        {
            "actual": y_valid_dollars,
            "predicted": y_pred_dollars,
            "error": y_valid_dollars - y_pred_dollars,
        }
    ).sort_index()

    return TrainingResult(model=model, metrics=metrics, predictions=predictions)


def fit_full_model(data: pd.DataFrame) -> Pipeline:
    """Train the final model on all available labeled rows."""
    X, y_log = prepare_training_data(data)
    model = build_pipeline()
    model.fit(X, y_log)
    return model


def save_model(model: Pipeline, path: Path) -> None:
    """Save the fitted sklearn pipeline and feature artifacts to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "pipeline": model,
        "feature_columns": _FEATURE_COLUMNS,
        "neighborhood_stats": _NEIGHBORHOOD_STATS,
    }
    joblib.dump(artifacts, path)


def load_model(path: Path) -> Pipeline:
    """Load a previously saved sklearn pipeline and restore feature artifacts."""
    global _FEATURE_COLUMNS, _NEIGHBORHOOD_STATS
    if not path.exists():
        raise FileNotFoundError(f"Could not find trained model at {path}")
    artifacts = joblib.load(path)
    _FEATURE_COLUMNS = artifacts.get("feature_columns")
    _NEIGHBORHOOD_STATS = artifacts.get("neighborhood_stats")
    return artifacts["pipeline"]


def make_submission(model: Pipeline, test_data: pd.DataFrame) -> pd.DataFrame:
    """Predict house prices for Kaggle test data in submission format."""
    if ID_COLUMN not in test_data.columns:
        raise ValueError(f"Expected id column {ID_COLUMN!r} in test data")

    X_test = prepare_prediction_data(test_data)
    log_predictions = model.predict(X_test)
    predictions = np.expm1(log_predictions)
    return pd.DataFrame(
        {
            ID_COLUMN: test_data[ID_COLUMN],
            TARGET: predictions,
        }
    )
