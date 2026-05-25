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

# 23 base numeric columns used in v2-numeric
BASE_NUMERIC = [
    "OverallQual",
    "OverallCond",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageArea",
    "1stFlrSF",
    "2ndFlrSF",
    "YearBuilt",
    "YearRemodAdd",
    "YrSold",
    "FullBath",
    "HalfBath",
    "BsmtFullBath",
    "BsmtHalfBath",
    "TotRmsAbvGrd",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "LotArea",
    "LotFrontage",
    "Fireplaces",
    "MasVnrArea",
    "WoodDeckSF",
    "OpenPorchSF",
]

RANDOM_STATE = 42
LOGGER = logging.getLogger("housing_prices")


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


def prepare_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare training data for the v2-numeric pipeline.

    Uses only the 23 base numeric columns. Target is log1p(SalePrice).
    """
    missing = [col for col in BASE_NUMERIC if col not in data.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    cleaned = impute_lot_frontage(data)
    cleaned = impute_mas_vnr_area(cleaned)

    X = cleaned[BASE_NUMERIC].copy()
    y_log = np.log1p(cleaned[TARGET])

    LOGGER.debug("Prepared feature matrix shape: %s", X.shape)
    return X, y_log


def prepare_prediction_data(data: pd.DataFrame) -> pd.DataFrame:
    """Prepare unlabeled rows for prediction using the v2-numeric feature set."""
    missing = [col for col in BASE_NUMERIC if col not in data.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    cleaned = impute_lot_frontage(data)
    cleaned = impute_mas_vnr_area(cleaned)
    return cleaned[BASE_NUMERIC].copy()


def build_pipeline() -> Pipeline:
    """Create preprocessing and model steps for the v2-numeric pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]
    )


def train_and_evaluate(data: pd.DataFrame, test_size: float = 0.2) -> TrainingResult:
    """Train on part of the data and evaluate on a held-out validation split.

    Computes 5-fold CV RMSE on the log target as the primary metric, and
    also reports validation metrics in dollar space for interpretability.
    """
    X, y_log = prepare_training_data(data)
    LOGGER.debug("Feature matrix shape before split: %s", X.shape)

    # 5-fold CV on the full training data for the primary metric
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

    # Train/validation split for predictions report
    X_train, X_valid, y_train_log, y_valid_log = train_test_split(
        X,
        y_log,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )
    LOGGER.debug("Training split shape: %s; validation split shape: %s", X_train.shape, X_valid.shape)

    model = build_pipeline()
    model.fit(X_train, y_train_log)

    y_pred_log = model.predict(X_valid)

    # Convert log predictions back to dollar space for reporting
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
    """Save the fitted sklearn pipeline to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Pipeline:
    """Load a previously saved sklearn pipeline from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Could not find trained model at {path}")
    return joblib.load(path)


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
