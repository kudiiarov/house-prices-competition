from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET = "SalePrice"
ID_COLUMN = "Id"
CATEGORICAL_FEATURES = [
    "MSZoning",
    "Alley",
    "LandContour",
    "LotConfig",
    "Neighborhood",
    "Condition1",
    "BldgType",
    "HouseStyle",
    "RoofStyle",
    "Exterior1st",
    "Exterior2nd",
    "MasVnrType",
    "Foundation",
    "Heating",
    "Electrical",
    "GarageType",
    "SaleType",
    "SaleCondition",
]
DROP_NUMERIC_COLUMNS = [ID_COLUMN, "LotFrontage"]
RANDOM_STATE = 42
LOGGER = logging.getLogger("housing_prices")


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts produced by one train/validation run.

    Attributes:
        model: Fitted sklearn pipeline.
        metrics: Validation metrics in house-price dollars, plus R2 score.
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


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs from the target column we want to predict."""
    if TARGET not in data.columns:
        raise ValueError(f"Expected target column {TARGET!r} in training data")

    y = data[TARGET]
    X = data.drop(columns=[TARGET])
    return X, y


def prepare_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare training data for numeric plus selected nominal categories.

    This keeps the notebook's numeric cleaning, then adds only the explicit
    nominal categorical columns chosen for one-hot encoding. We do not encode
    every object column blindly.
    """
    missing_features = [feature for feature in CATEGORICAL_FEATURES if feature not in data.columns]
    if missing_features:
        raise ValueError(f"Missing expected categorical columns: {missing_features}")

    cleaned = data.dropna(subset=["MasVnrArea"]).copy()
    y = cleaned[TARGET]
    X_numeric = cleaned.select_dtypes(include="number").drop(
        columns=[TARGET, *DROP_NUMERIC_COLUMNS],
        errors="ignore",
    )
    X_numeric["GarageYrBlt"] = X_numeric["GarageYrBlt"].fillna(0)

    X = X_numeric.copy()
    X[CATEGORICAL_FEATURES] = cleaned[CATEGORICAL_FEATURES]
    LOGGER.debug("Prepared feature matrix shape: %s", X.shape)
    return X, y


def prepare_prediction_data(data: pd.DataFrame) -> pd.DataFrame:
    """Prepare unlabeled rows for prediction using the selected feature set."""
    missing_features = [feature for feature in CATEGORICAL_FEATURES if feature not in data.columns]
    if missing_features:
        raise ValueError(f"Missing expected categorical columns: {missing_features}")

    X_numeric = data.select_dtypes(include="number").drop(
        columns=DROP_NUMERIC_COLUMNS,
        errors="ignore",
    )
    if "GarageYrBlt" in X_numeric.columns:
        X_numeric["GarageYrBlt"] = X_numeric["GarageYrBlt"].fillna(0)

    X = X_numeric.copy()
    X[CATEGORICAL_FEATURES] = data[CATEGORICAL_FEATURES]
    return X


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    """Create preprocessing and model steps from the selected features.

    This intentionally encodes only ``CATEGORICAL_FEATURES``. Other object
    columns are ignored unless we deliberately add them to that list.
    """
    numeric_features = features.select_dtypes(include="number").columns.tolist()
    categorical_features = CATEGORICAL_FEATURES

    LOGGER.debug("Numeric features: %s", numeric_features)
    LOGGER.debug("Categorical features: %s", categorical_features)

    # Preprocessing lives inside the saved model, so prediction uses the same
    # transformations as training.
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]
    )


def train_and_evaluate(data: pd.DataFrame, test_size: float = 0.2) -> TrainingResult:
    """Train on part of the data and evaluate on a held-out validation split."""
    X, y = prepare_training_data(data)
    LOGGER.debug("Feature matrix shape before split: %s", X.shape)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )
    LOGGER.debug("Training split shape: %s; validation split shape: %s", X_train.shape, X_valid.shape)

    model = build_pipeline(X_train)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_valid)
    metrics = {
        "mae": mean_absolute_error(y_valid, y_pred),
        "rmse": mean_squared_error(y_valid, y_pred) ** 0.5,
        "r2": r2_score(y_valid, y_pred),
    }
    predictions = pd.DataFrame(
        {
            "actual": y_valid,
            "predicted": y_pred,
            "error": y_valid - y_pred,
        }
    ).sort_index()

    return TrainingResult(model=model, metrics=metrics, predictions=predictions)


def fit_full_model(data: pd.DataFrame) -> Pipeline:
    """Train the final model on all available labeled rows."""
    X, y = prepare_training_data(data)
    model = build_pipeline(X)
    model.fit(X, y)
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
    predictions = model.predict(X_test)
    return pd.DataFrame(
        {
            ID_COLUMN: test_data[ID_COLUMN],
            TARGET: predictions,
        }
    )
