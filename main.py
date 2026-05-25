from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.housing_prices.pipeline import TARGET
from src.housing_prices.pipeline import (
    fit_full_model,
    load_csv,
    make_submission,
    prepare_training_data,
    save_model,
    train_and_evaluate,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
DEFAULT_TEST_PATH = PROJECT_ROOT / "data" / "raw" / "test.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.joblib"
DEFAULT_VALIDATION_PATH = PROJECT_ROOT / "reports" / "validation_predictions.csv"
DEFAULT_SUBMISSION_PATH = PROJECT_ROOT / "reports" / "submission.csv"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "reports" / "metrics_history.csv"
LOGGER_NAME = "housing_prices"
LOGGER = logging.getLogger(LOGGER_NAME)
MODEL_NAME = "Ridge(alpha=10.0) with StandardScaler, log-target, stage-4 features"
FEATURE_SET = "v2-stage-4 (stage-3 + GarageCars/SaleType/logs/polynomials/interactions)"


def configure_logging(verbose: bool = False) -> None:
    """Configure readable console logs for pipeline runs.

    The app uses one project logger named ``housing_prices``. Keeping all logs
    under one logger makes it easy to switch between normal and detailed output
    from PyCharm or the terminal.
    """
    level = logging.DEBUG if verbose else logging.INFO
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )

    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False


def parse_args() -> argparse.Namespace:
    """Read command-line options used by PyCharm or terminal runs."""
    parser = argparse.ArgumentParser(description="House Prices ML pipeline")
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--validation-path", type=Path, default=DEFAULT_VALIDATION_PATH)
    parser.add_argument("--submission-path", type=Path, default=DEFAULT_SUBMISSION_PATH)
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument(
        "--skip-submission",
        action="store_true",
        help="Train/evaluate only, without looking for test.csv.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show more detailed pipeline logs.",
    )
    return parser.parse_args()


def record_metrics(
    history_path: Path,
    metrics: dict[str, float],
    train_path: Path,
    validation_path: Path,
    model_path: Path,
    submission_path: Path | None,
    training_rows: int,
    feature_count: int,
) -> None:
    """Append this run's model quality to the metrics history CSV.

    The history file is intentionally simple: one CSV row per run. This makes it
    easy to compare experiments in PyCharm, Excel, pandas, or plain terminal
    output.
    """
    row: dict[str, Any] = {
        "run_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "model": MODEL_NAME,
        "features": FEATURE_SET,
        "target": TARGET,
        "training_rows": training_rows,
        "feature_count": feature_count,
        "cv_rmse_log": metrics.get("cv_rmse_log"),
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "train_path": str(train_path),
        "validation_path": str(validation_path),
        "model_path": str(model_path),
        "submission_path": "" if submission_path is None else str(submission_path),
    }

    history_path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])

    if history_path.exists():
        existing_history = pd.read_csv(history_path)
        history = pd.concat([existing_history, new_row], ignore_index=True)
    else:
        history = new_row

    history.to_csv(history_path, index=False)


def record_current_run(
    args: argparse.Namespace,
    metrics: dict[str, float],
    training_rows: int,
    feature_count: int,
    submission_path: Path | None,
) -> None:
    """Save this run's summary stats and log where the history lives."""
    record_metrics(
        history_path=args.history_path,
        metrics=metrics,
        train_path=args.train_path,
        validation_path=args.validation_path,
        model_path=args.model_path,
        submission_path=submission_path,
        training_rows=training_rows,
        feature_count=feature_count,
    )
    LOGGER.info("Metrics history updated at %s", args.history_path)


def main() -> None:
    """Run the full training pipeline and optionally create a Kaggle submission."""
    args = parse_args()
    configure_logging(args.verbose)

    LOGGER.info("Loading training data from %s", args.train_path)
    train_data = load_csv(args.train_path)
    LOGGER.info("Training data shape: %s rows, %s columns", *train_data.shape)
    prepared_features, _ = prepare_training_data(train_data)

    LOGGER.info("Training validation model")
    result = train_and_evaluate(train_data)

    args.validation_path.parent.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(args.validation_path, index_label="row")

    LOGGER.info("Validation metrics")
    for metric, value in result.metrics.items():
        LOGGER.info("%s: %s", metric, f"{value:,.4f}")
    LOGGER.info("Validation predictions saved to %s", args.validation_path)

    LOGGER.info("Training final model on all rows")
    final_model = fit_full_model(train_data)
    save_model(final_model, args.model_path)
    LOGGER.info("Model saved to %s", args.model_path)

    submission_path = None
    if args.skip_submission:
        record_current_run(args, result.metrics, len(prepared_features), prepared_features.shape[1], submission_path)
        LOGGER.info("Skipping submission because --skip-submission was set")
        return

    if not args.test_path.exists():
        record_current_run(args, result.metrics, len(prepared_features), prepared_features.shape[1], submission_path)
        LOGGER.warning("No test file found at %s; skipping submission", args.test_path)
        return

    LOGGER.info("Loading test data from %s", args.test_path)
    test_data = load_csv(args.test_path)
    LOGGER.info("Test data shape: %s rows, %s columns", *test_data.shape)

    LOGGER.info("Creating submission predictions")
    submission = make_submission(final_model, test_data)
    args.submission_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.submission_path, index=False)
    submission_path = args.submission_path
    LOGGER.info("Submission saved to %s", args.submission_path)
    record_current_run(args, result.metrics, len(prepared_features), prepared_features.shape[1], submission_path)


if __name__ == "__main__":
    main()
