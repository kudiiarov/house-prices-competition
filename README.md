# Housing Prices Competition

PyCharm-friendly ML pipeline converted from `notebooke11f7ba099.ipynb`.

## Project layout

```text
HousingPricesCompetetion/
  data/raw/train.csv
  data/raw/test.csv          # optional, add from Kaggle when you want a submission
  main.py                    # run this from PyCharm
  requirements.txt
  src/housing_prices/pipeline.py
  models/
  reports/
```

## Setup in PyCharm

1. Open this folder in PyCharm.
2. Create a virtual environment for the project.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

From the terminal:

```bash
python main.py
```

For more detailed logs:

```bash
python main.py --verbose
```

Or create a PyCharm run configuration:

- Script path: `main.py`
- Working directory: the project folder

The run trains the model, prints validation metrics, saves the fitted model to
`models/house_price_model.joblib`, and writes validation predictions to
`reports/validation_predictions.csv`.

To generate a Kaggle submission, put `test.csv` into `data/raw/` and run
`python main.py` again. The submission will be written to `reports/submission.csv`.

## Tests

```bash
python -m unittest discover -s tests
```

## What changed from the notebook

- The Kaggle-only file paths were replaced with local project paths.
- Cleaning, feature preparation, training, evaluation, and submission generation are reusable functions.
- The model intentionally follows the notebook's second iteration:
  - numeric columns only, except `Id` and `LotFrontage`
  - rows with missing `MasVnrArea` are dropped from training
  - missing `GarageYrBlt` is filled with `0`
  - only `Neighborhood` is one-hot encoded
  - the estimator is standard `LinearRegression`
