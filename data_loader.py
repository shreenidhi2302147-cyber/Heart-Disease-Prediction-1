"""
Dataset loading for the Heart Disease Prediction project.

Reads the UCI Cleveland CSV with pandas, converts the "?" missing-value
markers to NaN, checks the schema, and derives the binary target:

    target = 0  if num == 0   (no heart disease)
    target = 1  if num >= 1   (heart disease present)

The source file on disk is never modified.
"""

import logging

import pandas as pd

import config

logger = logging.getLogger(__name__)


def load_dataset(path=config.DATASET_PATH):
    """
    Load the Cleveland dataset and return a DataFrame with the 13 feature
    columns plus the binary ``target`` column.

    Parameters
    ----------
    path : str or pathlib.Path
        Location of ``heart_disease.csv``.

    Returns
    -------
    pandas.DataFrame
        303 rows x 14 columns (13 features + ``target``). Missing values in
        ``ca`` and ``thal`` are represented as NaN.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If expected columns are missing or the row count is wrong.
    """
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path, na_values=[config.MISSING_VALUE_TOKEN])

    # ---- Schema validation ----
    expected_columns = config.FEATURE_COLUMNS + [config.RAW_TARGET_COLUMN]
    missing_columns = [c for c in expected_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {missing_columns}")

    if len(df) != config.EXPECTED_ROW_COUNT:
        raise ValueError(
            f"Expected {config.EXPECTED_ROW_COUNT} records, found {len(df)}. "
            "Check that the original UCI Cleveland file is being used."
        )

    # ---- Binary target: 0 = no disease, 1 = disease (UCI num 1-4) ----
    df[config.TARGET_COLUMN] = (df[config.RAW_TARGET_COLUMN] > 0).astype(int)
    df = df[config.FEATURE_COLUMNS + [config.TARGET_COLUMN]]

    counts = df[config.TARGET_COLUMN].value_counts().sort_index()
    logger.info(
        "Loaded %d records, %d features | class 0 (no disease): %d, class 1 (disease): %d",
        len(df), len(config.FEATURE_COLUMNS), counts.get(0, 0), counts.get(1, 0),
    )
    return df
