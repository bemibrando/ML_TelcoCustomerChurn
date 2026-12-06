"""Script to read raw data, clean it, and save as interim."""
# ruff: noqa: E402
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import yaml

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def process_data():
    BASE_DIR = Path(__file__).resolve().parents[2]
    config_path = BASE_DIR / "config" / "config.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    raw_path = BASE_DIR / config["data"]["raw_path"]
    interim_path = BASE_DIR / config["data"]["interim_path"]

    logger.info("Reading raw data from: %s", raw_path)
    df = pd.read_excel(raw_path)

    logger.info("Checking for duplicated rows...")
    if df.duplicated().sum() > 0:
        logger.info("Removing %d duplicates...", df.duplicated().sum())
        df = df.drop_duplicates()
    else:
        logger.info("No duplicated rows found.")

    logger.info("Checking for missing values...")
    n_missing = df.isnull().sum().sum()
    if n_missing > 0:
        logger.info("%d missing values found.", n_missing)

    logger.info("Converting Total Charges to numeric...")
    df["Total Charges"] = pd.to_numeric(df["Total Charges"].replace(" ", np.nan))
    df["Total Charges"] = df["Total Charges"].fillna(0)

    drop_cols = [
        "Country",
        "State",
        "Lat Long",
        "Churn Label",
        "Churn Reason",
        "Latitude",
        "Longitude",
        "Zip Code",
        "Count",
    ]
    logger.info("Dropping unused columns: %s", drop_cols)
    df.drop(columns=drop_cols, inplace=True)

    logger.info("Final dataset: %d rows x %d columns", df.shape[0], df.shape[1])

    logger.info("Saving clean data to %s...", interim_path)
    df.to_csv(interim_path, index=False)
    logger.info("make_dataset.py finished!")
    return df


if __name__ == "__main__":
    process_data()
