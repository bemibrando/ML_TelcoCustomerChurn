from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def load_data(config) -> pd.DataFrame:
    raw_path = config["data"]["raw_path"]
    file_suffix = Path(raw_path).suffix.lower()

    if file_suffix in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(raw_path)

    return pd.read_csv(raw_path)


def sanity_check(config) -> pd.DataFrame:
    # data load
    logger.info("Reading raw data from: %s", config["data"]["raw_path"])
    logger.info("Loading data...")
    df = load_data(config)

    logger.info("Iniciando sanity check...")
    logger.info("Preparing data...")

    # drop cols

    drop_cols = config["data"].get("drop_cols", [])
    if drop_cols:
        logger.info("Dropping columns: %s", drop_cols)
        df = df.drop(columns=drop_cols)

    # drop_duplicates
    n_duplicates = df.duplicated().sum()
    if n_duplicates > 0:
        logger.info("Removing %d duplicates.", n_duplicates)
        df = df.drop_duplicates()


    # convert Total Charges to numeric
    if "Total Charges" in df.columns:
        logger.info("Converting Total Charges to numeric.")
        total_charges = df["Total Charges"].astype("string").str.strip()
        total_charges = total_charges.mask(total_charges.eq(""), pd.NA)
        df["Total Charges"] = pd.to_numeric(total_charges, errors="coerce")
        df["Total Charges"] = df["Total Charges"].fillna(0)


    # missing values
    logger.info("Checking for missing values...")
    n_missing = df.isnull().sum().sum()
    logger.info("Total missing values: %d", n_missing)

    logger.info("Sanity check finished. Data prepared successfully.")

    return df


def build_feature_matrices(df, config):
    target = config["data"]["target"]
    meta_cols = config["data"].get("meta_cols", [])

    feature_cols = [
        col for col in df.columns
        if col not in [target] + meta_cols
    ]

    X = df[feature_cols]
    y = df[target]
    metadata = df[meta_cols]

    return X, y, metadata


def load_clean_dataset(config) -> pd.DataFrame:
    return sanity_check(config)


def split_data(df, config):
    X, y, metadata = build_feature_matrices(df, config)

    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X,
        y,
        metadata,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y,
    )

    return X_train, X_test, y_train, y_test, meta_train, meta_test


def prep_data(config):
    df = load_clean_dataset(config)

    X_train, X_test, y_train, y_test, meta_train, meta_test = split_data(df, config)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "meta_train": meta_train,
        "meta_test": meta_test,
    }
