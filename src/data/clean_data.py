from fastapi import logger
import pandas as pd
import numpy as np


def remove_duplicates(df):
    initial_shape = df.shape[0]

    duplicated_mask = df.duplicated()
    n_duplicates = duplicated_mask.sum()

    if n_duplicates > 0:
        logger.info(f"Removing {n_duplicates} duplicated rows...")
        df = df[~duplicated_mask]
    else:
        logger.info("No duplicated rows found.")

    final_shape = df.shape[0]

    logger.info(f"Rows before: {initial_shape} | after: {final_shape}")

    return df


def handle_total_charges(df):
    df = df.copy()
    df["Total Charges"] = pd.to_numeric(df["Total Charges"].replace(" ", np.nan))
    df["Total Charges"] = df["Total Charges"].fillna(0)
    return df


def drop_unused_columns(df, cols):
    return df.drop(columns=cols)