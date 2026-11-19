"""Deterministic data cleaning, temporal splitting, and leakage-free FX recovery."""

from __future__ import annotations

from typing import Any

import pandas as pd


def clean_raw_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate, normalize dirty tokens/categories, filter bad weeks, and repair amounts."""
    raise NotImplementedError("Implemented in Stage 2.")


def temporal_train_val_test_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split cleaned dataset chronologically by dispute_week into train, val, and test."""
    raise NotImplementedError("Implemented in Stage 2.")


class FXAmountRecoverer:
    """Recover missing/corrupted amount_usd values using FX medians fit strictly on train."""

    def __init__(self, fallback_rate: float = 1.0) -> None:
        self.fallback_rate = fallback_rate
        self.fx_rates_: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> FXAmountRecoverer:
        """Estimate currency-to-USD median rates on valid training rows."""
        raise NotImplementedError("Implemented in Stage 2.")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute recoverable amount_usd values and flag unrecoverable rows."""
        raise NotImplementedError("Implemented in Stage 2.")

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit FX rates on train_df and transform it."""
        return self.fit(train_df).transform(train_df)
