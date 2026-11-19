"""Leakage-free feature engineering with hierarchical Bayesian target encoding."""

from __future__ import annotations

import pandas as pd


class FeatureEngineer:
    """Build economic, interaction, and train-fit statistical features."""

    def __init__(self, smoothing: float = 20.0, n_splits: int = 5) -> None:
        self.smoothing = smoothing
        self.n_splits = n_splits

    def fit(self, train_df: pd.DataFrame, y_train: pd.Series) -> FeatureEngineer:
        """Learn group statistics and hierarchical target encodings from training data only."""
        raise NotImplementedError("Implemented in Stage 3.")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any split using statistics fit on train."""
        raise NotImplementedError("Implemented in Stage 3.")

    def fit_transform(
        self, train_df: pd.DataFrame, y_train: pd.Series
    ) -> pd.DataFrame:
        """Fit on train_df and return out-of-fold encoded training features."""
        raise NotImplementedError("Implemented in Stage 3.")
