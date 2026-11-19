"""Model training, probability calibration, and validation evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE


def build_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Instantiate baseline and GBDT candidate models."""
    raise NotImplementedError("Implemented in Stage 3.")


def calibrate_probabilities(
    y_val: np.ndarray,
    raw_probs_val: np.ndarray,
    method: str = "sigmoid",
) -> tuple[Any, np.ndarray]:
    """Fit probability calibrator on validation probabilities."""
    raise NotImplementedError("Implemented in Stage 3.")


def evaluate_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Train candidate models, calibrate on val, and return comparison table."""
    raise NotImplementedError("Implemented in Stage 3.")
