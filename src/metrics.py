"""Classification, calibration, and exact business profit metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from src.config import RANDOM_STATE


def net_profit_score(
    y_true: ArrayLike, amount_usd: ArrayLike, decisions: ArrayLike
) -> float:
    """Compute Net Score = sum_{decision==1}(0.2 * amount_usd * won - 6.0)."""
    raise NotImplementedError("Implemented in Stage 3.")


def oracle_score(y_true: ArrayLike, amount_usd: ArrayLike) -> float:
    """Compute theoretical upper bound Score (fight iff won == 1 and amount_usd > 30)."""
    raise NotImplementedError("Implemented in Stage 3.")


def expected_calibration_error(
    y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    raise NotImplementedError("Implemented in Stage 3.")


def evaluate_probabilities(y_true: ArrayLike, y_prob: ArrayLike) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, LogLoss, Brier score, and ECE."""
    raise NotImplementedError("Implemented in Stage 3.")


def evaluate_policy(
    y_true: ArrayLike, amount_usd: ArrayLike, decisions: ArrayLike
) -> dict[str, float]:
    """Compute business KPIs: Net Score, Oracle %, Fight Rate, OpEx Saved, and ROI."""
    raise NotImplementedError("Implemented in Stage 3.")


def bootstrap_profit_lift_ci(
    y_true: ArrayLike,
    amount_usd: ArrayLike,
    decisions_a: ArrayLike,
    decisions_b: ArrayLike,
    n_bootstrap: int = 2000,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Compute paired bootstrap 95% confidence interval for profit lift (A - B)."""
    raise NotImplementedError("Implemented in Stage 3.")
