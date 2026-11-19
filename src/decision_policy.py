"""Expected-value decision rules, guardrails, and margin optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def apply_policy(
    probs: ArrayLike,
    amount_usd: ArrayLike,
    policy: str = "model_theoretical_ev",
    margin: float = 0.0,
    df_meta: pd.DataFrame | None = None,
) -> np.ndarray:
    """Generate binary fight decisions (0/1) enforcing amount_usd > 30 guardrail."""
    raise NotImplementedError("Implemented in Stage 4.")


def optimize_margin_on_val(
    y_val: ArrayLike,
    probs_val: ArrayLike,
    amount_usd_val: ArrayLike,
    margins: ArrayLike | None = None,
) -> tuple[float, pd.DataFrame]:
    """Grid-search decision profit margin on validation set."""
    raise NotImplementedError("Implemented in Stage 4.")


def compare_strategies(
    y_true: ArrayLike,
    probs: ArrayLike,
    amount_usd: ArrayLike,
    best_margin: float = 0.0,
    df_meta: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare baseline, heuristic, theoretical EV, and margin-adjusted policies."""
    raise NotImplementedError("Implemented in Stage 4.")
