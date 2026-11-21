"""Classification, calibration, and exact business profit metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.config import FIGHT_COST, RANDOM_STATE, RECOVERY_RATE


def _as_float_array(values: ArrayLike) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _as_int_array(values: ArrayLike) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def _validate_policy_inputs(
    y_true: ArrayLike, amount_usd: ArrayLike, decisions: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = _as_int_array(y_true)
    amt = _as_float_array(amount_usd)
    dec = _as_int_array(decisions)
    if not (len(y) == len(amt) == len(dec)):
        raise ValueError("y_true, amount_usd, and decisions must have identical length.")
    return y, amt, dec


def net_profit_score(
    y_true: ArrayLike,
    amount_usd: ArrayLike,
    decisions: ArrayLike,
    recovery_rate: float = RECOVERY_RATE,
    fight_cost: float = FIGHT_COST,
) -> float:
    """Compute Net Score = sum_{decision==1}(recovery_rate * amount_usd * won - fight_cost)."""
    y, amt, dec = _validate_policy_inputs(y_true, amount_usd, decisions)
    fight_mask = dec == 1
    if not fight_mask.any():
        return 0.0
    if np.isnan(amt[fight_mask]).any():
        raise ValueError("Cannot compute net_profit_score when decision == 1 on NaN amount_usd.")
    profits = recovery_rate * amt[fight_mask] * y[fight_mask] - fight_cost
    return float(np.sum(profits))


def oracle_score(
    y_true: ArrayLike,
    amount_usd: ArrayLike,
    recovery_rate: float = RECOVERY_RATE,
    fight_cost: float = FIGHT_COST,
) -> float:
    """Compute theoretical upper bound Score (fight iff won == 1 and expected gain > cost)."""
    y = _as_int_array(y_true)
    amt = _as_float_array(amount_usd)
    if len(y) != len(amt):
        raise ValueError("y_true and amount_usd must have identical length.")
    valid = ~np.isnan(amt)
    oracle_mask = valid & (y == 1) & (recovery_rate * amt > fight_cost)
    if not oracle_mask.any():
        return 0.0
    return float(np.sum(recovery_rate * amt[oracle_mask] - fight_cost))


def calibration_curve_bins(
    y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10
) -> pd.DataFrame:
    """Compute uniform probability bin statistics for reliability curve and ECE."""
    y = _as_int_array(y_true)
    prob = np.clip(_as_float_array(y_prob), 0.0, 1.0)
    if len(y) != len(prob):
        raise ValueError("y_true and y_prob must have identical length.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []
    for idx in range(n_bins):
        low, high = float(edges[idx]), float(edges[idx + 1])
        if idx == n_bins - 1:
            in_bin = (prob >= low) & (prob <= high)
        else:
            in_bin = (prob >= low) & (prob < high)
        count = int(in_bin.sum())
        if count == 0:
            continue
        mean_pred = float(prob[in_bin].mean())
        frac_pos = float(y[in_bin].mean())
        rows.append(
            {
                "bin_idx": idx,
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "mean_pred": mean_pred,
                "frac_pos": frac_pos,
                "abs_gap": abs(frac_pos - mean_pred),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y = _as_int_array(y_true)
    bins_df = calibration_curve_bins(y, y_prob, n_bins=n_bins)
    if bins_df.empty:
        return 0.0
    return float((bins_df["count"] * bins_df["abs_gap"]).sum() / len(y))


def evaluate_probabilities(
    y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, LogLoss, Brier score, and ECE."""
    y = _as_int_array(y_true)
    prob = np.clip(_as_float_array(y_prob), 1e-7, 1.0 - 1e-7)
    return {
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "log_loss": float(log_loss(y, prob, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, prob)),
        "ece": expected_calibration_error(y, prob, n_bins=n_bins),
    }


def evaluate_policy(
    y_true: ArrayLike,
    amount_usd: ArrayLike,
    decisions: ArrayLike,
    recovery_rate: float = RECOVERY_RATE,
    fight_cost: float = FIGHT_COST,
) -> dict[str, float]:
    """Compute business KPIs: Net Score, Oracle %, Fight Rate, OpEx Saved, and ROI."""
    y, amt, dec = _validate_policy_inputs(y_true, amount_usd, decisions)
    nan_mask = np.isnan(amt)
    if (dec[nan_mask] == 1).any():
        raise ValueError("Guardrail violated: decision == 1 on NaN/unrecoverable amount_usd.")

    valid = ~nan_mask
    y_v, amt_v, dec_v = y[valid], amt[valid], dec[valid]
    n_eval = int(valid.sum())
    n_fought = int((dec_v == 1).sum())

    net = net_profit_score(y_v, amt_v, dec_v, recovery_rate=recovery_rate, fight_cost=fight_cost)
    fight_always = net_profit_score(
        y_v,
        amt_v,
        np.ones(n_eval, dtype=np.int64),
        recovery_rate=recovery_rate,
        fight_cost=fight_cost,
    )
    opt_oracle = oracle_score(y_v, amt_v, recovery_rate=recovery_rate, fight_cost=fight_cost)

    opex_usd = float(n_fought * fight_cost)
    opex_always = float(n_eval * fight_cost)
    opex_saved = opex_always - opex_usd
    lift_usd = net - fight_always

    return {
        "n_evaluated": float(n_eval),
        "n_fought": float(n_fought),
        "fight_rate_pct": (n_fought / n_eval * 100.0) if n_eval > 0 else 0.0,
        "net_score": net,
        "fight_always_score": fight_always,
        "lift_vs_fight_always_usd": lift_usd,
        "lift_vs_fight_always_pct": (
            (lift_usd / abs(fight_always) * 100.0) if fight_always != 0 else 0.0
        ),
        "oracle_score": opt_oracle,
        "oracle_capture_pct": (net / opt_oracle * 100.0) if opt_oracle != 0 else 0.0,
        "opex_usd": opex_usd,
        "opex_saved_usd": opex_saved,
        "opex_saved_pct": (opex_saved / opex_always * 100.0) if opex_always > 0 else 0.0,
        "roi_pct": (net / opex_usd * 100.0) if opex_usd > 0 else 0.0,
    }


def bootstrap_profit_lift_ci(
    y_true: ArrayLike,
    amount_usd: ArrayLike,
    decisions_a: ArrayLike,
    decisions_b: ArrayLike,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    recovery_rate: float = RECOVERY_RATE,
    fight_cost: float = FIGHT_COST,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Compute paired bootstrap confidence interval for profit lift (A - B)."""
    y, amt, dec_a = _validate_policy_inputs(y_true, amount_usd, decisions_a)
    dec_b = _as_int_array(decisions_b)
    if len(dec_b) != len(y):
        raise ValueError("decisions_b must match length of y_true.")

    nan_mask = np.isnan(amt)
    if (dec_a[nan_mask] == 1).any() or (dec_b[nan_mask] == 1).any():
        raise ValueError("Guardrail violated: decision == 1 on NaN amount_usd.")

    valid = ~nan_mask
    y_v, amt_v = y[valid], amt[valid]
    da_v, db_v = dec_a[valid], dec_b[valid]

    profit_a = np.where(da_v == 1, recovery_rate * amt_v * y_v - fight_cost, 0.0)
    profit_b = np.where(db_v == 1, recovery_rate * amt_v * y_v - fight_cost, 0.0)
    diff = profit_a - profit_b

    n = len(diff)
    rng = np.random.default_rng(random_state)
    boot_lifts = np.empty(n_bootstrap, dtype=np.float64)
    chunk_size = 200
    for start in range(0, n_bootstrap, chunk_size):
        end = min(start + chunk_size, n_bootstrap)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_lifts[start:end] = diff[idx].sum(axis=1)

    low_q = (alpha / 2.0) * 100.0
    high_q = (1.0 - alpha / 2.0) * 100.0
    return {
        "observed_lift_usd": float(diff.sum()),
        "lift_mean_usd": float(boot_lifts.mean()),
        "ci_low_usd": float(np.percentile(boot_lifts, low_q)),
        "ci_high_usd": float(np.percentile(boot_lifts, high_q)),
        "prob_positive_lift": float((boot_lifts > 0.0).mean()),
    }
