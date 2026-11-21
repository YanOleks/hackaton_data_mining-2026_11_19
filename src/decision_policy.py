"""Expected-value decision rules, guardrails, and margin optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.config import BREAKEVEN_AMOUNT_USD, FIGHT_COST, RANDOM_STATE, RECOVERY_RATE
from src.metrics import bootstrap_profit_lift_ci, evaluate_policy


def apply_policy(
    probs: ArrayLike,
    amount_usd: ArrayLike,
    policy: str = "model_theoretical_ev",
    margin: float = 0.0,
    df_meta: pd.DataFrame | None = None,
) -> np.ndarray:
    """Generate binary fight decisions (0/1) enforcing amount_usd > 30 guardrail."""
    p = np.asarray(probs, dtype=np.float64)
    amt = np.asarray(amount_usd, dtype=np.float64)
    if len(p) != len(amt):
        raise ValueError("probs and amount_usd must have identical length.")

    valid = ~np.isnan(amt)
    decisions = np.zeros(len(amt), dtype=np.int64)
    key = policy.strip().lower()

    if key == "fight_always":
        decisions[valid] = 1
    elif key == "rule_amount_gt_30":
        decisions[valid] = (amt[valid] > BREAKEVEN_AMOUNT_USD).astype(np.int64)
    elif key == "rule_domain_heuristic":
        if df_meta is None:
            raise ValueError("df_meta is required for rule_domain_heuristic.")
        if len(df_meta) != len(amt):
            raise ValueError("df_meta must match length of amount_usd.")
        bad_pspb = (
            (df_meta["psp"] == "PSP_B")
            & (df_meta["merchant_id"] != "M09")
            & (~df_meta["reason_code"].isin(["10.4", "4868"]))
        ).to_numpy()
        bad_pspc = (df_meta["psp"] == "PSP_C").to_numpy()
        heuristic_ok = (~bad_pspb) & (~bad_pspc)
        decisions[valid] = (
            (amt[valid] > BREAKEVEN_AMOUNT_USD) & heuristic_ok[valid]
        ).astype(np.int64)
    elif key == "model_theoretical_ev":
        decisions[valid] = (
            (amt[valid] > BREAKEVEN_AMOUNT_USD)
            & (p[valid] * RECOVERY_RATE * amt[valid] > FIGHT_COST)
        ).astype(np.int64)
    elif key == "model_margin_adjusted":
        decisions[valid] = (
            (amt[valid] > BREAKEVEN_AMOUNT_USD)
            & (p[valid] * RECOVERY_RATE * amt[valid] > FIGHT_COST + float(margin))
        ).astype(np.int64)
    else:
        raise ValueError(f"Unsupported policy: {policy}")

    if not (decisions[~valid] == 0).all():
        raise AssertionError("Guardrail failed: NaN amount_usd received decision == 1.")
    if key != "fight_always":
        le_mask = valid & (amt <= BREAKEVEN_AMOUNT_USD)
        if not (decisions[le_mask] == 0).all():
            raise AssertionError("Guardrail failed: amount_usd <= 30 received decision == 1.")

    return decisions


def optimize_margin_on_val(
    y_val: ArrayLike,
    probs_val: ArrayLike,
    amount_usd_val: ArrayLike,
    margins: ArrayLike | None = None,
) -> tuple[float, pd.DataFrame]:
    """Grid-search decision profit margin strictly on validation probabilities."""
    grid = (
        np.round(np.arange(-2.0, 4.01, 0.25), 2)
        if margins is None
        else np.asarray(margins, dtype=np.float64)
    )
    rows: list[dict[str, float | int]] = []
    for m in grid:
        m_val = float(m)
        dec = apply_policy(
            probs_val, amount_usd_val, policy="model_margin_adjusted", margin=m_val
        )
        pol = evaluate_policy(y_val, amount_usd_val, dec)
        rows.append(
            {
                "margin": m_val,
                "net_score": pol["net_score"],
                "n_fought": int(pol["n_fought"]),
                "fight_rate_pct": pol["fight_rate_pct"],
                "oracle_capture_pct": pol["oracle_capture_pct"],
                "opex_saved_pct": pol["opex_saved_pct"],
                "roi_pct": pol["roi_pct"],
            }
        )

    grid_df = pd.DataFrame(rows)
    grid_df["_abs_m"] = grid_df["margin"].abs()
    best_row = grid_df.sort_values(
        by=["net_score", "_abs_m", "margin"], ascending=[False, True, False]
    ).iloc[0]
    grid_df = grid_df.drop(columns=["_abs_m"])
    return float(best_row["margin"]), grid_df


def compare_strategies(
    y_true: ArrayLike,
    probs: ArrayLike,
    amount_usd: ArrayLike,
    best_margin: float = 0.0,
    df_meta: pd.DataFrame | None = None,
    n_bootstrap: int = 2000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compare baseline, heuristic, theoretical EV, and margin-adjusted policies."""
    dec_fa = apply_policy(probs, amount_usd, policy="fight_always")
    dec_gt30 = apply_policy(probs, amount_usd, policy="rule_amount_gt_30")

    specs = [
        ("fight_always", "1. Fight Always (Baseline)", 0.0),
        ("rule_amount_gt_30", "2. Rule: amount_usd > $30", 0.0),
        ("rule_domain_heuristic", "3. Domain Heuristic (Train EDA)", 0.0),
        ("model_theoretical_ev", "4. Model Theoretical EV (m=$0.00)", 0.0),
        (
            "model_margin_adjusted",
            f"5. Model Margin-Adjusted (m={best_margin:+.2f})",
            float(best_margin),
        ),
    ]

    rows: list[dict[str, float | int | str]] = []
    for policy_key, label, m_val in specs:
        dec = apply_policy(
            probs, amount_usd, policy=policy_key, margin=m_val, df_meta=df_meta
        )
        pol = evaluate_policy(y_true, amount_usd, dec)
        ci_fa = bootstrap_profit_lift_ci(
            y_true,
            amount_usd,
            dec,
            dec_fa,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
        ci_gt30 = bootstrap_profit_lift_ci(
            y_true,
            amount_usd,
            dec,
            dec_gt30,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
        rows.append(
            {
                "policy_key": policy_key,
                "strategy": label,
                "n_evaluated": int(pol["n_evaluated"]),
                "n_fought": int(pol["n_fought"]),
                "fight_rate_pct": pol["fight_rate_pct"],
                "net_score": pol["net_score"],
                "lift_vs_fa_usd": pol["lift_vs_fight_always_usd"],
                "lift_vs_fa_pct": pol["lift_vs_fight_always_pct"],
                "ci_low_vs_fa_usd": ci_fa["ci_low_usd"],
                "ci_high_vs_fa_usd": ci_fa["ci_high_usd"],
                "p_pos_vs_fa": ci_fa["prob_positive_lift"],
                "lift_vs_gt30_usd": ci_gt30["observed_lift_usd"],
                "ci_low_vs_gt30_usd": ci_gt30["ci_low_usd"],
                "ci_high_vs_gt30_usd": ci_gt30["ci_high_usd"],
                "oracle_score": pol["oracle_score"],
                "oracle_capture_pct": pol["oracle_capture_pct"],
                "opex_usd": pol["opex_usd"],
                "opex_saved_usd": pol["opex_saved_usd"],
                "opex_saved_pct": pol["opex_saved_pct"],
                "roi_pct": pol["roi_pct"],
            }
        )

    return pd.DataFrame(rows)
