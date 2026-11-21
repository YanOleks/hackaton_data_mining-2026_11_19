"""Inference pipeline for scoring new labeled or unlabeled disputes."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BREAKEVEN_AMOUNT_USD,
    DATASET_PATH,
    FIGHT_COST,
    ID_COL,
    RANDOM_STATE,
    RECOVERY_RATE,
    TARGET_COL,
)
from src.data_cleaning import (
    FXAmountRecoverer,
    clean_raw_dataset,
    temporal_train_val_test_split,
)
from src.decision_policy import apply_policy, optimize_margin_on_val
from src.features import FeatureEngineer
from src.metrics import (
    bootstrap_profit_lift_ci,
    evaluate_policy,
    evaluate_probabilities,
)
from src.models import (
    build_models,
    calibrate_probabilities,
    evaluate_calibrators_oof_on_val,
)

SELECTED_SMOOTHING = 20.0
SELECTED_CATBOOST_PARAMS: dict[str, Any] = {
    "iterations": 250,
    "learning_rate": 0.04,
    "depth": 4,
    "l2_leaf_reg": 5.0,
}


@dataclass
class FittedPredictor:
    """Bundled artifacts required for leakage-free inference on new disputes."""

    fx_recoverer: FXAmountRecoverer
    feature_engineer: FeatureEngineer
    model: Any
    calibrator: Any
    best_margin: float
    full_history: bool
    train_rows: int
    cal_rows: int
    train_merchants: set[str]


def fit_predictor_from_splits(
    fit_raw: pd.DataFrame,
    cal_raw: pd.DataFrame,
    full_history: bool = False,
    random_state: int = RANDOM_STATE,
) -> FittedPredictor:
    """Fit FX recoverer, FeatureEngineer, CatBoost, Platt calibrator, and EV margin."""
    fx_recoverer = FXAmountRecoverer()
    fit_df = fx_recoverer.fit_transform(fit_raw)
    cal_df = fx_recoverer.transform(cal_raw)

    fe = FeatureEngineer(
        smoothing=SELECTED_SMOOTHING,
        include_raw_week=False,
        random_state=random_state,
    )
    y_fit = fit_df[TARGET_COL].to_numpy(dtype=np.int64)
    X_fit = fe.fit_transform(fit_df, fit_df[TARGET_COL])

    y_cal = cal_df[TARGET_COL].to_numpy(dtype=np.int64)
    amt_cal = cal_df["amount_usd"].to_numpy(dtype=np.float64)
    X_cal = fe.transform(cal_df)

    model = build_models(
        random_state=random_state,
        numeric_cols=fe.numeric_features_,
        categorical_cols=fe.categorical_features_,
        params_override={"CatBoost": SELECTED_CATBOOST_PARAMS},
    )["CatBoost"]
    model.fit(X_fit, y_fit)

    cal_raw_probs = np.clip(model.predict_proba(X_cal)[:, 1], 1e-6, 1.0 - 1e-6)
    min_class = int(np.bincount(y_cal).min())
    n_splits = 5 if min_class >= 5 else max(2, min_class)
    _, oof_probs_map = evaluate_calibrators_oof_on_val(
        y_cal,
        cal_raw_probs,
        amt_cal,
        n_splits=n_splits,
        random_state=random_state,
    )
    best_margin, _ = optimize_margin_on_val(y_cal, oof_probs_map["platt"], amt_cal)
    final_calibrator, _ = calibrate_probabilities(y_cal, cal_raw_probs, method="platt")

    train_merchants = set(fit_df["merchant_id"].astype(str).unique())
    return FittedPredictor(
        fx_recoverer=fx_recoverer,
        feature_engineer=fe,
        model=model,
        calibrator=final_calibrator,
        best_margin=float(best_margin),
        full_history=bool(full_history),
        train_rows=int(len(fit_df)),
        cal_rows=int(len(cal_df)),
        train_merchants=train_merchants,
    )


def fit_predictor(
    dataset_path: Path = DATASET_PATH,
    full_history: bool = False,
    random_state: int = RANDOM_STATE,
) -> FittedPredictor:
    """Load dataset.csv, split chronologically, and fit the inference predictor."""
    raw_df = pd.read_csv(dataset_path)
    clean_df, _ = clean_raw_dataset(raw_df, is_inference=False)
    train_raw, val_raw, test_raw = temporal_train_val_test_split(clean_df)

    if full_history:
        fit_raw = pd.concat([train_raw, val_raw], ignore_index=True)
        cal_raw = test_raw
    else:
        fit_raw = train_raw
        cal_raw = val_raw

    return fit_predictor_from_splits(
        fit_raw,
        cal_raw,
        full_history=full_history,
        random_state=random_state,
    )


def score_disputes(
    raw_df: pd.DataFrame,
    predictor: FittedPredictor,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score new labeled or unlabeled disputes and produce an aggregated business report."""
    cleaned_df, audit_report = clean_raw_dataset(raw_df, is_inference=True)
    prepared_df = predictor.fx_recoverer.transform(cleaned_df)
    X_new = predictor.feature_engineer.transform(prepared_df)

    raw_probs = np.clip(predictor.model.predict_proba(X_new)[:, 1], 1e-6, 1.0 - 1e-6)
    cal_probs = np.asarray(predictor.calibrator.predict(raw_probs), dtype=np.float64)
    amt = prepared_df["amount_usd"].to_numpy(dtype=np.float64)

    expected_profit_usd = np.where(
        np.isnan(amt), np.nan, cal_probs * RECOVERY_RATE * amt - FIGHT_COST
    )
    decision_theoretical = apply_policy(cal_probs, amt, policy="model_theoretical_ev")
    decision = apply_policy(
        cal_probs, amt, policy="model_margin_adjusted", margin=predictor.best_margin
    )

    nan_amt = np.isnan(amt)
    le30_amt = (~nan_amt) & (amt <= BREAKEVEN_AMOUNT_USD)
    reasons = np.where(
        nan_amt,
        "skip_unrecoverable_amount",
        np.where(
            le30_amt,
            "skip_amount_le_30",
            np.where(decision == 1, "fight_positive_ev", "skip_negative_or_low_ev"),
        ),
    )

    pred_df = pd.DataFrame(
        {
            ID_COL: prepared_df[ID_COL].astype(str),
            "amount_usd_clean": amt,
            "p_won_raw": np.round(raw_probs, 6),
            "p_won": np.round(cal_probs, 6),
            "expected_profit_usd": np.round(expected_profit_usd, 4),
            "decision_theoretical": decision_theoretical.astype(np.int64),
            "decision": decision.astype(np.int64),
            "decision_reason": reasons.astype(str),
        }
    )

    valid_mask = ~nan_amt
    n_rows = int(len(pred_df))
    n_known = int(valid_mask.sum())
    n_unrec = int(nan_amt.sum())
    n_fought = int((decision == 1).sum())
    fight_mask = decision == 1

    known_exp_profit = expected_profit_usd[valid_mask]
    exp_net_profit = float(np.sum(expected_profit_usd[fight_mask])) if n_fought > 0 else 0.0
    exp_fa_profit = float(np.sum(known_exp_profit)) if n_known > 0 else 0.0
    exp_opex = float(n_fought * FIGHT_COST)
    exp_opex_fa = float(n_known * FIGHT_COST)
    exp_opex_saved = exp_opex_fa - exp_opex

    reason_counts = {str(k): int(v) for k, v in pd.Series(reasons).value_counts().items()}
    unseen_merchants = int(
        (~prepared_df["merchant_id"].astype(str).isin(predictor.train_merchants)).sum()
    )

    by_psp: list[dict[str, Any]] = []
    for psp_name, grp_idx in prepared_df.groupby("psp", sort=True).groups.items():
        idx_arr = np.asarray(list(grp_idx), dtype=np.int64)
        g_dec = decision[idx_arr]
        g_known = valid_mask[idx_arr]
        g_fought = int((g_dec == 1).sum())
        g_exp = (
            float(np.sum(expected_profit_usd[idx_arr][g_dec == 1])) if g_fought > 0 else 0.0
        )
        by_psp.append(
            {
                "psp": str(psp_name),
                "rows": int(len(idx_arr)),
                "known_amount_rows": int(g_known.sum()),
                "n_fought": g_fought,
                "fight_rate_pct": round(
                    (g_fought / int(g_known.sum()) * 100.0) if g_known.sum() > 0 else 0.0, 2
                ),
                "mean_p_won": round(float(cal_probs[idx_arr].mean()), 4),
                "expected_net_profit_usd": round(g_exp, 2),
            }
        )

    report: dict[str, Any] = {
        "mode": "full_history_0_21_cal_22_25"
        if predictor.full_history
        else "standard_0_17_cal_18_21",
        "train_rows": predictor.train_rows,
        "cal_rows": predictor.cal_rows,
        "selected_margin_usd": round(predictor.best_margin, 2),
        "n_rows": n_rows,
        "n_known_amount": n_known,
        "n_unrecoverable_amount": n_unrec,
        "n_unseen_merchant_rows": unseen_merchants,
        "n_fought": n_fought,
        "fight_rate_pct": round((n_fought / n_known * 100.0) if n_known > 0 else 0.0, 2),
        "decision_reason_counts": reason_counts,
        "expected_opex_usd": round(exp_opex, 2),
        "expected_opex_saved_usd": round(exp_opex_saved, 2),
        "expected_opex_saved_pct": round(
            (exp_opex_saved / exp_opex_fa * 100.0) if exp_opex_fa > 0 else 0.0, 2
        ),
        "expected_net_profit_usd": round(exp_net_profit, 2),
        "expected_fight_always_profit_usd": round(exp_fa_profit, 2),
        "expected_lift_vs_fa_usd": round(exp_net_profit - exp_fa_profit, 2),
        "expected_roi_pct": round((exp_net_profit / exp_opex * 100.0) if exp_opex > 0 else 0.0, 2),
        "mean_p_won": round(float(cal_probs.mean()), 4) if n_rows > 0 else 0.0,
        "mean_p_won_fought": round(float(cal_probs[fight_mask].mean()), 4)
        if n_fought > 0
        else 0.0,
        "mean_p_won_skipped": round(float(cal_probs[~fight_mask].mean()), 4)
        if n_fought < n_rows
        else 0.0,
        "by_psp": by_psp,
        "data_audit": audit_report,
    }

    if audit_report.get("has_valid_target") and prepared_df[TARGET_COL].nunique() >= 2:
        y_true = prepared_df[TARGET_COL].to_numpy(dtype=np.int64)
        dec_fa = apply_policy(cal_probs, amt, policy="fight_always")
        pol_metrics = evaluate_policy(y_true, amt, decision)
        prob_metrics = evaluate_probabilities(y_true, cal_probs)
        lift_ci = bootstrap_profit_lift_ci(
            y_true, amt, decision, dec_fa, random_state=random_state
        )
        report["realized_evaluation"] = {
            "probability_metrics": {k: round(float(v), 5) for k, v in prob_metrics.items()},
            "policy_metrics": {k: round(float(v), 4) for k, v in pol_metrics.items()},
            "lift_vs_fa_ci": {k: round(float(v), 4) for k, v in lift_ci.items()},
        }

    return pred_df, report


def format_report(report: dict[str, Any]) -> str:
    """Format strictly aggregated inference summary without raw rows or dispute IDs."""
    lines = [
        f"Predictor mode: {report['mode']} "
        f"(train={report['train_rows']}, cal={report['cal_rows']}, margin*={report['selected_margin_usd']:+.2f})",
        f"Scored rows: {report['n_rows']} "
        f"(known amount={report['n_known_amount']}, unrecoverable={report['n_unrecoverable_amount']}, "
        f"unseen merchants={report['n_unseen_merchant_rows']})",
        f"Fight decisions: {report['n_fought']} ({report['fight_rate_pct']:.2f}% of known amounts)",
        f"Expected Net Profit: ${report['expected_net_profit_usd']:,.2f} "
        f"(vs Fight-Always expected ${report['expected_fight_always_profit_usd']:,.2f}, "
        f"expected lift {report['expected_lift_vs_fa_usd']:+,.2f})",
        f"Expected OpEx: ${report['expected_opex_usd']:,.2f} "
        f"(saved ${report['expected_opex_saved_usd']:,.2f} / {report['expected_opex_saved_pct']:.2f}%, "
        f"expected ROI {report['expected_roi_pct']:.2f}%)",
        "Decision reasons: " + ", ".join(
            f"{k}={v}" for k, v in sorted(report["decision_reason_counts"].items())
        ),
        "By PSP (aggregated):",
    ]
    for row in report["by_psp"]:
        lines.append(
            f"  - {row['psp']}: rows={row['rows']}, fought={row['n_fought']} "
            f"({row['fight_rate_pct']:.1f}%), mean_p={row['mean_p_won']:.4f}, "
            f"exp_profit=${row['expected_net_profit_usd']:,.2f}"
        )
    if "realized_evaluation" in report:
        reval = report["realized_evaluation"]
        pm = reval["probability_metrics"]
        pol = reval["policy_metrics"]
        ci = reval["lift_vs_fa_ci"]
        lines.append(
            f"Realized Metrics (won present): ROC-AUC={pm['roc_auc']:.4f}, "
            f"LogLoss={pm['log_loss']:.4f}, Brier={pm['brier_score']:.4f}, ECE={pm['ece']:.4f}"
        )
        lines.append(
            f"Realized Net Score: ${pol['net_score']:,.2f} "
            f"(Lift vs FA ${pol['lift_vs_fight_always_usd']:+,.2f}, "
            f"95% CI [${ci['ci_low_usd']:,.2f}, ${ci['ci_high_usd']:,.2f}], "
            f"Oracle {pol['oracle_capture_pct']:.2f}%, ROI {pol['roi_pct']:.2f}%)"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score new labeled or unlabeled disputes without modifying trained artifacts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input CSV file of disputes (with or without 'won').",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions.csv"),
        help="Output CSV path for row-level probabilities and fight decisions.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Training dataset CSV path used to fit predictor.",
    )
    parser.add_argument(
        "--full-history",
        action="store_true",
        help="Train on weeks 0..21 and calibrate on weeks 22..25 (recommended for future weeks 26+).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to save aggregated inference report as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for scoring a new CSV of disputes."""
    args = _build_parser().parse_args(argv)
    if not args.input.is_file():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    predictor = fit_predictor(dataset_path=args.dataset, full_history=args.full_history)
    raw_new = pd.read_csv(args.input)
    pred_df, report = score_disputes(raw_new, predictor)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(args.output, index=False)

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(format_report(report))
    print(f"Saved predictions ({len(pred_df)} rows) to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
