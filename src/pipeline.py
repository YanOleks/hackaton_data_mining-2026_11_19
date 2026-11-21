"""End-to-end deterministic pipeline from raw data to frozen test evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, DATASET_PATH, FIGHT_COST, RANDOM_STATE, RECOVERY_RATE
from src.data_cleaning import load_and_prepare_splits
from src.decision_policy import apply_policy, compare_strategies, optimize_margin_on_val
from src.metrics import (
    bootstrap_profit_lift_ci,
    evaluate_policy,
    evaluate_probabilities,
)
from src.models import (
    calibrate_probabilities,
    evaluate_models,
    tune_models_expanding_cv,
)


def _round_dict(d: dict[str, Any], ndigits: int = 5) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, (float, np.floating)):
            out[k] = round(float(v), ndigits)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def _evaluate_test_segments(
    test_df: pd.DataFrame,
    test_cal_probs: np.ndarray,
    best_margin: float,
) -> pd.DataFrame:
    y_test = test_df["won"].to_numpy(dtype=np.int64)
    amt_test = test_df["amount_usd"].to_numpy(dtype=np.float64)
    dec_fa = apply_policy(test_cal_probs, amt_test, policy="fight_always")
    dec_ev = apply_policy(test_cal_probs, amt_test, policy="model_theoretical_ev")
    dec_m = apply_policy(
        test_cal_probs, amt_test, policy="model_margin_adjusted", margin=best_margin
    )

    specs = [
        ("M12 (Cold-start, 0 у train)", test_df["merchant_id"] == "M12"),
        ("M03 (3 рядки у train)", test_df["merchant_id"] == "M03"),
        ("M09 (PSP_B EUR, MC 4837)", test_df["merchant_id"] == "M09"),
        (
            "PSP_B без M09",
            (test_df["psp"] == "PSP_B") & (test_df["merchant_id"] != "M09"),
        ),
        ("PSP_A загалом (PayPal)", test_df["psp"] == "PSP_A"),
        ("currency == 'OTHER'", test_df["is_currency_other"] == 1),
    ]
    rows: list[dict[str, Any]] = []
    for label, mask_s in specs:
        mask = mask_s.to_numpy()
        n_total = int(mask.sum())
        if n_total == 0:
            continue
        pol_fa = evaluate_policy(y_test[mask], amt_test[mask], dec_fa[mask])
        pol_ev = evaluate_policy(y_test[mask], amt_test[mask], dec_ev[mask])
        pol_m = evaluate_policy(y_test[mask], amt_test[mask], dec_m[mask])
        rows.append(
            {
                "segment": label,
                "n_total": n_total,
                "n_eval": int(pol_m["n_evaluated"]),
                "actual_won_rate": round(float(y_test[mask].mean()), 4),
                "pred_cal_mean": round(float(test_cal_probs[mask].mean()), 4),
                "fight_always_score": round(pol_fa["net_score"], 2),
                "ev_m0_score": round(pol_ev["net_score"], 2),
                "margin_score": round(pol_m["net_score"], 2),
                "lift_vs_fa_usd": round(pol_m["net_score"] - pol_fa["net_score"], 2),
                "model_fight_rate_pct": round(pol_m["fight_rate_pct"], 1),
            }
        )
    return pd.DataFrame(rows)


def run_pipeline(
    dataset_path: Path = DATASET_PATH,
    save_summary: bool = True,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute full reproducible ML & business decision pipeline end-to-end."""
    train_df, val_df, test_df, audit_report, fx_recoverer = load_and_prepare_splits(
        dataset_path
    )

    best_params, cv_tuning_df = tune_models_expanding_cv(
        train_df, smoothing=20.0, include_raw_week=False, random_state=random_state
    )
    bundle = evaluate_models(
        train_df,
        val_df,
        smoothing=20.0,
        include_raw_week=False,
        params_override=best_params,
        random_state=random_state,
        return_bundle=True,
    )

    best_row = bundle.summary_df.iloc[0]
    best_model_name = str(best_row["model"])
    best_cal_method = str(best_row["best_calibrator"])

    y_val = val_df["won"].to_numpy(dtype=np.int64)
    amt_val = val_df["amount_usd"].to_numpy(dtype=np.float64)
    val_oof_probs = bundle.val_oof_cal_probs[best_model_name][best_cal_method]

    best_margin, margin_grid_df = optimize_margin_on_val(y_val, val_oof_probs, amt_val)
    dec_val_m0 = apply_policy(val_oof_probs, amt_val, policy="model_theoretical_ev")
    dec_val_mstar = apply_policy(
        val_oof_probs, amt_val, policy="model_margin_adjusted", margin=best_margin
    )
    val_margin_vs_m0_ci = bootstrap_profit_lift_ci(
        y_val, amt_val, dec_val_mstar, dec_val_m0, random_state=random_state
    )

    final_calibrator, _ = calibrate_probabilities(
        y_val, bundle.val_raw_probs[best_model_name], method=best_cal_method
    )
    calibrator_params: dict[str, Any] = {"method": best_cal_method}
    if hasattr(final_calibrator, "lr_"):
        calibrator_params["slope_a"] = round(float(final_calibrator.lr_.coef_[0][0]), 5)
        calibrator_params["intercept_b"] = round(
            float(final_calibrator.lr_.intercept_[0]), 5
        )
    elif hasattr(final_calibrator, "temperature_"):
        calibrator_params["temperature"] = round(float(final_calibrator.temperature_), 5)

    # Single untouched evaluation on frozen test set (weeks 22..25)
    y_test = test_df["won"].to_numpy(dtype=np.int64)
    amt_test = test_df["amount_usd"].to_numpy(dtype=np.float64)
    X_test = bundle.feature_engineer.transform(test_df)
    test_raw_probs = np.clip(
        bundle.fitted_models[best_model_name].predict_proba(X_test)[:, 1],
        1e-6,
        1.0 - 1e-6,
    )
    test_cal_probs = final_calibrator.predict(test_raw_probs)

    test_prob_raw = evaluate_probabilities(y_test, test_raw_probs)
    test_prob_cal = evaluate_probabilities(y_test, test_cal_probs)

    val_strategies_df = compare_strategies(
        y_val,
        val_oof_probs,
        amt_val,
        best_margin=best_margin,
        df_meta=val_df,
        random_state=random_state,
    )
    test_strategies_df = compare_strategies(
        y_test,
        test_cal_probs,
        amt_test,
        best_margin=best_margin,
        df_meta=test_df,
        random_state=random_state,
    )

    dec_test_heur = apply_policy(
        test_cal_probs, amt_test, policy="rule_domain_heuristic", df_meta=test_df
    )
    dec_test_m0 = apply_policy(test_cal_probs, amt_test, policy="model_theoretical_ev")
    dec_test_mstar = apply_policy(
        test_cal_probs, amt_test, policy="model_margin_adjusted", margin=best_margin
    )
    test_pairwise_ci = {
        "margin_vs_heuristic": _round_dict(
            bootstrap_profit_lift_ci(
                y_test, amt_test, dec_test_mstar, dec_test_heur, random_state=random_state
            ),
            4,
        ),
        "theoretical_ev_vs_heuristic": _round_dict(
            bootstrap_profit_lift_ci(
                y_test, amt_test, dec_test_m0, dec_test_heur, random_state=random_state
            ),
            4,
        ),
        "margin_vs_theoretical_ev": _round_dict(
            bootstrap_profit_lift_ci(
                y_test, amt_test, dec_test_mstar, dec_test_m0, random_state=random_state
            ),
            4,
        ),
    }

    test_segments_df = _evaluate_test_segments(test_df, test_cal_probs, best_margin)

    n_test_unrec = int(test_df["is_amount_usd_unrecoverable"].sum())
    med_amt = float(bundle.feature_engineer.amount_median_)
    unrecoverable_sensitivity = {
        "n_test_unrecoverable_rows": n_test_unrec,
        "guardrail_decision": 0,
        "guardrail_score_impact_usd": 0.0,
        "train_median_amount_usd": round(med_amt, 2),
        "hypothetical_per_row_range_at_train_median_usd": [
            round(-FIGHT_COST, 2),
            round(RECOVERY_RATE * med_amt - FIGHT_COST, 2),
        ],
    }

    summary_json: dict[str, Any] = {
        "data_audit": audit_report,
        "feature_config": {
            "n_features": int(len(bundle.feature_engineer.feature_names_)),
            "smoothing_m": 20.0,
            "include_raw_week": False,
        },
        "selected_model": best_model_name,
        "selected_params": best_params[best_model_name],
        "calibrator": calibrator_params,
        "selected_margin_usd": round(best_margin, 2),
        "val_margin_vs_m0_ci": _round_dict(val_margin_vs_m0_ci, 4),
        "val_probability_metrics": {
            "raw": _round_dict(evaluate_probabilities(y_val, bundle.val_raw_probs[best_model_name])),
            "cal_oof": _round_dict(evaluate_probabilities(y_val, val_oof_probs)),
        },
        "test_probability_metrics": {
            "raw": _round_dict(test_prob_raw),
            "calibrated": _round_dict(test_prob_cal),
        },
        "val_strategies": [
            _round_dict(row, 4) for row in val_strategies_df.to_dict(orient="records")
        ],
        "test_strategies": [
            _round_dict(row, 4) for row in test_strategies_df.to_dict(orient="records")
        ],
        "test_pairwise_ci": test_pairwise_ci,
        "test_segments": test_segments_df.to_dict(orient="records"),
        "unrecoverable_sensitivity": unrecoverable_sensitivity,
    }

    if save_summary:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        summary_path = ARTIFACTS_DIR / "metrics_summary.json"
        summary_path.write_text(
            json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return {
        "summary_json": summary_json,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "fx_recoverer": fx_recoverer,
        "cv_tuning_df": cv_tuning_df,
        "bundle": bundle,
        "margin_grid_df": margin_grid_df,
        "val_strategies_df": val_strategies_df,
        "test_strategies_df": test_strategies_df,
        "test_segments_df": test_segments_df,
        "val_oof_probs": val_oof_probs,
        "test_raw_probs": test_raw_probs,
        "test_cal_probs": test_cal_probs,
        "final_calibrator": final_calibrator,
        "best_model_name": best_model_name,
        "best_cal_method": best_cal_method,
        "best_margin": best_margin,
    }


def main(argv: list[str] | None = None) -> int:
    """Run full training/evaluation pipeline or score a new CSV when --predict is set."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end representment pipeline or score a new dispute CSV."
    )
    parser.add_argument(
        "--predict",
        type=Path,
        default=None,
        help="Optional input CSV path to score new labeled or unlabeled disputes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions.csv"),
        help="Output CSV path used with --predict.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Dataset CSV path used to train or evaluate the pipeline.",
    )
    parser.add_argument(
        "--full-history",
        action="store_true",
        help="Fit on weeks 0..21 and calibrate on 22..25 when scoring with --predict.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional aggregated summary JSON output path when running --predict.",
    )
    args = parser.parse_args(argv)

    if args.predict is not None:
        from src.predict import main as predict_main

        predict_argv = [
            "--input",
            str(args.predict),
            "--output",
            str(args.output),
            "--dataset",
            str(args.dataset),
        ]
        if args.full_history:
            predict_argv.append("--full-history")
        if args.summary_json is not None:
            predict_argv.extend(["--summary-json", str(args.summary_json)])
        return predict_main(predict_argv)

    res = run_pipeline(dataset_path=args.dataset, save_summary=True)
    sj = res["summary_json"]
    print(
        f"Model: {sj['selected_model']} + {sj['calibrator']['method']} "
        f"(margin*={sj['selected_margin_usd']:+.2f})"
    )
    print(
        "Test Probs (Calibrated): "
        f"ROC-AUC={sj['test_probability_metrics']['calibrated']['roc_auc']:.4f}, "
        f"LogLoss={sj['test_probability_metrics']['calibrated']['log_loss']:.4f}, "
        f"Brier={sj['test_probability_metrics']['calibrated']['brier_score']:.4f}, "
        f"ECE={sj['test_probability_metrics']['calibrated']['ece']:.4f}"
    )
    print("\n=== TEST STRATEGY COMPARISON ===")
    cols = [
        "strategy",
        "net_score",
        "lift_vs_fa_usd",
        "lift_vs_fa_pct",
        "oracle_capture_pct",
        "fight_rate_pct",
        "opex_saved_pct",
        "roi_pct",
    ]
    print(res["test_strategies_df"][cols].round(2).to_string(index=False))
    print(f"\nSaved aggregated summary: {ARTIFACTS_DIR / 'metrics_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
