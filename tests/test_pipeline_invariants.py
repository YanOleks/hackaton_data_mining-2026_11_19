"""Automated unit, invariant, privacy, and integration tests for representment pipeline."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR, DATASET_PATH, FIGHT_COST, PROJECT_ROOT, RECOVERY_RATE
from src.data_cleaning import (
    FXAmountRecoverer,
    clean_raw_dataset,
    load_and_prepare_splits,
    temporal_train_val_test_split,
)
from src.decision_policy import apply_policy, optimize_margin_on_val
from src.features import UNSEEN_CATEGORY, FeatureEngineer
from src.metrics import (
    calibration_curve_bins,
    evaluate_policy,
    expected_calibration_error,
    net_profit_score,
    oracle_score,
)
from src.predict import fit_predictor, fit_predictor_from_splits, score_disputes


def _make_synthetic_clean_df(n_rows: int = 60, start_idx: int = 1) -> pd.DataFrame:
    """Build deterministic post-cleaning synthetic dataset with SYN_* IDs."""
    rng = np.random.default_rng(42 + start_idx)
    merchants = ["M01", "M02", "M09"]
    psps = ["PSP_A", "PSP_B"]
    reasons = ["UNAUTHORISED", "4837", "4853"]
    currencies = ["USD", "EUR", "GBP"]

    rows = []
    for i in range(n_rows):
        idx = start_idx + i
        psp = psps[i % len(psps)]
        pm = "paypal" if psp == "PSP_A" else "card"
        brand = "not_card" if pm == "paypal" else "mastercard"
        amt_usd = float(25 + (i * 11) % 150)
        won = 1 if (psp == "PSP_A" or (i % 5 == 0)) else 0
        rows.append(
            {
                "dispute_id": f"SYN_{idx:04d}",
                "merchant_id": merchants[i % len(merchants)],
                "psp": psp,
                "payment_method": pm,
                "card_brand": brand,
                "reason_category": "fraud" if i % 2 == 0 else "consumer_dispute",
                "reason_code": reasons[i % len(reasons)],
                "currency": currencies[i % len(currencies)],
                "amount": amt_usd,
                "amount_usd": amt_usd,
                "dispute_week": i % 18,
                "dispute_weekday": float(rng.integers(0, 7)),
                "won": won,
                "is_merchant_missing": 0,
                "is_reason_code_missing": 0,
                "is_card_brand_missing": 0,
                "is_currency_missing": 0,
                "is_currency_other": 0,
                "is_weekday_missing": 0,
                "was_amount_usd_repaired": 0,
                "was_amount_usd_fx_recovered": 0,
                "is_fx_fallback_used": 0,
                "is_amount_usd_unrecoverable": 0,
            }
        )
    return pd.DataFrame(rows)


def test_clean_raw_dataset_synthetic_invariants() -> None:
    """Verify dedup, token normalization, week filtering, and all amount repairs."""
    base = {
        "dispute_id": "SYN_001",
        "merchant_id": "M01",
        "psp": "PSP_A",
        "payment_method": "PayPal",
        "card_brand": "-",
        "reason_category": "Consumer Dispute",
        "reason_code": "UNAUTHORISED",
        "currency": "€",
        "amount": 50.0,
        "amount_usd": 50000.0,
        "dispute_week": 5,
        "dispute_weekday": 2,
        "won": 1,
    }
    raw = pd.DataFrame(
        [
            base,
            base.copy(),  # Exact duplicate
            {
                **base,
                "dispute_id": "SYN_002",
                "payment_method": "CARD",
                "card_brand": "mastercrad",
                "currency": "$",
                "amount": 9999999.0,
                "amount_usd": 999999.0,
                "dispute_weekday": -1,
                "dispute_week": 10,
            },
            {
                **base,
                "dispute_id": "SYN_003",
                "payment_method": "card",
                "card_brand": "MC",
                "currency": "gbp",
                "amount": -40.0,
                "amount_usd": -55.0,
                "dispute_weekday": "?",
                "dispute_week": 15,
            },
            {
                **base,
                "dispute_id": "SYN_004",
                "currency": "OTHER",
                "amount": 0.0,
                "amount_usd": 0.0,
                "dispute_weekday": 12,
                "dispute_week": 20,
            },
            {
                **base,
                "dispute_id": "SYN_005",
                "dispute_week": 2026,
            },
            {
                **base,
                "dispute_id": "SYN_006",
                "dispute_week": -3,
            },
        ]
    )

    clean_df, audit = clean_raw_dataset(raw)

    assert audit["raw_rows"] == 7
    assert audit["exact_duplicates_dropped"] == 1
    assert audit["dedup_rows"] == 6
    assert audit["invalid_week_rows_dropped"] == 2
    assert audit["clean_valid_week_rows"] == 4
    assert len(clean_df) == 4

    row1 = clean_df.loc[clean_df["dispute_id"] == "SYN_001"].iloc[0]
    assert row1["payment_method"] == "paypal"
    assert row1["card_brand"] == "not_card"
    assert row1["reason_category"] == "consumer_dispute"
    assert row1["currency"] == "EUR"
    assert row1["amount_usd"] == pytest.approx(50.0)
    assert row1["was_amount_usd_repaired"] == 1

    row2 = clean_df.loc[clean_df["dispute_id"] == "SYN_002"].iloc[0]
    assert row2["payment_method"] == "card"
    assert row2["card_brand"] == "mastercard"
    assert row2["currency"] == "USD"
    assert np.isnan(row2["amount"])
    assert np.isnan(row2["amount_usd"])
    assert np.isnan(row2["dispute_weekday"])

    row3 = clean_df.loc[clean_df["dispute_id"] == "SYN_003"].iloc[0]
    assert row3["card_brand"] == "mastercard"
    assert row3["currency"] == "GBP"
    assert row3["amount"] == pytest.approx(40.0)
    assert row3["amount_usd"] == pytest.approx(55.0)
    assert np.isnan(row3["dispute_weekday"])

    row4 = clean_df.loc[clean_df["dispute_id"] == "SYN_004"].iloc[0]
    assert row4["is_currency_other"] == 1
    assert np.isnan(row4["amount"])
    assert np.isnan(row4["amount_usd"])
    assert np.isnan(row4["dispute_weekday"])


def test_temporal_split_strict_order_and_disjoint_ids() -> None:
    """Verify chronological split bounds, totals, and disjoint dispute IDs."""
    rows = []
    for week in range(26):
        rows.append({"dispute_id": f"SYN_{week:03d}_A", "dispute_week": week, "won": week % 2})
        rows.append({"dispute_id": f"SYN_{week:03d}_B", "dispute_week": week, "won": 1})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_df, val_df, test_df = temporal_train_val_test_split(df)

    assert len(train_df) == 18 * 2
    assert len(val_df) == 4 * 2
    assert len(test_df) == 4 * 2
    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    assert train_df["dispute_week"].between(0, 17).all()
    assert val_df["dispute_week"].between(18, 21).all()
    assert test_df["dispute_week"].between(22, 25).all()
    assert train_df["dispute_week"].max() < val_df["dispute_week"].min()
    assert val_df["dispute_week"].max() < test_df["dispute_week"].min()

    ids_train = set(train_df["dispute_id"])
    ids_val = set(val_df["dispute_id"])
    ids_test = set(test_df["dispute_id"])
    assert ids_train.isdisjoint(ids_val)
    assert ids_train.isdisjoint(ids_test)
    assert ids_val.isdisjoint(ids_test)


def test_fx_recoverer_zero_leakage_from_val_test() -> None:
    """Verify FX medians are learned strictly from train and ignore test rates."""
    train_df = pd.DataFrame(
        [
            {"merchant_id": "M01", "currency": "EUR", "amount": 100.0, "amount_usd": 115.0},
            {"merchant_id": "M01", "currency": "EUR", "amount": 200.0, "amount_usd": 230.0},
            {"merchant_id": "M02", "currency": "USD", "amount": 50.0, "amount_usd": 50.0},
        ]
    )
    poisoned_test = pd.DataFrame(
        [
            {"merchant_id": "M01", "currency": "EUR", "amount": 100.0, "amount_usd": 500.0},
            {"merchant_id": "M01", "currency": "EUR", "amount": 100.0, "amount_usd": np.nan},
            {"merchant_id": "M02", "currency": "USD", "amount": np.nan, "amount_usd": np.nan},
        ]
    )

    recoverer = FXAmountRecoverer().fit(train_df)
    assert recoverer.fx_rates_["EUR"] == pytest.approx(1.15)

    out_test = recoverer.transform(poisoned_test)
    assert out_test.loc[1, "amount_usd"] == pytest.approx(115.0)
    assert out_test.loc[1, "was_amount_usd_fx_recovered"] == 1
    assert out_test.loc[1, "is_fx_fallback_used"] == 0
    assert np.isnan(out_test.loc[2, "amount_usd"])
    assert out_test.loc[2, "is_amount_usd_unrecoverable"] == 1


def test_net_profit_score_pdf_worked_example() -> None:
    """Verify exact Score formula using the worked example (C=$3, $14 vs $13)."""
    y_true = np.array([1, 0, 1])
    amount_usd = np.array([100.0, 40.0, 10.0])  # V = [20.0, 8.0, 2.0] at rate=0.20
    model_decisions = np.array([1, 1, 0])
    fight_always = np.array([1, 1, 1])

    score_model = net_profit_score(
        y_true, amount_usd, model_decisions, recovery_rate=0.20, fight_cost=3.0
    )
    score_always = net_profit_score(
        y_true, amount_usd, fight_always, recovery_rate=0.20, fight_cost=3.0
    )
    score_oracle = oracle_score(y_true, amount_usd, recovery_rate=0.20, fight_cost=3.0)

    assert score_model == pytest.approx(14.0)
    assert score_always == pytest.approx(13.0)
    assert score_oracle == pytest.approx(17.0)


def test_ece_edge_case_prob_one_and_nan_policy_eval() -> None:
    """Verify prob==1.0 lands in top ECE bin and NaN amounts are excluded safely."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])

    bins_df = calibration_curve_bins(y_true, y_prob, n_bins=10)
    assert int(bins_df["count"].sum()) == len(y_true)
    assert expected_calibration_error(y_true, y_prob, n_bins=10) == pytest.approx(0.0)

    y_pol = np.array([1, 0, 1])
    amt_pol = np.array([100.0, np.nan, 50.0])
    dec_pol = np.array([1, 0, 1])
    metrics = evaluate_policy(y_pol, amt_pol, dec_pol)
    assert metrics["n_evaluated"] == 2
    assert metrics["n_fought"] == 2
    expected_net = (RECOVERY_RATE * 100.0 - FIGHT_COST) + (RECOVERY_RATE * 50.0 - FIGHT_COST)
    assert metrics["net_score"] == pytest.approx(expected_net)


def test_feature_engineer_invariants_unseen_oof_and_single_row() -> None:
    """Verify zero-NaN numeric matrix, __UNSEEN__, no raw week, batch==single, and OOF TE."""
    train_df = _make_synthetic_clean_df(n_rows=60, start_idx=1)
    # Inject a singleton merchant to verify OOF fit_transform cannot leak its own target
    singleton = train_df.iloc[[0]].copy()
    singleton["dispute_id"] = "SYN_SINGLETON"
    singleton["merchant_id"] = "M_SINGLETON_ONLY"
    singleton["psp"] = "PSP_A"
    singleton["reason_code"] = "UNAUTHORISED"
    singleton["won"] = 0
    train_df = pd.concat([train_df, singleton], ignore_index=True)
    y_train = train_df["won"]

    val_df = _make_synthetic_clean_df(n_rows=6, start_idx=500)
    val_df["dispute_week"] = 19
    val_df.loc[0, "merchant_id"] = "M_COLD_START_NEW"
    val_df.loc[1, "card_brand"] = "brand_never_seen"

    fe = FeatureEngineer(smoothing=20.0, n_splits=5, include_raw_week=False, random_state=42)
    X_train_oof = fe.fit_transform(train_df, y_train)
    X_val = fe.transform(val_df)

    assert "dispute_week" not in fe.feature_names_
    assert not X_train_oof[fe.numeric_features_].isna().any().any()
    assert not X_val[fe.numeric_features_].isna().any().any()

    assert str(X_val.loc[0, "merchant_id"]) == UNSEEN_CATEGORY
    assert str(X_val.loc[1, "card_brand"]) == UNSEEN_CATEGORY

    single_row = fe.transform(val_df.iloc[[0]])
    pd.testing.assert_frame_equal(single_row, X_val.iloc[[0]])

    # Singleton row held out in OOF receives its parent hierarchical prior (psp -> te_psp_reason)
    singleton_oof_val = float(X_train_oof.loc[train_df["dispute_id"] == "SYN_SINGLETON", "te_merchant_psp"].iloc[0])
    assert singleton_oof_val > 0.5


def test_decision_policy_guardrails_and_margin_monotonicity() -> None:
    """Verify <=$30 and NaN always yield decision=0, monotonicity in margin, and determinism."""
    amounts = np.array([0.0, 15.0, 30.0, 30.01, 100.0, np.nan])
    probs = np.ones(len(amounts))
    meta = pd.DataFrame(
        {
            "psp": ["PSP_A"] * len(amounts),
            "merchant_id": ["M01"] * len(amounts),
            "reason_code": ["UNAUTHORISED"] * len(amounts),
        }
    )

    for pol in (
        "rule_amount_gt_30",
        "rule_domain_heuristic",
        "model_theoretical_ev",
        "model_margin_adjusted",
    ):
        dec = apply_policy(probs, amounts, policy=pol, margin=0.25, df_meta=meta)
        assert dec[0] == 0
        assert dec[1] == 0
        assert dec[2] == 0
        assert dec[5] == 0

    rng = np.random.default_rng(7)
    amt_grid = rng.uniform(35.0, 200.0, size=200)
    p_grid = rng.uniform(0.1, 0.99, size=200)
    y_grid = (rng.uniform(0.0, 1.0, size=200) < p_grid).astype(np.int64)

    n_low = int(apply_policy(p_grid, amt_grid, "model_margin_adjusted", margin=-1.0).sum())
    n_zero = int(apply_policy(p_grid, amt_grid, "model_margin_adjusted", margin=0.0).sum())
    n_high = int(apply_policy(p_grid, amt_grid, "model_margin_adjusted", margin=2.0).sum())
    assert n_high <= n_zero <= n_low

    m1, g1 = optimize_margin_on_val(y_grid, p_grid, amt_grid)
    m2, g2 = optimize_margin_on_val(y_grid, p_grid, amt_grid)
    assert m1 == m2
    pd.testing.assert_frame_equal(g1, g2)


def test_metrics_summary_json_internal_consistency() -> None:
    """Verify arithmetic consistency of artifacts/metrics_summary.json."""
    summary_path = ARTIFACTS_DIR / "metrics_summary.json"
    assert summary_path.is_file(), f"Missing summary artifact: {summary_path}"
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    audit = data["data_audit"]
    splits = audit["split_summary"]
    total_split_rows = splits["train"]["rows"] + splits["val"]["rows"] + splits["test"]["rows"]
    assert total_split_rows == audit["clean_valid_week_rows"] == 10616

    for split_key in ("val_strategies", "test_strategies"):
        strategies = data[split_key]
        baseline = next(row for row in strategies if row["policy_key"] == "fight_always")
        for row in strategies:
            assert row["opex_usd"] == pytest.approx(row["n_fought"] * FIGHT_COST, abs=1e-4)
            assert row["opex_saved_usd"] == pytest.approx(
                baseline["opex_usd"] - row["opex_usd"], abs=1e-4
            )
            assert row["lift_vs_fa_usd"] == pytest.approx(
                row["net_score"] - baseline["net_score"], abs=1e-4
            )
            assert row["roi_pct"] == pytest.approx(
                row["net_score"] / row["opex_usd"] * 100.0, abs=0.02
            )
            assert row["oracle_capture_pct"] == pytest.approx(
                row["net_score"] / row["oracle_score"] * 100.0, abs=0.02
            )


def test_repository_privacy_no_raw_dispute_ids_and_no_data_files() -> None:
    """Scan public repository files for zero leaked dispute_id values or data artifacts."""
    id_pattern = re.compile(r"\bD\d{5}\b")
    paths_to_scan: list[Path] = []
    for single in ("README.md", "requirements.txt", "artifacts/metrics_summary.json"):
        p = PROJECT_ROOT / single
        if p.is_file():
            paths_to_scan.append(p)
    for folder, glob_pat in (("src", "*.py"), ("tests", "*.py"), ("notebooks", "*.ipynb")):
        d = PROJECT_ROOT / folder
        if d.is_dir():
            paths_to_scan.extend(sorted(d.rglob(glob_pat)))

    for path in paths_to_scan:
        content = path.read_text(encoding="utf-8", errors="replace")
        matches = id_pattern.findall(content)
        assert not matches, f"Raw dispute_id pattern leaked in {path}: {matches[:3]}"

    if (PROJECT_ROOT / ".git").exists():
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=PROJECT_ROOT, text=True
        ).splitlines()
        bad_suffixes = {".csv", ".parquet", ".xlsx", ".db", ".sqlite"}
        for rel in tracked:
            p = Path(rel)
            assert p.suffix.lower() not in bad_suffixes, f"Data file tracked in Git: {rel}"
            assert "dataset" not in p.name.lower(), f"Dataset-named file tracked in Git: {rel}"


@pytest.mark.skipif(not DATASET_PATH.exists(), reason="dataset.csv not present locally")
def test_real_dataset_cleaning_and_split_invariants() -> None:
    """Verify full cleaning, split counts, M12 cold-start, and FX rates on dataset.csv."""
    train_df, val_df, test_df, audit, fx = load_and_prepare_splits(DATASET_PATH)

    assert audit["raw_rows"] == 10838
    assert audit["dedup_rows"] == 10680
    assert audit["clean_valid_week_rows"] == 10616
    assert len(train_df) == 7246
    assert len(val_df) == 1683
    assert len(test_df) == 1687

    all_ids = pd.concat(
        [train_df["dispute_id"], val_df["dispute_id"], test_df["dispute_id"]], ignore_index=True
    )
    assert all_ids.is_unique

    for split_df in (train_df, val_df, test_df):
        valid_amt = split_df["amount_usd"].dropna()
        assert (valid_amt > 0).all()
        assert (valid_amt < 999999.0).all()

    assert int((train_df["merchant_id"] == "M12").sum()) == 0
    assert int((val_df["merchant_id"] == "M12").sum()) == 29
    assert int((test_df["merchant_id"] == "M12").sum()) == 107

    summary = json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    expected_fx = summary["data_audit"]["fx_rates_fit_on_train"]
    for cur, rate in expected_fx.items():
        assert fx.fx_rates_[cur] == pytest.approx(rate, abs=1e-4)


def test_inference_unlabeled_future_week_and_unseen_merchant() -> None:
    """Verify unlabeled inference preserves 1-to-1 rows, repairs amounts, and obeys guardrails."""
    train_raw = _make_synthetic_clean_df(n_rows=60, start_idx=1)
    val_raw = _make_synthetic_clean_df(n_rows=20, start_idx=201)
    predictor = fit_predictor_from_splits(train_raw, val_raw, full_history=False, random_state=42)

    base_row = {
        "dispute_id": "SYN_FUT_001",
        "merchant_id": "M99",
        "psp": "PSP_A",
        "payment_method": "PayPal",
        "card_brand": "-",
        "reason_category": "fraud",
        "reason_code": "UNAUTHORISED",
        "currency": "USD",
        "amount": 120.0,
        "amount_usd": 120.0,
        "dispute_week": 26,
        "dispute_weekday": 1,
    }
    unlabeled_raw = pd.DataFrame(
        [
            base_row,  # Future week 26, unseen merchant M99
            base_row.copy(),  # Exact duplicate must stay 1-to-1 in inference
            {**base_row, "dispute_id": "SYN_FUT_002", "amount": 20.0, "amount_usd": 20.0, "dispute_week": 27},
            {**base_row, "dispute_id": "SYN_FUT_003", "amount": 30.0, "amount_usd": 30.0, "dispute_week": 29},
            {**base_row, "dispute_id": "SYN_FUT_004", "amount": np.nan, "amount_usd": np.nan, "dispute_week": 999},
            {**base_row, "dispute_id": "SYN_FUT_005", "amount": 80.0, "amount_usd": 80000.0, "dispute_week": 28},
        ]
    )

    pred_df, report = score_disputes(unlabeled_raw, predictor)

    assert len(pred_df) == len(unlabeled_raw) == 6
    assert pred_df["p_won"].between(0.0, 1.0, inclusive="neither").all()
    assert np.isfinite(pred_df["p_won"]).all()

    assert pred_df.loc[2, "decision"] == 0
    assert pred_df.loc[2, "decision_reason"] == "skip_amount_le_30"
    assert pred_df.loc[3, "decision"] == 0
    assert pred_df.loc[3, "decision_reason"] == "skip_amount_le_30"
    assert pred_df.loc[4, "decision"] == 0
    assert pred_df.loc[4, "decision_reason"] == "skip_unrecoverable_amount"
    assert pred_df.loc[5, "amount_usd_clean"] == pytest.approx(80.0)

    assert "realized_evaluation" not in report
    assert not re.search(r"\bD\d{5}\b", json.dumps(report))


@pytest.mark.skipif(not DATASET_PATH.exists(), reason="dataset.csv not present locally")
def test_inference_matches_frozen_test_score() -> None:
    """Verify unlabeled scoring of frozen test rows reproduces exact $9,710.40 score."""
    raw_df = pd.read_csv(DATASET_PATH)
    _, _, test_df, _, _ = load_and_prepare_splits(DATASET_PATH)

    raw_dedup = raw_df.drop_duplicates()
    week_num = pd.to_numeric(raw_dedup["dispute_week"], errors="coerce")
    raw_test_unlabeled = (
        raw_dedup.loc[week_num.between(22, 25)]
        .drop(columns=["won"])
        .reset_index(drop=True)
    )

    predictor_std = fit_predictor(DATASET_PATH, full_history=False)
    pred_df, report = score_disputes(raw_test_unlabeled, predictor_std)

    assert len(pred_df) == len(test_df) == 1687
    assert (pred_df["dispute_id"].to_numpy() == test_df["dispute_id"].to_numpy()).all()
    assert "realized_evaluation" not in report

    y_true = test_df["won"].to_numpy(dtype=np.int64)
    amt_true = test_df["amount_usd"].to_numpy(dtype=np.float64)
    pol = evaluate_policy(y_true, amt_true, pred_df["decision"].to_numpy(dtype=np.int64))
    assert pol["net_score"] == pytest.approx(9710.40, abs=1e-4)

    predictor_full = fit_predictor(DATASET_PATH, full_history=True)
    assert predictor_full.train_rows == 8929
    assert predictor_full.cal_rows == 1687
    pred_full_df, _ = score_disputes(raw_test_unlabeled.iloc[:10], predictor_full)
    assert pred_full_df["p_won"].between(0.0, 1.0, inclusive="neither").all()
