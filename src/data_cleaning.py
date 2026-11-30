"""Deterministic data cleaning, temporal splitting, and leakage-free FX recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DATASET_PATH,
    DIRTY_MISSING_TOKENS,
    ID_COL,
    TARGET_COL,
    TEST_MAX_WEEK,
    TIME_COL,
    TRAIN_MAX_WEEK,
    VAL_MAX_WEEK,
    VALID_WEEK_MAX,
    VALID_WEEK_MIN,
)

SENTINEL_AMOUNT = 9999999.0
SENTINEL_AMOUNT_USD = 999999.0
SCALING_X1000_RATIO_MIN = 200.0
SCALING_X1000_RATIO_MAX = 2000.0
VALID_WEEKDAY_MIN = 0
VALID_WEEKDAY_MAX = 6

CARD_BRAND_MAP = {
    "mastercrad": "mastercard",
    "mc": "mastercard",
}

CURRENCY_MAP = {
    "$": "USD",
    "US$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "gbp": "GBP",
}


def _normalize_string_columns(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Strip whitespace and convert dirty missing placeholders to pandas NA."""
    out = df.copy()
    dirty_counts: dict[str, int] = {}
    tokens = set(DIRTY_MISSING_TOKENS) | {""}
    for col in columns:
        if col not in out.columns:
            continue
        series = out[col].astype("string").str.strip()
        dirty_mask = series.isin(tokens).fillna(False)
        dirty_counts[col] = int(dirty_mask.sum())
        out[col] = series.mask(dirty_mask, pd.NA)
    return out, dirty_counts


def _repair_amounts(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Repair sentinel values, x1000 scaling errors, sign flips, and zero amounts."""
    out = df.copy()
    amt = pd.to_numeric(out["amount"], errors="coerce").astype("float64")
    usd = pd.to_numeric(out["amount_usd"], errors="coerce").astype("float64")
    repaired_usd = pd.Series(False, index=out.index)

    amt_sentinel_mask = amt == SENTINEL_AMOUNT
    usd_sentinel_mask = usd == SENTINEL_AMOUNT_USD
    amt = amt.mask(amt_sentinel_mask, np.nan)
    usd = usd.mask(usd_sentinel_mask, np.nan)
    repaired_usd |= usd_sentinel_mask

    ratio = usd / amt
    x1000_mask = (
        (amt > 0)
        & (usd > 0)
        & ratio.between(SCALING_X1000_RATIO_MIN, SCALING_X1000_RATIO_MAX)
    )
    usd = usd.mask(x1000_mask, usd / 1000.0)
    repaired_usd |= x1000_mask

    amt_neg_mask = amt < 0
    usd_neg_mask = usd < 0
    amt = amt.mask(amt_neg_mask, amt.abs())
    usd = usd.mask(usd_neg_mask, usd.abs())
    repaired_usd |= usd_neg_mask

    amt_zero_mask = amt == 0
    usd_zero_mask = usd == 0
    amt = amt.mask(amt_zero_mask, np.nan)
    usd = usd.mask(usd_zero_mask, np.nan)
    repaired_usd |= usd_zero_mask

    out["amount"] = amt
    out["amount_usd"] = usd
    out["was_amount_usd_repaired"] = repaired_usd.astype("int8")

    stats = {
        "amount_sentinel_masked": int(amt_sentinel_mask.sum()),
        "amount_usd_sentinel_masked": int(usd_sentinel_mask.sum()),
        "amount_usd_x1000_divided": int(x1000_mask.sum()),
        "amount_negative_abs": int(amt_neg_mask.sum()),
        "amount_usd_negative_abs": int(usd_neg_mask.sum()),
        "amount_zero_masked": int(amt_zero_mask.sum()),
        "amount_usd_zero_masked": int(usd_zero_mask.sum()),
    }
    return out, stats


def clean_raw_dataset(
    df: pd.DataFrame, is_inference: bool = False
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate, normalize dirty tokens/categories, filter bad weeks, and repair amounts."""
    out = df.copy()
    raw_rows = int(len(out))

    if is_inference:
        if ID_COL not in out.columns:
            out[ID_COL] = [f"ROW_{idx + 1:05d}" for idx in range(raw_rows)]
        exact_duplicates_detected = int(out.duplicated().sum())
        dedup_view = out.drop_duplicates()
        conflicting_id_duplicates_detected = int(dedup_view[ID_COL].duplicated().sum())
        exact_duplicates_dropped = 0
        conflicting_id_duplicates = 0
        dedup_rows = raw_rows
        for col in (
            "merchant_id",
            "psp",
            "payment_method",
            "card_brand",
            "reason_category",
            "reason_code",
            "currency",
            "dispute_weekday",
            "amount",
            "amount_usd",
        ):
            if col not in out.columns:
                out[col] = np.nan
    else:
        out = out.drop_duplicates().copy()
        exact_duplicates_dropped = raw_rows - int(len(out))

        conflicting_id_duplicates = int(out[ID_COL].duplicated().sum())
        if conflicting_id_duplicates > 0:
            out = out.drop_duplicates(subset=[ID_COL], keep="first").copy()
        dedup_rows = int(len(out))
        exact_duplicates_detected = exact_duplicates_dropped
        conflicting_id_duplicates_detected = conflicting_id_duplicates

    string_cols = [
        "merchant_id",
        "psp",
        "payment_method",
        "card_brand",
        "reason_category",
        "reason_code",
        "currency",
        "dispute_weekday",
        "amount",
        "amount_usd",
    ]
    out, dirty_token_counts = _normalize_string_columns(out, string_cols)

    out["is_merchant_missing"] = out["merchant_id"].isna().astype("int8")
    out["is_reason_code_missing"] = out["reason_code"].isna().astype("int8")
    out["is_card_brand_missing"] = out["card_brand"].isna().astype("int8")
    out["is_currency_missing"] = out["currency"].isna().astype("int8")

    out["payment_method"] = (
        out["payment_method"]
        .str.lower()
        .str.replace(" ", "", regex=False)
        .fillna("MISSING")
        .astype(str)
    )

    brand = out["card_brand"].str.lower().replace(CARD_BRAND_MAP)
    paypal_fill_mask = (out["payment_method"] == "paypal") & brand.isna()
    paypal_card_brand_filled = int(paypal_fill_mask.sum())
    brand = brand.mask(paypal_fill_mask, "not_card")
    out["card_brand"] = brand.fillna("MISSING").astype(str)

    out["reason_category"] = (
        out["reason_category"]
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .fillna("MISSING")
        .astype(str)
    )

    currency = out["currency"].replace(CURRENCY_MAP)
    out["is_currency_other"] = (currency == "OTHER").fillna(False).astype("int8")
    out["currency"] = currency.fillna("MISSING").astype(str)

    for col in ("merchant_id", "reason_code", "psp"):
        out[col] = out[col].fillna("MISSING").astype(str)

    weekday = pd.to_numeric(out["dispute_weekday"], errors="coerce").astype("float64")
    bad_weekday_mask = weekday.notna() & (
        (weekday < VALID_WEEKDAY_MIN) | (weekday > VALID_WEEKDAY_MAX)
    )
    invalid_weekday_out_of_range = int(bad_weekday_mask.sum())
    weekday = weekday.mask(bad_weekday_mask, np.nan)
    out["dispute_weekday"] = weekday
    out["is_weekday_missing"] = weekday.isna().astype("int8")

    dispute_week_missing_col = TIME_COL not in out.columns
    if is_inference:
        invalid_week_rows = 0
        if not dispute_week_missing_col:
            week = pd.to_numeric(out[TIME_COL], errors="coerce")
            bad_week_mask = week.isna() | (week < VALID_WEEK_MIN) | (week > VALID_WEEK_MAX)
            out_of_range_week_rows = int(bad_week_mask.sum())
            invalid_week_breakdown = {
                ("NaN" if pd.isna(k) else str(int(k))): int(v)
                for k, v in week[bad_week_mask].value_counts(dropna=False).items()
            }
            out[TIME_COL] = week.astype("float64")
        else:
            out_of_range_week_rows = raw_rows
            invalid_week_breakdown = {}
    else:
        week = pd.to_numeric(out[TIME_COL], errors="coerce")
        bad_week_mask = week.isna() | (week < VALID_WEEK_MIN) | (week > VALID_WEEK_MAX)
        invalid_week_rows = int(bad_week_mask.sum())
        out_of_range_week_rows = invalid_week_rows
        invalid_week_breakdown = {
            ("NaN" if pd.isna(k) else str(int(k))): int(v)
            for k, v in week[bad_week_mask].value_counts(dropna=False).items()
        }
        out = out.loc[~bad_week_mask].copy()
        out[TIME_COL] = week.loc[~bad_week_mask].astype("int64")

    out, amount_repair_stats = _repair_amounts(out)

    has_valid_target = False
    if is_inference:
        if TARGET_COL in out.columns:
            parsed_target = pd.to_numeric(out[TARGET_COL], errors="coerce")
            valid_binary = (
                len(parsed_target) > 0
                and parsed_target.notna().all()
                and set(parsed_target.astype("int64").unique()).issubset({0, 1})
            )
            if valid_binary:
                out[TARGET_COL] = parsed_target.astype("int64")
                has_valid_target = True
            else:
                out[TARGET_COL] = parsed_target.astype("float64")
    else:
        out[TARGET_COL] = pd.to_numeric(out[TARGET_COL], errors="raise").astype("int64")
        has_valid_target = True

    out = out.reset_index(drop=True)

    audit_report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "conflicting_id_duplicates_dropped": conflicting_id_duplicates,
        "dedup_rows": dedup_rows,
        "invalid_week_rows_dropped": invalid_week_rows,
        "invalid_week_breakdown": invalid_week_breakdown,
        "clean_valid_week_rows": int(len(out)),
        "dirty_missing_tokens_replaced": dirty_token_counts,
        "paypal_card_brand_filled": paypal_card_brand_filled,
        "invalid_weekday_out_of_range_masked": invalid_weekday_out_of_range,
        "amount_repairs": amount_repair_stats,
        "post_clean_missing_amount_usd": int(out["amount_usd"].isna().sum()),
        "currency_other_rows": int(out["is_currency_other"].sum()),
    }
    if is_inference:
        audit_report["exact_duplicates_detected"] = exact_duplicates_detected
        audit_report["conflicting_id_duplicates_detected"] = conflicting_id_duplicates_detected
        audit_report["out_of_training_week_rows"] = out_of_range_week_rows
        audit_report["dispute_week_column_missing"] = dispute_week_missing_col
        audit_report["has_valid_target"] = has_valid_target
    return out, audit_report


def temporal_train_val_test_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split cleaned dataset chronologically by dispute_week into train, val, and test."""
    if df[TIME_COL].isna().any():
        raise ValueError("dispute_week contains NaN values before temporal split.")
    if not df[TIME_COL].between(VALID_WEEK_MIN, VALID_WEEK_MAX).all():
        raise ValueError("dispute_week contains out-of-range values before temporal split.")

    train_df = df.loc[df[TIME_COL] <= TRAIN_MAX_WEEK].copy().reset_index(drop=True)
    val_df = (
        df.loc[(df[TIME_COL] > TRAIN_MAX_WEEK) & (df[TIME_COL] <= VAL_MAX_WEEK)]
        .copy()
        .reset_index(drop=True)
    )
    test_df = (
        df.loc[(df[TIME_COL] > VAL_MAX_WEEK) & (df[TIME_COL] <= TEST_MAX_WEEK)]
        .copy()
        .reset_index(drop=True)
    )

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more temporal splits are empty.")
    if len(train_df) + len(val_df) + len(test_df) != len(df):
        raise ValueError("Temporal split does not cover all rows.")
    if not (
        train_df[TIME_COL].max() < val_df[TIME_COL].min()
        and val_df[TIME_COL].max() < test_df[TIME_COL].min()
    ):
        raise ValueError("Temporal ordering violated across splits.")

    return train_df, val_df, test_df


class FXAmountRecoverer:
    """Recover missing/corrupted amount_usd values using FX medians fit strictly on train."""

    def __init__(self, fallback_rate: float = 1.0) -> None:
        self.fallback_rate = float(fallback_rate)
        self.fx_rates_: dict[str, float] = {}
        self.merchant_fx_rates_: dict[str, float] = {}
        self.global_fx_rate_: float = float(fallback_rate)
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> FXAmountRecoverer:
        """Estimate currency-to-USD median rates on valid training rows."""
        base_valid = (
            train_df["amount"].notna()
            & (train_df["amount"] > 0)
            & train_df["amount_usd"].notna()
            & (train_df["amount_usd"] > 0)
        )
        ratios = train_df["amount_usd"] / train_df["amount"]

        cur_valid = base_valid & (~train_df["currency"].isin(["OTHER", "MISSING"]))
        self.fx_rates_ = {
            str(k): float(v)
            for k, v in ratios.loc[cur_valid]
            .groupby(train_df.loc[cur_valid, "currency"])
            .median()
            .items()
        }

        merch_valid = base_valid & (train_df["merchant_id"] != "MISSING")
        self.merchant_fx_rates_ = {
            str(k): float(v)
            for k, v in ratios.loc[merch_valid]
            .groupby(train_df.loc[merch_valid, "merchant_id"])
            .median()
            .items()
        }

        self.global_fx_rate_ = (
            float(ratios.loc[base_valid].median())
            if base_valid.any()
            else self.fallback_rate
        )
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute recoverable amount_usd values and flag unrecoverable rows."""
        if not self.is_fitted_:
            raise RuntimeError("FXAmountRecoverer must be fitted before calling transform.")

        out = df.copy()
        recoverable_mask = (
            out["amount_usd"].isna() & out["amount"].notna() & (out["amount"] > 0)
        )

        cur_rate = out["currency"].map(self.fx_rates_)
        merch_rate = out["merchant_id"].map(self.merchant_fx_rates_)
        effective_rate = (
            cur_rate.fillna(merch_rate).fillna(self.global_fx_rate_).astype("float64")
        )

        out["was_amount_usd_fx_recovered"] = recoverable_mask.astype("int8")
        out["is_fx_fallback_used"] = (recoverable_mask & cur_rate.isna()).astype("int8")
        out.loc[recoverable_mask, "amount_usd"] = np.round(
            out.loc[recoverable_mask, "amount"] * effective_rate.loc[recoverable_mask]
        )

        if "was_amount_usd_repaired" in out.columns:
            out["was_amount_usd_repaired"] = (
                (out["was_amount_usd_repaired"] == 1) | recoverable_mask
            ).astype("int8")
        else:
            out["was_amount_usd_repaired"] = recoverable_mask.astype("int8")

        out["is_amount_usd_unrecoverable"] = out["amount_usd"].isna().astype("int8")
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit FX rates on train_df and transform it."""
        return self.fit(train_df).transform(train_df)


def load_and_prepare_splits(
    path: Path = DATASET_PATH,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
    FXAmountRecoverer,
]:
    """Load raw dataset, clean deterministically, split chronologically, and recover FX."""
    raw_df = pd.read_csv(path)
    clean_df, audit_report = clean_raw_dataset(raw_df)
    train_raw, val_raw, test_raw = temporal_train_val_test_split(clean_df)

    fx_recoverer = FXAmountRecoverer()
    train_df = fx_recoverer.fit_transform(train_raw)
    val_df = fx_recoverer.transform(val_raw)
    test_df = fx_recoverer.transform(test_raw)

    audit_report["fx_rates_fit_on_train"] = {
        k: round(v, 4) for k, v in sorted(fx_recoverer.fx_rates_.items())
    }
    audit_report["split_summary"] = {
        "train": {
            "rows": int(len(train_df)),
            "won_rate": round(float(train_df[TARGET_COL].mean()), 4),
            "unrecoverable_usd": int(train_df["is_amount_usd_unrecoverable"].sum()),
        },
        "val": {
            "rows": int(len(val_df)),
            "won_rate": round(float(val_df[TARGET_COL].mean()), 4),
            "unrecoverable_usd": int(val_df["is_amount_usd_unrecoverable"].sum()),
        },
        "test": {
            "rows": int(len(test_df)),
            "won_rate": round(float(test_df[TARGET_COL].mean()), 4),
            "unrecoverable_usd": int(test_df["is_amount_usd_unrecoverable"].sum()),
        },
    }
    return train_df, val_df, test_df, audit_report, fx_recoverer
