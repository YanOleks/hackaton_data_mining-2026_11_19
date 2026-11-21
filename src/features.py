"""Leakage-free feature engineering with hierarchical Bayesian target encoding."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import BREAKEVEN_AMOUNT_USD, RANDOM_STATE, TIME_COL

UNSEEN_CATEGORY = "__UNSEEN__"

BASE_CATEGORICAL_COLS = [
    "merchant_id",
    "psp",
    "payment_method",
    "card_brand",
    "reason_category",
    "reason_code",
    "currency",
]

INTERACTION_CATEGORICAL_COLS = [
    "merchant_psp",
    "psp_reason_code",
    "merchant_reason",
    "psp_card_brand",
    "psp_currency",
    "merchant_psp_reason",
]

ALL_CATEGORICAL_COLS = BASE_CATEGORICAL_COLS + INTERACTION_CATEGORICAL_COLS

PROVENANCE_FLAG_COLS = [
    "is_currency_other",
    "was_amount_usd_repaired",
    "was_amount_usd_fx_recovered",
    "is_fx_fallback_used",
    "is_amount_usd_unrecoverable",
    "is_merchant_missing",
    "is_reason_code_missing",
    "is_card_brand_missing",
    "is_currency_missing",
    "is_weekday_missing",
]


def _add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["merchant_psp"] = out["merchant_id"].astype(str) + "__" + out["psp"].astype(str)
    out["psp_reason_code"] = out["psp"].astype(str) + "__" + out["reason_code"].astype(str)
    out["merchant_reason"] = out["merchant_id"].astype(str) + "__" + out["reason_code"].astype(str)
    out["psp_card_brand"] = out["psp"].astype(str) + "__" + out["card_brand"].astype(str)
    out["psp_currency"] = out["psp"].astype(str) + "__" + out["currency"].astype(str)
    out["merchant_psp_reason"] = (
        out["merchant_id"].astype(str)
        + "__"
        + out["psp"].astype(str)
        + "__"
        + out["reason_code"].astype(str)
    )
    return out


def _fit_smoothed_mapping(
    keys: pd.Series, y: pd.Series, parent_preds: pd.Series, smoothing: float
) -> tuple[dict[str, float], pd.Series]:
    stats = pd.DataFrame(
        {"key": keys.astype(str), "y": y.astype(float), "parent": parent_preds.astype(float)}
    )
    agg = stats.groupby("key", sort=False).agg(
        n=("y", "size"),
        sum_y=("y", "sum"),
        parent_mean=("parent", "mean"),
    )
    smoothed = (agg["sum_y"] + smoothing * agg["parent_mean"]) / (agg["n"] + smoothing)
    mapping = {str(k): float(v) for k, v in smoothed.items()}
    in_sample = keys.astype(str).map(mapping).fillna(parent_preds).astype(np.float64)
    return mapping, in_sample


def _fit_hierarchical_te(
    df_inter: pd.DataFrame, y: pd.Series, smoothing: float
) -> dict[str, Any]:
    global_mean = float(y.mean())
    global_series = pd.Series(global_mean, index=df_inter.index, dtype=np.float64)

    psp_map, te_psp = _fit_smoothed_mapping(df_inter["psp"], y, global_series, smoothing)
    psp_reason_map, te_psp_reason = _fit_smoothed_mapping(
        df_inter["psp_reason_code"], y, te_psp, smoothing
    )
    psp_cur_map, _ = _fit_smoothed_mapping(
        df_inter["psp_currency"], y, te_psp, smoothing
    )
    psp_brand_map, _ = _fit_smoothed_mapping(
        df_inter["psp_card_brand"], y, te_psp, smoothing
    )
    merch_psp_map, _ = _fit_smoothed_mapping(
        df_inter["merchant_psp"], y, te_psp, smoothing
    )
    merch_psp_reason_map, _ = _fit_smoothed_mapping(
        df_inter["merchant_psp_reason"], y, te_psp_reason, smoothing
    )

    return {
        "global_mean": global_mean,
        "psp": psp_map,
        "psp_reason_code": psp_reason_map,
        "psp_currency": psp_cur_map,
        "psp_card_brand": psp_brand_map,
        "merchant_psp": merch_psp_map,
        "merchant_psp_reason": merch_psp_reason_map,
    }


def _apply_hierarchical_te(df_inter: pd.DataFrame, te_tables: dict[str, Any]) -> pd.DataFrame:
    global_mean = float(te_tables["global_mean"])
    te_psp = (
        df_inter["psp"].astype(str).map(te_tables["psp"]).fillna(global_mean).astype(np.float64)
    )
    te_psp_reason = (
        df_inter["psp_reason_code"]
        .astype(str)
        .map(te_tables["psp_reason_code"])
        .fillna(te_psp)
        .astype(np.float64)
    )
    te_psp_currency = (
        df_inter["psp_currency"]
        .astype(str)
        .map(te_tables["psp_currency"])
        .fillna(te_psp)
        .astype(np.float64)
    )
    te_psp_card_brand = (
        df_inter["psp_card_brand"]
        .astype(str)
        .map(te_tables["psp_card_brand"])
        .fillna(te_psp)
        .astype(np.float64)
    )
    te_merchant_psp = (
        df_inter["merchant_psp"]
        .astype(str)
        .map(te_tables["merchant_psp"])
        .fillna(te_psp)
        .astype(np.float64)
    )
    te_merchant_psp_reason = (
        df_inter["merchant_psp_reason"]
        .astype(str)
        .map(te_tables["merchant_psp_reason"])
        .fillna(te_psp_reason)
        .astype(np.float64)
    )

    return pd.DataFrame(
        {
            "te_psp": te_psp,
            "te_psp_reason": te_psp_reason,
            "te_psp_currency": te_psp_currency,
            "te_psp_card_brand": te_psp_card_brand,
            "te_merchant_psp": te_merchant_psp,
            "te_merchant_psp_reason": te_merchant_psp_reason,
        },
        index=df_inter.index,
    )


class FeatureEngineer:
    """Build economic, interaction, and train-fit statistical features."""

    def __init__(
        self,
        smoothing: float = 20.0,
        n_splits: int = 5,
        include_raw_week: bool = False,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.smoothing = float(smoothing)
        self.n_splits = int(n_splits)
        self.include_raw_week = bool(include_raw_week)
        self.random_state = int(random_state)

        self.amount_median_: float = 0.0
        self.weekday_mode_: float = 0.0
        self.psp_median_usd_: dict[str, float] = {}
        self.merchant_median_usd_: dict[str, float] = {}
        self.reason_median_usd_: dict[str, float] = {}
        self.merchant_counts_: dict[str, int] = {}
        self.merchant_paypal_share_: dict[str, float] = {}
        self.te_tables_: dict[str, Any] = {}
        self.cat_dtypes_: dict[str, pd.CategoricalDtype] = {}
        self.numeric_features_: list[str] = []
        self.categorical_features_: list[str] = list(ALL_CATEGORICAL_COLS)
        self.feature_names_: list[str] = []
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame, y_train: pd.Series) -> FeatureEngineer:
        """Learn group statistics and hierarchical target encodings from training data only."""
        y_aligned = pd.Series(np.asarray(y_train, dtype=np.float64), index=train_df.index)
        work = _add_interactions(train_df)

        valid_amt = work["amount_usd"].dropna()
        self.amount_median_ = float(valid_amt.median()) if not valid_amt.empty else 60.0

        valid_wd = work["dispute_weekday"].dropna()
        self.weekday_mode_ = float(valid_wd.mode().iloc[0]) if not valid_wd.empty else 1.0

        self.psp_median_usd_ = {
            str(k): float(v)
            for k, v in work.groupby("psp")["amount_usd"].median().dropna().items()
        }
        self.merchant_median_usd_ = {
            str(k): float(v)
            for k, v in work.groupby("merchant_id")["amount_usd"].median().dropna().items()
        }
        self.reason_median_usd_ = {
            str(k): float(v)
            for k, v in work.groupby("reason_code")["amount_usd"].median().dropna().items()
        }
        self.merchant_counts_ = {
            str(k): int(v) for k, v in work["merchant_id"].astype(str).value_counts().items()
        }
        is_pp = (work["payment_method"] == "paypal").astype(np.float64)
        self.merchant_paypal_share_ = {
            str(k): float(v)
            for k, v in is_pp.groupby(work["merchant_id"].astype(str)).mean().items()
        }

        self.te_tables_ = _fit_hierarchical_te(work, y_aligned, smoothing=self.smoothing)

        self.cat_dtypes_ = {}
        for col in ALL_CATEGORICAL_COLS:
            levels = sorted(work[col].astype(str).unique().tolist())
            if UNSEEN_CATEGORY not in levels:
                levels.append(UNSEEN_CATEGORY)
            self.cat_dtypes_[col] = pd.CategoricalDtype(categories=levels)

        self.is_fitted_ = True
        return self

    def _build_base_matrix(
        self, df_inter: pd.DataFrame, te_df: pd.DataFrame
    ) -> pd.DataFrame:
        amt_feat = df_inter["amount_usd"].fillna(self.amount_median_).astype(np.float64)
        amt_safe = np.maximum(amt_feat, 1.0)
        wd_feat = df_inter["dispute_weekday"].fillna(self.weekday_mode_).astype(np.float64)
        wd_angle = 2.0 * np.pi * wd_feat / 7.0

        psp_med = df_inter["psp"].astype(str).map(self.psp_median_usd_).fillna(self.amount_median_)
        merch_med = (
            df_inter["merchant_id"].astype(str).map(self.merchant_median_usd_).fillna(psp_med)
        )
        reason_med = (
            df_inter["reason_code"]
            .astype(str)
            .map(self.reason_median_usd_)
            .fillna(self.amount_median_)
        )
        merch_cnt = df_inter["merchant_id"].astype(str).map(self.merchant_counts_).fillna(0.0)
        row_is_pp = (df_inter["payment_method"] == "paypal").astype(np.float64)
        merch_pp_share = (
            df_inter["merchant_id"].astype(str).map(self.merchant_paypal_share_).fillna(row_is_pp)
        )

        num_data: dict[str, Any] = {
            "amount_usd_feat": amt_feat,
            "log1p_amount_usd": np.log1p(amt_feat),
            "breakeven_prob": np.clip(BREAKEVEN_AMOUNT_USD / amt_safe, 0.0, 1.0),
            "is_le_30": (amt_feat <= BREAKEVEN_AMOUNT_USD).astype(np.int8),
            "is_30_to_60": ((amt_feat > BREAKEVEN_AMOUNT_USD) & (amt_feat <= 60.0)).astype(
                np.int8
            ),
            "dispute_weekday_feat": wd_feat,
            "weekday_sin": np.sin(wd_angle),
            "weekday_cos": np.cos(wd_angle),
            "is_weekend": (wd_feat >= 5.0).astype(np.int8),
            "amount_to_merchant_med": amt_feat / np.maximum(merch_med, 1.0),
            "amount_to_reason_med": amt_feat / np.maximum(reason_med, 1.0),
            "merchant_train_count_log": np.log1p(merch_cnt),
            "merchant_paypal_share": merch_pp_share,
        }
        if self.include_raw_week:
            num_data[TIME_COL] = df_inter[TIME_COL].astype(np.float64)

        for flag in PROVENANCE_FLAG_COLS:
            num_data[flag] = (
                df_inter[flag].astype(np.int8)
                if flag in df_inter.columns
                else np.zeros(len(df_inter), dtype=np.int8)
            )

        num_df = pd.DataFrame(num_data, index=df_inter.index)
        num_df = pd.concat([num_df, te_df], axis=1)

        cat_data: dict[str, pd.Series] = {}
        for col in ALL_CATEGORICAL_COLS:
            dtype = self.cat_dtypes_[col]
            allowed = set(dtype.categories)
            vals = df_inter[col].astype(str)
            vals = vals.where(vals.isin(allowed), UNSEEN_CATEGORY)
            cat_data[col] = pd.Series(vals, index=df_inter.index).astype(dtype)
        cat_df = pd.DataFrame(cat_data, index=df_inter.index)

        self.numeric_features_ = list(num_df.columns)
        self.categorical_features_ = list(cat_df.columns)
        out = pd.concat([num_df, cat_df], axis=1)
        self.feature_names_ = list(out.columns)
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any split using statistics fit on train."""
        if not self.is_fitted_:
            raise RuntimeError("FeatureEngineer must be fitted before calling transform.")
        work = _add_interactions(df)
        te_df = _apply_hierarchical_te(work, self.te_tables_)
        return self._build_base_matrix(work, te_df)

    def fit_transform(self, train_df: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
        """Fit on train_df and return out-of-fold encoded training features."""
        self.fit(train_df, y_train)
        y_aligned = pd.Series(np.asarray(y_train, dtype=np.float64), index=train_df.index)
        work = _add_interactions(train_df)

        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        oof_chunks: list[pd.DataFrame] = []
        for tr_pos, val_pos in skf.split(work, y_aligned.astype(np.int64)):
            fold_tr = work.iloc[tr_pos]
            fold_y = y_aligned.iloc[tr_pos]
            fold_val = work.iloc[val_pos]
            fold_tables = _fit_hierarchical_te(fold_tr, fold_y, smoothing=self.smoothing)
            oof_chunks.append(_apply_hierarchical_te(fold_val, fold_tables))

        oof_te = pd.concat(oof_chunks, axis=0).reindex(work.index)
        return self._build_base_matrix(work, oof_te)
