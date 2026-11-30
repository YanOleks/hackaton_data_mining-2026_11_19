"""Model training, expanding CV tuning, probability calibration, and SHAP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import BREAKEVEN_AMOUNT_USD, FIGHT_COST, RANDOM_STATE, RECOVERY_RATE, TIME_COL
from src.features import ALL_CATEGORICAL_COLS, BASE_CATEGORICAL_COLS, FeatureEngineer
from src.metrics import evaluate_policy, evaluate_probabilities

EXPANDING_TRAIN_FOLDS: tuple[tuple[str, int, int, int, int], ...] = (
    ("weeks_0_11_to_12_13", 0, 11, 12, 13),
    ("weeks_0_13_to_14_15", 0, 13, 14, 15),
    ("weeks_0_15_to_16_17", 0, 15, 16, 17),
)


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _theoretical_ev_decisions(probs: np.ndarray, amount_usd: np.ndarray) -> np.ndarray:
    amt = np.asarray(amount_usd, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    valid = ~np.isnan(amt)
    dec = np.zeros(len(amt), dtype=np.int64)
    dec[valid] = (
        (amt[valid] > BREAKEVEN_AMOUNT_USD)
        & (p[valid] * RECOVERY_RATE * amt[valid] > FIGHT_COST)
    ).astype(np.int64)
    return dec


class CatBoostSklearnWrapper:
    """Scikit-learn compatible wrapper for CatBoost with fast base categoricals."""

    def __init__(
        self,
        categorical_cols: list[str] | None = None,
        iterations: int = 350,
        learning_rate: float = 0.03,
        depth: int = 5,
        l2_leaf_reg: float = 5.0,
        one_hot_max_size: int = 30,
        max_ctr_complexity: int = 2,
        random_seed: int = RANDOM_STATE,
    ) -> None:
        self.categorical_cols = (
            list(categorical_cols)
            if categorical_cols is not None
            else list(ALL_CATEGORICAL_COLS)
        )
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.one_hot_max_size = one_hot_max_size
        self.max_ctr_complexity = max_ctr_complexity
        self.random_seed = random_seed
        self.model_: CatBoostClassifier | None = None
        self.active_cat_cols_: list[str] = []
        self.selected_cols_: list[str] = []

    def _prepare_df(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.selected_cols_].copy()
        for col in self.active_cat_cols_:
            out[col] = out[col].astype(str)
        return out

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> CatBoostSklearnWrapper:
        base_set = set(BASE_CATEGORICAL_COLS)
        drop_interactions = [c for c in self.categorical_cols if c not in base_set]
        self.selected_cols_ = [c for c in X.columns if c not in drop_interactions]
        self.active_cat_cols_ = [c for c in BASE_CATEGORICAL_COLS if c in self.selected_cols_]
        X_cb = self._prepare_df(X)
        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            one_hot_max_size=self.one_hot_max_size,
            max_ctr_complexity=self.max_ctr_complexity,
            boosting_type="Ordered",
            thread_count=-1,
            loss_function="Logloss",
            random_seed=self.random_seed,
            verbose=0,
            allow_writing_files=False,
        )
        self.model_.fit(X_cb, np.asarray(y, dtype=np.int64), cat_features=self.active_cat_cols_)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("CatBoostSklearnWrapper must be fitted before predict_proba.")
        return self.model_.predict_proba(self._prepare_df(X))


class IdentityCalibrator:
    """Pass-through probability calibrator."""

    def fit(self, probs: np.ndarray, y: np.ndarray) -> IdentityCalibrator:
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return _clip_probs(probs)


class PlattCalibrator:
    """Logistic (Platt) probability calibration in logit space."""

    def __init__(self) -> None:
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        x_logit = logit(_clip_probs(probs)).reshape(-1, 1)
        self.lr_.fit(x_logit, np.asarray(y, dtype=np.int64))
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        x_logit = logit(_clip_probs(probs)).reshape(-1, 1)
        return _clip_probs(self.lr_.predict_proba(x_logit)[:, 1])


class TemperatureCalibrator:
    """Single-parameter temperature scaling minimizing validation NLL."""

    def __init__(self) -> None:
        self.temperature_: float = 1.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> TemperatureCalibrator:
        z = logit(_clip_probs(probs))
        y_arr = np.asarray(y, dtype=np.float64)

        def _nll(temp: float) -> float:
            p = _clip_probs(expit(z / temp))
            return -float(np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p)))

        res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature_ = float(res.x)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        z = logit(_clip_probs(probs))
        return _clip_probs(expit(z / self.temperature_))


class IsotonicCalibrator:
    """Monotonic non-parametric isotonic regression calibrator."""

    def __init__(self) -> None:
        self.iso_ = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")

    def fit(self, probs: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        self.iso_.fit(_clip_probs(probs), np.asarray(y, dtype=np.float64))
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return _clip_probs(self.iso_.predict(_clip_probs(probs)))


def build_models(
    random_state: int = RANDOM_STATE,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    params_override: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Instantiate baseline and GBDT candidate models."""
    overrides = params_override or {}
    num_selector = (
        numeric_cols if numeric_cols is not None else make_column_selector(dtype_include=np.number)
    )
    cat_selector = (
        categorical_cols
        if categorical_cols is not None
        else make_column_selector(dtype_include=["category", "object", "string"])
    )

    lr_params = {"C": 0.2}
    lr_params.update(overrides.get("LogisticRegression", {}))
    logreg = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    transformers=[
                        ("num", StandardScaler(), num_selector),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_selector),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000, random_state=random_state, **lr_params
                ),
            ),
        ]
    )

    lgb_params: dict[str, Any] = {
        "n_estimators": 200,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 3.0,
    }
    lgb_params.update(overrides.get("LightGBM", {}))
    lightgbm_clf = lgb.LGBMClassifier(
        objective="binary", random_state=random_state, verbosity=-1, **lgb_params
    )

    cb_params: dict[str, Any] = {
        "iterations": 350,
        "learning_rate": 0.03,
        "depth": 5,
        "l2_leaf_reg": 5.0,
    }
    cb_params.update(overrides.get("CatBoost", {}))
    catboost_clf = CatBoostSklearnWrapper(
        categorical_cols=categorical_cols, random_seed=random_state, **cb_params
    )

    xgb_params: dict[str, Any] = {
        "n_estimators": 200,
        "learning_rate": 0.03,
        "max_depth": 4,
        "min_child_weight": 15,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
    }
    xgb_params.update(overrides.get("XGBoost", {}))
    xgboost_clf = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        enable_categorical=True,
        tree_method="hist",
        random_state=random_state,
        **xgb_params,
    )

    return {
        "LogisticRegression": logreg,
        "LightGBM": lightgbm_clf,
        "CatBoost": catboost_clf,
        "XGBoost": xgboost_clf,
    }


def get_expanding_train_folds(
    train_df: pd.DataFrame,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Return 3 expanding-window temporal folds strictly inside train (weeks 0..17)."""
    folds: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for name, tr_s, tr_e, va_s, va_e in EXPANDING_TRAIN_FOLDS:
        f_tr = train_df.loc[train_df[TIME_COL].between(tr_s, tr_e)].reset_index(drop=True)
        f_va = train_df.loc[train_df[TIME_COL].between(va_s, va_e)].reset_index(drop=True)
        folds.append((name, f_tr, f_va))
    return folds


def tune_models_expanding_cv(
    train_df: pd.DataFrame,
    smoothing: float = 20.0,
    include_raw_week: bool = False,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Select per-family hyperparameters using 3-fold expanding temporal CV inside train."""
    folds = get_expanding_train_folds(train_df)
    prepared_folds = []
    for fold_name, f_tr, f_va in folds:
        fe = FeatureEngineer(
            smoothing=smoothing, include_raw_week=include_raw_week, random_state=random_state
        )
        X_tr = fe.fit_transform(f_tr, f_tr["won"])
        X_va = fe.transform(f_va)
        prepared_folds.append(
            (
                fold_name,
                X_tr,
                f_tr["won"].to_numpy(),
                X_va,
                f_va["won"].to_numpy(),
                fe.numeric_features_,
                fe.categorical_features_,
            )
        )

    candidate_grid: dict[str, list[dict[str, Any]]] = {
        "LogisticRegression": [
            {"C": 0.05},
            {"C": 0.2},
            {"C": 1.0},
            {"C": 5.0},
        ],
        "LightGBM": [
            {"n_estimators": 150, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 30, "reg_lambda": 3.0},
            {"n_estimators": 200, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 40, "reg_lambda": 5.0},
            {"n_estimators": 250, "learning_rate": 0.025, "num_leaves": 23, "max_depth": 5, "min_child_samples": 30, "reg_lambda": 3.0},
            {"n_estimators": 150, "learning_rate": 0.04, "num_leaves": 7, "max_depth": 3, "min_child_samples": 30, "reg_lambda": 2.0},
        ],
        "CatBoost": [
            {"iterations": 250, "learning_rate": 0.04, "depth": 4, "l2_leaf_reg": 5.0},
            {"iterations": 350, "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 5.0},
            {"iterations": 400, "learning_rate": 0.03, "depth": 4, "l2_leaf_reg": 8.0},
            {"iterations": 250, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 5.0},
        ],
        "XGBoost": [
            {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 10, "reg_lambda": 3.0},
            {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 15, "reg_lambda": 5.0},
            {"n_estimators": 250, "learning_rate": 0.025, "max_depth": 4, "min_child_weight": 20, "reg_lambda": 5.0},
            {"n_estimators": 180, "learning_rate": 0.04, "max_depth": 5, "min_child_weight": 15, "reg_lambda": 5.0},
        ],
    }

    records: list[dict[str, Any]] = []
    best_params: dict[str, dict[str, Any]] = {}

    for model_name, configs in candidate_grid.items():
        best_score: tuple[float, float] | None = None
        best_cfg: dict[str, Any] = configs[0]
        for cfg in configs:
            fold_metrics = []
            for _, X_tr, y_tr, X_va, y_va, num_cols, cat_cols in prepared_folds:
                est = build_models(
                    random_state=random_state,
                    numeric_cols=num_cols,
                    categorical_cols=cat_cols,
                    params_override={model_name: cfg},
                )[model_name]
                est.fit(X_tr, y_tr)
                probs = est.predict_proba(X_va)[:, 1]
                fold_metrics.append(evaluate_probabilities(y_va, probs))

            mean_m = {
                k: float(np.mean([m[k] for m in fold_metrics]))
                for k in fold_metrics[0]
            }
            records.append(
                {
                    "model": model_name,
                    "params": str(cfg),
                    "cv_roc_auc": mean_m["roc_auc"],
                    "cv_pr_auc": mean_m["pr_auc"],
                    "cv_log_loss": mean_m["log_loss"],
                    "cv_brier_score": mean_m["brier_score"],
                    "cv_ece": mean_m["ece"],
                }
            )
            score_key = (mean_m["log_loss"], mean_m["brier_score"])
            if best_score is None or score_key < best_score:
                best_score = score_key
                best_cfg = cfg
        best_params[model_name] = dict(best_cfg)

    cv_df = (
        pd.DataFrame(records)
        .sort_values(["model", "cv_log_loss", "cv_brier_score"])
        .reset_index(drop=True)
    )
    return best_params, cv_df


def _make_calibrator(method: str) -> Any:
    key = method.strip().lower()
    if key in {"raw", "identity"}:
        return IdentityCalibrator()
    if key in {"platt", "sigmoid"}:
        return PlattCalibrator()
    if key in {"temperature", "temp"}:
        return TemperatureCalibrator()
    if key == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"Unsupported calibration method: {method}")


def calibrate_probabilities(
    y_val: np.ndarray,
    raw_probs_val: np.ndarray,
    method: str = "sigmoid",
) -> tuple[Any, np.ndarray]:
    """Fit probability calibrator on validation probabilities."""
    cal = _make_calibrator(method)
    cal.fit(raw_probs_val, y_val)
    return cal, cal.predict(raw_probs_val)


def evaluate_calibrators_oof_on_val(
    y_val: np.ndarray,
    raw_probs_val: np.ndarray,
    amount_usd_val: np.ndarray,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Honestly compare calibrators via Stratified OOF CV inside val."""
    y_arr = np.asarray(y_val, dtype=np.int64)
    p_arr = _clip_probs(raw_probs_val)
    amt_arr = np.asarray(amount_usd_val, dtype=np.float64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    methods = ("raw", "platt", "temperature", "isotonic")
    oof_probs: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for method in methods:
        oof = np.empty_like(p_arr, dtype=np.float64)
        for tr_idx, va_idx in skf.split(p_arr.reshape(-1, 1), y_arr):
            cal, _ = calibrate_probabilities(y_arr[tr_idx], p_arr[tr_idx], method=method)
            oof[va_idx] = cal.predict(p_arr[va_idx])
        oof_probs[method] = oof
        prob_m = evaluate_probabilities(y_arr, oof)
        ev_dec = _theoretical_ev_decisions(oof, amt_arr)
        pol_m = evaluate_policy(y_arr, amt_arr, ev_dec)
        rows.append(
            {
                "calibrator": method,
                "oof_roc_auc": prob_m["roc_auc"],
                "oof_pr_auc": prob_m["pr_auc"],
                "oof_log_loss": prob_m["log_loss"],
                "oof_brier_score": prob_m["brier_score"],
                "oof_ece": prob_m["ece"],
                "oof_theoretical_ev_score": pol_m["net_score"],
                "oof_fight_rate_pct": pol_m["fight_rate_pct"],
            }
        )

    cal_df = pd.DataFrame(rows).sort_values(["oof_log_loss", "oof_brier_score"]).reset_index(
        drop=True
    )
    return cal_df, oof_probs


@dataclass
class ModelEvaluationBundle:
    """Container holding fitted models, validation probabilities, and summaries."""

    summary_df: pd.DataFrame
    calibrator_audit_df: pd.DataFrame
    fitted_models: dict[str, Any]
    feature_engineer: FeatureEngineer
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    val_raw_probs: dict[str, np.ndarray]
    val_oof_cal_probs: dict[str, dict[str, np.ndarray]]


def evaluate_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    smoothing: float = 20.0,
    include_raw_week: bool = False,
    params_override: dict[str, dict[str, Any]] | None = None,
    random_state: int = RANDOM_STATE,
    return_bundle: bool = False,
) -> pd.DataFrame | ModelEvaluationBundle:
    """Train candidate models on train, calibrate honestly on val via OOF CV, and evaluate."""
    fe = FeatureEngineer(
        smoothing=smoothing, include_raw_week=include_raw_week, random_state=random_state
    )
    y_train = train_df["won"].to_numpy(dtype=np.int64)
    y_val = val_df["won"].to_numpy(dtype=np.int64)
    amt_val = val_df["amount_usd"].to_numpy(dtype=np.float64)

    X_train = fe.fit_transform(train_df, train_df["won"])
    X_val = fe.transform(val_df)

    models = build_models(
        random_state=random_state,
        numeric_cols=fe.numeric_features_,
        categorical_cols=fe.categorical_features_,
        params_override=params_override,
    )

    fitted_models: dict[str, Any] = {}
    val_raw_probs: dict[str, np.ndarray] = {}
    val_oof_cal_probs: dict[str, dict[str, np.ndarray]] = {}
    summary_rows: list[dict[str, Any]] = []
    cal_audit_frames: list[pd.DataFrame] = []

    for model_name, est in models.items():
        est.fit(X_train, y_train)
        fitted_models[model_name] = est
        raw_p = _clip_probs(est.predict_proba(X_val)[:, 1])
        val_raw_probs[model_name] = raw_p

        raw_m = evaluate_probabilities(y_val, raw_p)
        raw_ev = evaluate_policy(y_val, amt_val, _theoretical_ev_decisions(raw_p, amt_val))

        cal_df, oof_dict = evaluate_calibrators_oof_on_val(
            y_val, raw_p, amt_val, n_splits=5, random_state=random_state
        )
        cal_df.insert(0, "model", model_name)
        cal_audit_frames.append(cal_df)
        val_oof_cal_probs[model_name] = oof_dict

        best_cal_row = cal_df.iloc[0]
        summary_rows.append(
            {
                "model": model_name,
                "raw_roc_auc": raw_m["roc_auc"],
                "raw_pr_auc": raw_m["pr_auc"],
                "raw_log_loss": raw_m["log_loss"],
                "raw_brier": raw_m["brier_score"],
                "raw_ece": raw_m["ece"],
                "raw_ev_score": raw_ev["net_score"],
                "best_calibrator": str(best_cal_row["calibrator"]),
                "cal_roc_auc": float(best_cal_row["oof_roc_auc"]),
                "cal_log_loss": float(best_cal_row["oof_log_loss"]),
                "cal_brier": float(best_cal_row["oof_brier_score"]),
                "cal_ece": float(best_cal_row["oof_ece"]),
                "cal_ev_score": float(best_cal_row["oof_theoretical_ev_score"]),
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["cal_log_loss", "cal_brier"])
        .reset_index(drop=True)
    )
    calibrator_audit_df = pd.concat(cal_audit_frames, ignore_index=True)

    if not return_bundle:
        return summary_df

    return ModelEvaluationBundle(
        summary_df=summary_df,
        calibrator_audit_df=calibrator_audit_df,
        fitted_models=fitted_models,
        feature_engineer=fe,
        X_train=X_train,
        X_val=X_val,
        val_raw_probs=val_raw_probs,
        val_oof_cal_probs=val_oof_cal_probs,
    )


def compute_shap_values(
    model_name: str,
    fitted_model: Any,
    X_sample: pd.DataFrame,
    X_background: pd.DataFrame | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute positive-class 2D SHAP values and mean(|SHAP|) ranking table."""
    feature_names = list(X_sample.columns)
    if model_name == "CatBoost":
        raw_model = fitted_model.model_
        X_eval = fitted_model._prepare_df(X_sample)
        feature_names = list(X_eval.columns)
        explainer = shap.TreeExplainer(raw_model)
        sv = explainer.shap_values(X_eval)
    elif model_name in {"LightGBM", "XGBoost"}:
        explainer = shap.TreeExplainer(fitted_model)
        sv = explainer.shap_values(X_sample)
    elif model_name == "LogisticRegression":
        prep = fitted_model.named_steps["prep"]
        clf = fitted_model.named_steps["clf"]
        bg = prep.transform(X_background if X_background is not None else X_sample)
        ev = prep.transform(X_sample)
        explainer = shap.LinearExplainer(clf, bg)
        sv = explainer.shap_values(ev)
        feat_names = list(prep.get_feature_names_out())
        sv_arr = np.asarray(sv, dtype=np.float64)
        imp_df = pd.DataFrame(
            {"feature": feat_names, "mean_abs_shap": np.abs(sv_arr).mean(axis=0)}
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return sv_arr, imp_df
    else:
        raise ValueError(f"Unsupported model_name for SHAP: {model_name}")

    if isinstance(sv, list):
        sv_arr = np.asarray(sv[1] if len(sv) > 1 else sv[0], dtype=np.float64)
    else:
        sv_arr = np.asarray(sv, dtype=np.float64)
        if sv_arr.ndim == 3:
            sv_arr = sv_arr[:, :, 1]

    imp_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": np.abs(sv_arr).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return sv_arr, imp_df
