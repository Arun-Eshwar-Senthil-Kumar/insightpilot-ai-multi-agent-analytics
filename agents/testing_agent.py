"""
agents/testing_agent.py
────────────────────────
Evaluates all candidate regression models (LinearRegression,
RandomForestRegressor, GradientBoostingRegressor) on a chronological
hold-out split of the engineered monthly feature table.

Reports MAE, RMSE, R², and MAPE for every candidate, plus a plain-English
summary for the best-performing model.

Backward compatibility:
  - All keys previously returned by this agent are still returned, now
    populated from the best model's metrics (instead of the old bare
    LinearRegression-on-month-number metrics).
  - New keys are added alongside the old ones.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np

from config.settings import DATABASE_PATH, SALES_TABLE, MIN_MONTHS_FOR_ML, TRAIN_TEST_SPLIT_RATIO
from utils.database_utils import check_database_exists, run_query
from utils.formatting import format_currency
from agents.training_agent import (
    build_monthly_feature_table,
    chronological_split,
    _candidate_models,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def _load_raw_sales():
    """Pull the full raw sales table for feature engineering (mirrors training_agent)."""
    query = f"SELECT * FROM {SALES_TABLE}"
    return run_query(DATABASE_PATH, query)


def _safe_mape(y_true, y_pred) -> float:
    """
    Mean Absolute Percentage Error, guarded against zero/near-zero actuals
    (which would otherwise produce inf/nan). Rows with y_true == 0 are
    excluded from the MAPE calculation; if no valid rows remain, returns None.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return None
    pct_errors = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    return float(np.mean(pct_errors) * 100)


class TestingAgent:
    """Evaluates every candidate model on a chronological test split and
    reports the best one (lowest RMSE) using the original metric keys,
    while exposing a full comparison table for all models."""

    def run(self) -> dict:
        """
        Returns
        -------
        {
            # ── original keys (kept for backward compatibility, now reflect
            #    the BEST model rather than a fixed LinearRegression) ──
            "mae":                float,
            "rmse":               float,
            "r2_score":           float,
            "test_rows":          int,
            "train_rows":         int,
            "evaluation_summary": str,
            "warning":            str | None,
            # ── new keys ──
            "best_model_name":        str,
            "model_comparison_table": list[dict],
            "mape":                   float | None,
        }
        """
        result = {
            "mae":                0.0,
            "rmse":               0.0,
            "r2_score":           0.0,
            "test_rows":          0,
            "train_rows":         0,
            "evaluation_summary": "",
            "warning":            None,
            "best_model_name":        None,
            "model_comparison_table": [],
            "mape":                   None,
        }

        if not check_database_exists(DATABASE_PATH):
            result["warning"] = "Database not found. Run: python create_database.py"
            return result

        try:
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

            raw_df = _load_raw_sales()
            monthly_df = build_monthly_feature_table(raw_df)

            if monthly_df.empty:
                result["warning"] = "No monthly data available for evaluation."
                return result

            n = len(monthly_df)

            if n < MIN_MONTHS_FOR_ML:
                result["warning"] = (
                    f"Need at least {MIN_MONTHS_FOR_ML} months to evaluate; "
                    f"only {n} available."
                )
                return result

            small_data_warning = None
            if n < 12:
                small_data_warning = (
                    f"Only {n} months of data. Metrics may not be reliable. "
                    "Accuracy improves with 18+ months of data."
                )

            X = monthly_df[FEATURE_COLUMNS].values
            y = monthly_df[TARGET_COLUMN].values

            # Chronological train/test split — identical logic to training_agent
            split = chronological_split(n, TRAIN_TEST_SPLIT_RATIO, MIN_MONTHS_FOR_ML)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            if len(X_test) == 0:
                result["warning"] = (
                    "Not enough months for a test split. "
                    f"Need at least {MIN_MONTHS_FOR_ML + 2} months total."
                )
                return result

            comparison_rows = []
            best_name, best_metrics = None, None
            best_rmse = float("inf")

            for name, model in _candidate_models().items():
                try:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                    mae  = mean_absolute_error(y_test, y_pred)
                    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
                    r2   = r2_score(y_test, y_pred) if len(y_test) > 1 else float("nan")
                    mape = _safe_mape(y_test, y_pred)

                    row = {
                        "model": name,
                        "mae":  round(mae, 2),
                        "rmse": round(rmse, 2),
                        "r2_score": round(r2, 4) if r2 == r2 else None,  # NaN check
                        "mape": round(mape, 2) if mape is not None else None,
                    }
                    comparison_rows.append(row)

                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_name = name
                        best_metrics = row

                except Exception as model_exc:
                    comparison_rows.append({"model": name, "error": str(model_exc)})

            if best_metrics is None:
                result["warning"] = "All candidate models failed during evaluation."
                return result

            result["mae"]      = best_metrics["mae"]
            result["rmse"]     = best_metrics["rmse"]
            result["r2_score"] = best_metrics["r2_score"] if best_metrics["r2_score"] is not None else 0.0
            result["mape"]     = best_metrics["mape"]
            result["test_rows"]  = len(X_test)
            result["train_rows"] = len(X_train)
            result["best_model_name"] = best_name
            result["model_comparison_table"] = comparison_rows
            result["warning"] = small_data_warning

            r2_for_summary = result["r2_score"]
            quality = (
                "Excellent"  if r2_for_summary >= 0.85 else
                "Good"       if r2_for_summary >= 0.65 else
                "Moderate"   if r2_for_summary >= 0.40 else
                "Poor"
            )
            mape_text = (
                f" MAPE = {best_metrics['mape']:.1f}%."
                if best_metrics["mape"] is not None else ""
            )
            summary = (
                f"Best model: {best_name}. Model quality: {quality}. "
                f"On average, monthly revenue predictions are off by "
                f"{format_currency(best_metrics['mae'])} (MAE)."
                f"{mape_text} "
                f"R² = {r2_for_summary:.4f} means the model explains "
                f"{max(0, r2_for_summary) * 100:.1f}% of revenue variance. "
                f"Tested on {len(X_test)} month(s) of hold-out data."
            )
            result["evaluation_summary"] = summary

        except ImportError:
            result["warning"] = "scikit-learn not installed. Run: pip install scikit-learn"
        except Exception as exc:
            result["warning"] = str(exc)

        return result
