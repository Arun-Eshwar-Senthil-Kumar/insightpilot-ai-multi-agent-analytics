"""
agents/prediction_agent.py
───────────────────────────
Loads the saved best-performing model (and its feature column list) and
predicts next month's revenue using the engineered monthly feature set,
instead of a bare month-index Linear Regression.

The next month's feature row is built by carrying forward the most recent
known month's shape (order volume, category mix, etc.) while advancing the
calendar fields (month_number, calendar_month, year) correctly — including
December → January rollover.

Backward compatibility:
  - All keys previously returned by this agent are still returned.
  - New keys are added alongside the old ones.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config.settings import DATABASE_PATH, SALES_TABLE, MODEL_PATH
from utils.database_utils import check_database_exists, run_query
from utils.formatting import format_currency
from agents.training_agent import build_monthly_feature_table, FEATURE_COLUMNS, TARGET_COLUMN


def _load_raw_sales():
    """Pull the full raw sales table for feature engineering (mirrors training_agent)."""
    query = f"SELECT * FROM {SALES_TABLE}"
    return run_query(DATABASE_PATH, query)


def _build_next_month_features(monthly_df) -> np.ndarray:
    """
    Build the feature row for the next, not-yet-observed month by carrying
    forward the most recent known month's operational shape (orders,
    quantity, category mix, unique products/countries) while advancing the
    calendar fields correctly.

    Returns a (1, n_features) array in FEATURE_COLUMNS order.
    """
    last_row = monthly_df.iloc[-1]

    next_month_number = int(last_row["month_number"]) + 1

    # Calendar rollover: December (12) -> January (1) of next year
    last_calendar_month = int(last_row["calendar_month"])
    last_year = int(last_row["year"])
    if last_calendar_month == 12:
        next_calendar_month = 1
        next_year = last_year + 1
    else:
        next_calendar_month = last_calendar_month + 1
        next_year = last_year

    feature_row = {
        "month_number":   next_month_number,
        "calendar_month": next_calendar_month,
        "year":           next_year,
        # Carry forward the latest month's operational shape as the best
        # available estimate for the next month (demo-level assumption,
        # documented in the returned warning).
        "total_orders":         last_row["total_orders"],
        "total_quantity":       last_row["total_quantity"],
        "average_order_value":  last_row["average_order_value"],
        "unique_products":      last_row["unique_products"],
        "unique_countries":     last_row["unique_countries"],
        "electronics_revenue":  last_row["electronics_revenue"],
        "clothing_revenue":     last_row["clothing_revenue"],
        "food_revenue":         last_row["food_revenue"],
        "home_revenue":         last_row["home_revenue"],
        "sports_revenue":       last_row["sports_revenue"],
        "beauty_revenue":       last_row["beauty_revenue"],
    }

    ordered = [feature_row[col] for col in FEATURE_COLUMNS]
    return np.array([ordered], dtype=float)


class PredictionAgent:
    """Forecasts next-month revenue using the saved best model + engineered features."""

    def run(self) -> dict:
        """
        Returns
        -------
        {
            # ── original keys (kept for backward compatibility) ──
            "next_month_number":    int,
            "predicted_revenue":    float,
            "latest_month_revenue": float,
            "trend_direction":      str,   # "upward" | "downward" | "stable"
            "prediction_label":     str,
            "warning":              str | None,
            # ── new keys ──
            "best_model_name": str,
            "features_used":   list[str],
        }
        """
        result = {
            "next_month_number":    0,
            "predicted_revenue":    0.0,
            "latest_month_revenue": 0.0,
            "trend_direction":      "unknown",
            "prediction_label":     "",
            "warning":              None,
            "best_model_name": None,
            "features_used":   FEATURE_COLUMNS,
        }

        if not check_database_exists(DATABASE_PATH):
            result["warning"] = "Database not found. Run: python create_database.py"
            return result

        try:
            import joblib

            # ── Load or (re-)train the model ────────────────────────────────
            saved = None
            if os.path.exists(MODEL_PATH):
                try:
                    saved = joblib.load(MODEL_PATH)
                    # Guard against an old-format model file (pre-upgrade),
                    # which only contains {"model", "n_months"} and no
                    # "feature_columns" — in that case, retrain to upgrade it.
                    if "feature_columns" not in saved:
                        saved = None
                except Exception:
                    saved = None

            if saved is None:
                from agents.training_agent import TrainingAgent
                train_res = TrainingAgent().run()
                if train_res.get("training_status") != "success":
                    result["warning"] = (
                        "Model not found and training failed: "
                        + (train_res.get("warning") or "unknown error")
                    )
                    return result
                saved = joblib.load(MODEL_PATH)

            model            = saved["model"]
            model_name       = saved.get("model_name", "Unknown")
            feature_columns  = saved.get("feature_columns", FEATURE_COLUMNS)

            # ── Rebuild the monthly feature table from current data ────────
            raw_df = _load_raw_sales()
            monthly_df = build_monthly_feature_table(raw_df)

            if monthly_df.empty:
                result["warning"] = "No monthly data available for prediction."
                return result

            latest_rev = float(monthly_df[TARGET_COLUMN].iloc[-1])

            next_features = _build_next_month_features(monthly_df)

            # Align feature order with whatever the saved model expects,
            # in case feature_columns ever changes between versions.
            if list(feature_columns) != FEATURE_COLUMNS:
                col_index = {col: i for i, col in enumerate(FEATURE_COLUMNS)}
                reordered = [next_features[0][col_index[c]] for c in feature_columns]
                next_features = np.array([reordered], dtype=float)

            predicted_rev = float(model.predict(next_features)[0])
            next_month_num = int(monthly_df["month_number"].iloc[-1]) + 1

            # ── Trend logic (unchanged from original) ───────────────────────
            diff_pct = (
                ((predicted_rev - latest_rev) / abs(latest_rev)) * 100
                if latest_rev != 0 else 0
            )
            if diff_pct > 5:
                trend = "upward"
                trend_emoji = "📈"
            elif diff_pct < -5:
                trend = "downward"
                trend_emoji = "📉"
            else:
                trend = "stable"
                trend_emoji = "➡️"

            label = (
                f"{trend_emoji} Predicted next-month revenue: "
                f"{format_currency(predicted_rev)} "
                f"({'+' if diff_pct >= 0 else ''}{diff_pct:.1f}% vs latest month) "
                f"— model: {model_name}"
            )

            n_months = len(monthly_df)
            small_data_note = (
                "⚠️  This is a demo-level forecast: the dataset has only "
                f"{n_months} month(s) of history and next month's order "
                "volume / category mix is assumed to carry forward from the "
                "latest month. Accuracy improves with more historical data "
                "and a larger feature set."
            )

            result.update({
                "next_month_number":    next_month_num,
                "predicted_revenue":    round(predicted_rev, 2),
                "latest_month_revenue": round(latest_rev, 2),
                "trend_direction":      trend,
                "prediction_label":     label,
                "best_model_name":      model_name,
                "warning":              small_data_note,
            })

        except ImportError as exc:
            result["warning"] = f"Missing dependency: {exc}. Run: pip install scikit-learn joblib"
        except Exception as exc:
            result["warning"] = str(exc)

        return result
