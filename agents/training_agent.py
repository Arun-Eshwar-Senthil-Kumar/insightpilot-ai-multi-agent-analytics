"""
agents/training_agent.py
─────────────────────────
Trains and compares multiple regression models (LinearRegression,
RandomForestRegressor, GradientBoostingRegressor) to predict monthly
revenue, using engineered monthly features instead of a bare month index.

The best model (lowest RMSE on a chronological hold-out split) is
persisted to disk together with the exact feature column list, so that
TestingAgent and PredictionAgent can reuse the same feature pipeline.

Backward compatibility:
  - All keys previously returned by this agent are still returned.
  - New keys are added alongside the old ones (never removed).
  - app.py / coordinator_agent.py / report_agent.py all read these keys
    via dict.get(key, default), so nothing breaks if a key is unused.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import pandas as pd
import joblib

from config.settings import DATABASE_PATH, SALES_TABLE, MODEL_PATH, MIN_MONTHS_FOR_ML
from utils.database_utils import check_database_exists, run_query


# ─────────────────────────────────────────────────────────────────────────────
# Shared feature engineering (also imported by testing_agent / prediction_agent)
# ─────────────────────────────────────────────────────────────────────────────

# Canonical category list — used to build fixed revenue columns even if a
# category is missing from a given month (it simply becomes 0 for that month).
CATEGORY_COLUMNS = {
    "Electronics": "electronics_revenue",
    "Clothing":    "clothing_revenue",
    "Food":        "food_revenue",
    "Home":        "home_revenue",
    "Sports":      "sports_revenue",
    "Beauty":      "beauty_revenue",
}

# Final feature column order used by every model. Kept as a module-level
# constant so training / testing / prediction all agree on the same order.
FEATURE_COLUMNS = [
    "month_number",
    "calendar_month",
    "year",
    "total_orders",
    "total_quantity",
    "average_order_value",
    "unique_products",
    "unique_countries",
    "electronics_revenue",
    "clothing_revenue",
    "food_revenue",
    "home_revenue",
    "sports_revenue",
    "beauty_revenue",
]

TARGET_COLUMN = "total_revenue"


def _load_raw_sales() -> pd.DataFrame:
    """Pull the full raw sales table (all columns) for feature engineering."""
    query = f"SELECT * FROM {SALES_TABLE}"
    return run_query(DATABASE_PATH, query)


def build_monthly_feature_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw order-level sales rows into a monthly feature table.

    Safe against:
      - empty input dataframe
      - missing 'category' values
      - missing columns (quantity, unit_price, country, product)
      - months where one or more categories have zero revenue

    Returns
    -------
    DataFrame sorted chronologically with one row per calendar month and
    columns = ['month'] + FEATURE_COLUMNS + [TARGET_COLUMN].
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["month"] + FEATURE_COLUMNS + [TARGET_COLUMN])

    df = raw_df.copy()

    # ── Defensive column handling ───────────────────────────────────────────
    if "date" not in df.columns or "revenue" not in df.columns:
        return pd.DataFrame(columns=["month"] + FEATURE_COLUMNS + [TARGET_COLUMN])

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    if df.empty:
        return pd.DataFrame(columns=["month"] + FEATURE_COLUMNS + [TARGET_COLUMN])

    df["revenue"]  = pd.to_numeric(df.get("revenue"), errors="coerce").fillna(0.0)
    df["quantity"] = pd.to_numeric(df.get("quantity"), errors="coerce").fillna(0.0)
    df["category"] = df.get("category", pd.Series(index=df.index, dtype=object))
    df["category"] = df["category"].fillna("Unknown")
    df["country"]  = df.get("country", pd.Series(index=df.index, dtype=object))
    df["product"]  = df.get("product", pd.Series(index=df.index, dtype=object))

    df["month"] = df["date"].dt.strftime("%Y-%m")

    # ── Base monthly aggregates ─────────────────────────────────────────────
    base = (
        df.groupby("month")
        .agg(
            total_revenue    = ("revenue",  "sum"),
            total_orders     = ("revenue",  "count"),
            total_quantity   = ("quantity", "sum"),
            unique_products  = ("product",  "nunique"),
            unique_countries = ("country",  "nunique"),
        )
        .reset_index()
    )

    # average_order_value computed safely (avoid divide-by-zero)
    base["average_order_value"] = base.apply(
        lambda r: (r["total_revenue"] / r["total_orders"]) if r["total_orders"] else 0.0,
        axis=1,
    )

    # ── Category revenue pivot (safe even if some categories never appear) ──
    cat_pivot = (
        df.groupby(["month", "category"])["revenue"]
        .sum()
        .unstack(fill_value=0.0)
        .reset_index()
    )
    # Ensure every expected category column exists, even with 0 revenue
    for cat_name in CATEGORY_COLUMNS:
        if cat_name not in cat_pivot.columns:
            cat_pivot[cat_name] = 0.0
    # Rename to the requested feature names and keep only known categories
    cat_pivot = cat_pivot.rename(columns=CATEGORY_COLUMNS)
    keep_cols = ["month"] + list(CATEGORY_COLUMNS.values())
    cat_pivot = cat_pivot[keep_cols]

    monthly = base.merge(cat_pivot, on="month", how="left")
    for col in CATEGORY_COLUMNS.values():
        monthly[col] = monthly[col].fillna(0.0)

    # ── Calendar features (describe the TARGET month, always known in advance) ─
    monthly = monthly.sort_values("month").reset_index(drop=True)
    monthly["year"]           = monthly["month"].str[:4].astype(int)
    monthly["calendar_month"] = monthly["month"].str[5:7].astype(int)
    monthly["month_number"]   = np.arange(1, len(monthly) + 1)  # sequential index

    # ── Anti-leakage shift ──────────────────────────────────────────────────
    # IMPORTANT: total_orders, total_quantity, average_order_value,
    # unique_products, unique_countries and the six category-revenue columns
    # are all derived from the SAME month's revenue (e.g. the category
    # columns sum exactly to total_revenue; total_orders * average_order_value
    # also equals total_revenue). Using same-month values as features would
    # let the model "cheat" by reconstructing the target algebraically
    # instead of learning a real forecasting relationship — and those values
    # are never actually known in advance for a future month anyway.
    #
    # To make these features legitimate predictors of NEXT month's revenue,
    # every operational/category column is shifted by one month (lag-1):
    # the row for month T carries month (T-1)'s operational shape, paired
    # with month T's calendar identity and month T's revenue as the target.
    # This is also exactly what PredictionAgent needs: the "next month"
    # feature row is simply the latest known month's operational data.
    lag_cols = [c for c in FEATURE_COLUMNS if c not in ("month_number", "calendar_month", "year")]
    monthly[lag_cols] = monthly[lag_cols].shift(1)

    # Drop the first month — it has no prior month to lag from.
    monthly = monthly.dropna(subset=lag_cols).reset_index(drop=True)

    # Re-number month_number sequentially (1..N) now that the unlaggable
    # first row has been dropped, so the sequence has no gap.
    monthly["month_number"] = np.arange(1, len(monthly) + 1)

    # Final column ordering
    ordered_cols = ["month"] + FEATURE_COLUMNS + [TARGET_COLUMN]
    monthly = monthly[ordered_cols]

    return monthly


def chronological_split(n_rows: int, split_ratio: float, min_months: int) -> int:
    """
    Compute a chronological split index, guaranteeing at least 1 training row
    and (when possible) at least 1 test row. Never returns an out-of-range
    index for tiny datasets.
    """
    if n_rows <= 1:
        return n_rows  # no room for a test split at all

    split = int(round(n_rows * split_ratio))
    split = max(split, min_months - 1)   # ensure a minimum training fold
    split = min(split, n_rows - 1)       # always leave >= 1 test row if possible
    split = max(split, 1)                # always leave >= 1 train row
    return split


def _candidate_models():
    """Instantiate the candidate models with stable, lightweight settings
    (good defaults for small/medium tabular monthly data)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

    return {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=4, random_state=42
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.08, random_state=42
        ),
    }


def _rmse(y_true, y_pred) -> float:
    from sklearn.metrics import mean_squared_error
    return math.sqrt(mean_squared_error(y_true, y_pred))


class TrainingAgent:
    """Trains and compares multiple regression models for revenue forecasting."""

    def run(self) -> dict:
        """
        Returns
        -------
        {
            # ── original keys (kept for backward compatibility) ──
            "model_path":      str,
            "training_rows":   int,
            "feature_used":    str,
            "target_used":     str,
            "training_status": str,
            "warning":         str | None,
            # ── new keys ──
            "best_model_name":        str,
            "model_comparison_table": list[dict],
            "features_used":          list[str],
        }
        """
        result = {
            "model_path":      MODEL_PATH,
            "training_rows":   0,
            "feature_used":    "engineered_monthly_features",  # old key kept, value updated
            "target_used":     "monthly_revenue",
            "training_status": "not_started",
            "warning":         None,
            "best_model_name":        None,
            "model_comparison_table": [],
            "features_used":          FEATURE_COLUMNS,
        }

        if not check_database_exists(DATABASE_PATH):
            result["training_status"] = "failed"
            result["warning"] = "Database not found. Run: python create_database.py"
            return result

        try:
            raw_df = _load_raw_sales()
            monthly_df = build_monthly_feature_table(raw_df)

            if monthly_df.empty:
                result["training_status"] = "failed"
                result["warning"] = "No monthly data available for training."
                return result

            n_months = len(monthly_df)
            if n_months < MIN_MONTHS_FOR_ML:
                result["training_status"] = "failed"
                result["warning"] = (
                    f"Need at least {MIN_MONTHS_FOR_ML} months of data; "
                    f"found only {n_months}."
                )
                return result

            small_data_warning = None
            if n_months < 12:
                small_data_warning = (
                    f"Only {n_months} months of data available. "
                    "Prediction accuracy will improve with more historical data."
                )

            X = monthly_df[FEATURE_COLUMNS].values
            y = monthly_df[TARGET_COLUMN].values

            split = chronological_split(n_months, 0.8, MIN_MONTHS_FOR_ML)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            comparison_rows = []
            best_name, best_model, best_rmse = None, None, float("inf")

            models = _candidate_models()
            for name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    if len(X_test) > 0:
                        preds = model.predict(X_test)
                        rmse = _rmse(y_test, preds)
                    else:
                        # No hold-out rows available (very small dataset) —
                        # fall back to in-sample RMSE just to pick a model.
                        preds = model.predict(X_train)
                        rmse = _rmse(y_train, preds)

                    comparison_rows.append({"model": name, "rmse": round(rmse, 2)})

                    if rmse < best_rmse:
                        best_rmse, best_name, best_model = rmse, name, model

                except Exception as model_exc:
                    comparison_rows.append({"model": name, "rmse": None, "error": str(model_exc)})

            if best_model is None:
                result["training_status"] = "failed"
                result["warning"] = "All candidate models failed to train."
                return result

            # Refit the winning model on the FULL dataset so the saved model
            # benefits from every available month before being used for
            # real next-month prediction.
            best_model.fit(X, y)

            # Persist model + feature list + metadata
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            joblib.dump(
                {
                    "model": best_model,
                    "model_name": best_name,
                    "feature_columns": FEATURE_COLUMNS,
                    "n_months": n_months,
                    "last_month": monthly_df["month"].iloc[-1],
                },
                MODEL_PATH,
            )

            result["training_rows"]   = n_months
            result["training_status"] = "success"
            result["best_model_name"] = best_name
            result["model_comparison_table"] = comparison_rows
            result["warning"] = small_data_warning

        except ImportError:
            result["training_status"] = "failed"
            result["warning"] = "scikit-learn not installed. Run: pip install scikit-learn"
        except Exception as exc:
            result["training_status"] = "failed"
            result["warning"] = str(exc)

        return result
