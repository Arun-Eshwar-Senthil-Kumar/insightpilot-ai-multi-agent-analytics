"""
agents/dashboard_agent.py
─────────────────────────
Derives KPI metrics and chart-ready summary DataFrames from the SQL
result DataFrame produced by the SQL Agent.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from utils.validation import is_empty_dataframe, coerce_numeric
from utils.formatting import format_currency, format_number


REQUIRED_COLS = ["order_id", "date", "product", "category",
                 "country", "quantity", "unit_price", "revenue"]


class DashboardAgent:
    """
    Converts a raw sales DataFrame into dashboard metrics and summary tables.
    Handles empty / partial DataFrames gracefully.
    """

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _safe_top(df: pd.DataFrame, group_col: str, value_col: str) -> str:
        """Return the group with the highest summed value."""
        try:
            grp = df.groupby(group_col)[value_col].sum()
            return grp.idxmax() if not grp.empty else "N/A"
        except Exception:
            return "N/A"

    # ── public API ────────────────────────────────────────────────────────────

    def run(self, df: pd.DataFrame) -> dict:
        """
        Analyse the DataFrame and return a structured dashboard dict.

        Returns
        -------
        {
            "metrics":  dict of scalar KPIs,
            "tables":   dict of summary DataFrames,
            "warning":  str | None,
        }
        """
        result = {
            "metrics": {},
            "tables":  {},
            "warning": None,
        }

        if is_empty_dataframe(df):
            result["warning"] = "No data available — dashboard metrics cannot be computed."
            return result

        # Ensure numeric columns
        df = coerce_numeric(df.copy(), ["quantity", "unit_price", "revenue"])

        # ── Detect DataFrame type (raw rows vs pre-aggregated) ────────────────
        is_raw = "order_id" in df.columns  # raw sales rows

        # ── KPI Metrics ───────────────────────────────────────────────────────
        try:
            if is_raw:
                total_revenue        = df["revenue"].sum()
                total_orders         = len(df)
                avg_order_value      = total_revenue / total_orders if total_orders else 0
                total_quantity_sold  = int(df["quantity"].sum())
                top_category         = self._safe_top(df, "category", "revenue")
                top_country          = self._safe_top(df, "country",  "revenue")
                top_product          = self._safe_top(df, "product",  "revenue")
            else:
                # Aggregated frame (e.g. revenue by category/country query)
                rev_col = next(
                    (c for c in df.columns if "revenue" in c.lower()), None
                )
                total_revenue       = df[rev_col].sum() if rev_col else 0
                total_orders        = (
                    df["total_orders"].sum()
                    if "total_orders" in df.columns else len(df)
                )
                avg_order_value     = total_revenue / total_orders if total_orders else 0
                total_quantity_sold = (
                    int(df["total_quantity"].sum())
                    if "total_quantity" in df.columns else 0
                )
                top_category = top_country = top_product = "See table below"

            result["metrics"] = {
                "total_revenue":       round(total_revenue, 2),
                "total_orders":        int(total_orders),
                "average_order_value": round(avg_order_value, 2),
                "total_quantity_sold": total_quantity_sold,
                "top_category":        top_category,
                "top_country":         top_country,
                "top_product":         top_product,
                # formatted strings for display
                "total_revenue_fmt":       format_currency(total_revenue),
                "avg_order_value_fmt":     format_currency(avg_order_value),
                "total_orders_fmt":        format_number(total_orders),
                "total_quantity_sold_fmt": format_number(total_quantity_sold),
            }
        except Exception as exc:
            result["warning"] = f"Metrics error: {exc}"

        # ── Summary Tables (only possible on raw rows) ────────────────────────
        try:
            if is_raw:
                # Revenue by category
                result["tables"]["revenue_by_category"] = (
                    df.groupby("category")
                      .agg(total_revenue=("revenue", "sum"),
                           total_orders=("order_id", "count"),
                           total_quantity=("quantity", "sum"))
                      .sort_values("total_revenue", ascending=False)
                      .reset_index()
                )

                # Revenue by country
                result["tables"]["revenue_by_country"] = (
                    df.groupby("country")
                      .agg(total_revenue=("revenue", "sum"),
                           total_orders=("order_id", "count"),
                           total_quantity=("quantity", "sum"))
                      .sort_values("total_revenue", ascending=False)
                      .reset_index()
                )

                # Monthly revenue
                df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
                result["tables"]["monthly_revenue"] = (
                    df.groupby("month")
                      .agg(total_revenue=("revenue", "sum"),
                           total_orders=("order_id", "count"))
                      .sort_values("month")
                      .reset_index()
                )

                # Top 10 products
                result["tables"]["top_products"] = (
                    df.groupby(["product", "category"])
                      .agg(total_revenue=("revenue", "sum"),
                           total_quantity=("quantity", "sum"),
                           total_orders=("order_id", "count"))
                      .sort_values("total_revenue", ascending=False)
                      .head(10)
                      .reset_index()
                )

                # Revenue by product (all)
                result["tables"]["revenue_by_product"] = (
                    df.groupby("product")
                      .agg(total_revenue=("revenue", "sum"))
                      .sort_values("total_revenue", ascending=False)
                      .reset_index()
                )

                # Quantity by category
                result["tables"]["quantity_by_category"] = (
                    df.groupby("category")
                      .agg(total_quantity=("quantity", "sum"))
                      .sort_values("total_quantity", ascending=False)
                      .reset_index()
                )
            else:
                # Pass-through the aggregated frame as-is
                result["tables"]["query_result"] = df

        except Exception as exc:
            result["warning"] = (result["warning"] or "") + f" | Tables error: {exc}"

        return result
