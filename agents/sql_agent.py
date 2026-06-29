"""
agents/sql_agent.py
───────────────────
Generates safe, parameterised SQL queries based on detected intent + filters,
executes them against the SQLite database, and returns both the result
DataFrame and a human-readable query string for the UI.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from config.settings import DATABASE_PATH, SALES_TABLE
from utils.database_utils import get_connection, check_database_exists


class SQLAgent:
    """Translates intent + filters into SQL and fetches results."""

    def __init__(self):
        self.db_path    = DATABASE_PATH
        self.table      = SALES_TABLE

    # ── internal query builders ───────────────────────────────────────────────

    def _where_clause(self, filters: dict):
        """
        Build a WHERE clause and corresponding parameter tuple from the
        filter dict produced by the QueryUnderstandingAgent.

        Returns (where_str, params_tuple, readable_where_str).
        """
        conditions = []
        params     = []
        readable   = []

        if filters.get("country"):
            conditions.append("LOWER(country) = LOWER(?)")
            params.append(filters["country"])
            readable.append(f"country = '{filters['country']}'")

        if filters.get("category"):
            conditions.append("LOWER(category) = LOWER(?)")
            params.append(filters["category"])
            readable.append(f"category = '{filters['category']}'")

        if filters.get("product"):
            conditions.append("LOWER(product) = LOWER(?)")
            params.append(filters["product"])
            readable.append(f"product = '{filters['product']}'")

        if filters.get("year"):
            conditions.append("strftime('%Y', date) = ?")
            params.append(str(filters["year"]))
            readable.append(f"year = {filters['year']}")

        if filters.get("month"):
            conditions.append("strftime('%m', date) = ?")
            params.append(str(filters["month"]).zfill(2))
            readable.append(f"month = {filters['month']}")

        if conditions:
            where_sql      = "WHERE " + " AND ".join(conditions)
            where_readable = "WHERE " + " AND ".join(readable)
        else:
            where_sql      = ""
            where_readable = ""

        return where_sql, tuple(params), where_readable

    def _build_query(self, intent: str, filters: dict):
        """
        Return (executable_sql, params_tuple, display_sql) based on intent.
        display_sql has literal values substituted for readability in the UI.
        """
        where_sql, params, where_readable = self._where_clause(filters)
        t = self.table

        # ── Analytical intents ────────────────────────────────────────────────
        if intent == "revenue_by_category":
            exec_sql = f"""
SELECT category,
       SUM(revenue)  AS total_revenue,
       COUNT(*)      AS total_orders,
       SUM(quantity) AS total_quantity
FROM {t}
{where_sql}
GROUP BY category
ORDER BY total_revenue DESC
""".strip()
            disp_sql = exec_sql.replace(where_sql, where_readable).strip()
            return exec_sql, params, disp_sql

        if intent == "revenue_by_country":
            exec_sql = f"""
SELECT country,
       SUM(revenue)  AS total_revenue,
       COUNT(*)      AS total_orders,
       SUM(quantity) AS total_quantity
FROM {t}
{where_sql}
GROUP BY country
ORDER BY total_revenue DESC
""".strip()
            disp_sql = exec_sql.replace(where_sql, where_readable).strip()
            return exec_sql, params, disp_sql

        if intent == "monthly_trend":
            exec_sql = f"""
SELECT strftime('%Y-%m', date) AS month,
       SUM(revenue)            AS total_revenue,
       COUNT(*)                AS total_orders
FROM {t}
{where_sql}
GROUP BY month
ORDER BY month ASC
""".strip()
            disp_sql = exec_sql.replace(where_sql, where_readable).strip()
            return exec_sql, params, disp_sql

        if intent == "top_products":
            exec_sql = f"""
SELECT product,
       category,
       SUM(revenue)  AS total_revenue,
       SUM(quantity) AS total_quantity,
       COUNT(*)      AS total_orders
FROM {t}
{where_sql}
GROUP BY product, category
ORDER BY total_revenue DESC
LIMIT 10
""".strip()
            disp_sql = exec_sql.replace(where_sql, where_readable).strip()
            return exec_sql, params, disp_sql

        if intent == "prediction":
            # Pull full monthly data for prediction context
            exec_sql = f"""
SELECT strftime('%Y-%m', date) AS month,
       SUM(revenue)            AS total_revenue
FROM {t}
GROUP BY month
ORDER BY month ASC
""".strip()
            return exec_sql, (), exec_sql

        # ── Default: general SELECT with optional filters ─────────────────────
        exec_sql = f"""
SELECT order_id, date, product, category, country,
       quantity, unit_price, revenue
FROM {t}
{where_sql}
ORDER BY date DESC
""".strip()
        disp_sql = exec_sql.replace(where_sql, where_readable).strip()
        return exec_sql, params, disp_sql

    # ── public API ────────────────────────────────────────────────────────────

    def run(self, intent: str, filters: dict) -> dict:
        """
        Execute the appropriate query.

        Returns
        -------
        {
            "sql_query":   str   – human-readable SQL for UI display
            "dataframe":   pd.DataFrame
            "row_count":   int
            "error":       str | None
        }
        """
        result = {
            "sql_query": "",
            "dataframe": pd.DataFrame(),
            "row_count": 0,
            "error":     None,
        }

        if not check_database_exists(self.db_path):
            result["error"] = (
                "Database not found. Please run: python create_database.py"
            )
            return result

        try:
            exec_sql, params, disp_sql = self._build_query(intent, filters)
            result["sql_query"] = disp_sql

            conn = get_connection(self.db_path)
            df   = pd.read_sql_query(exec_sql, conn, params=params)
            conn.close()

            result["dataframe"] = df
            result["row_count"] = len(df)

        except Exception as exc:
            result["error"]     = str(exc)
            result["sql_query"] = result["sql_query"] or "Query could not be generated."

        return result
