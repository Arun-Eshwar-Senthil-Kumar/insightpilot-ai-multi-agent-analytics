"""
agents/report_agent.py
───────────────────────
Generates a structured, professional business analysis report as a
Markdown string — purely from Python string construction; no LLM API needed.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime
from utils.formatting import format_currency, format_number, safe_percentage
from config.settings import APP_TITLE, APP_VERSION


class ReportAgent:
    """Assembles a full Markdown report from all agent outputs."""

    def run(self, payload: dict) -> str:
        """
        Parameters
        ----------
        payload : dict with keys:
            question, intent, filters, keywords,
            business_rules, sql_query, row_count,
            metrics (from DashboardAgent), tables (from DashboardAgent),
            training_result, testing_result, prediction_result

        Returns
        -------
        str : full Markdown report
        """
        q          = payload.get("question",      "N/A")
        intent     = payload.get("intent",         "N/A")
        filters    = payload.get("filters",        {})
        keywords   = payload.get("keywords",       [])
        rules      = payload.get("business_rules", {}).get("rules", [])
        sql_query  = payload.get("sql_query",      "N/A")
        row_count  = payload.get("row_count",      0)
        metrics    = payload.get("metrics",        {})
        train_res  = payload.get("training_result",  {})
        test_res   = payload.get("testing_result",   {})
        pred_res   = payload.get("prediction_result",{})

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        report_lines = []

        # ── Header ────────────────────────────────────────────────────────────
        report_lines += [
            f"# {APP_TITLE} — Business Analysis Report",
            f"**Version:** {APP_VERSION}  |  **Generated:** {now}",
            "",
            "---",
            "",
        ]

        # ── 1. Executive Summary ──────────────────────────────────────────────
        total_rev = metrics.get("total_revenue", 0)
        total_ord = metrics.get("total_orders", 0)
        aov       = metrics.get("average_order_value", 0)
        top_cat   = metrics.get("top_category", "N/A")
        top_cty   = metrics.get("top_country", "N/A")
        top_prod  = metrics.get("top_product", "N/A")

        report_lines += [
            "## 1. Executive Summary",
            "",
            f"This report analyses the question: **\"{q}\"**",
            "",
            f"The dataset returned **{format_number(row_count)} records** with a "
            f"combined revenue of **{format_currency(total_rev)}** across "
            f"**{format_number(total_ord)} orders**.",
            "",
            f"- **Average Order Value:** {format_currency(aov)}",
            f"- **Top Revenue Category:** {top_cat}",
            f"- **Top Revenue Country:** {top_cty}",
            f"- **Top Revenue Product:** {top_prod}",
            "",
            "---",
            "",
        ]

        # ── 2. Question Understanding ─────────────────────────────────────────
        active_filters = {k: v for k, v in filters.items() if v}
        filter_str = (
            ", ".join(f"{k}={v}" for k, v in active_filters.items())
            if active_filters else "None"
        )
        kw_str = ", ".join(keywords[:10]) if keywords else "N/A"

        report_lines += [
            "## 2. Question Understanding",
            "",
            f"| Attribute | Value |",
            f"|-----------|-------|",
            f"| Detected Intent | `{intent}` |",
            f"| Active Filters  | {filter_str} |",
            f"| Key Terms       | {kw_str} |",
            "",
            "---",
            "",
        ]

        # ── 3. Data Retrieved ─────────────────────────────────────────────────
        report_lines += [
            "## 3. Data Retrieved",
            "",
            "**SQL Query Executed:**",
            "",
            "```sql",
            sql_query,
            "```",
            "",
            f"**Rows Returned:** {format_number(row_count)}",
            "",
            "---",
            "",
        ]

        # ── 4. Key Performance Insights ───────────────────────────────────────
        report_lines += ["## 4. Key Performance Insights", ""]

        if total_rev > 0:
            report_lines += [
                f"- Total revenue from the filtered dataset is "
                f"**{format_currency(total_rev)}**.",
                f"- A total of **{format_number(total_ord)} orders** were placed.",
                f"- The average spend per order is **{format_currency(aov)}**.",
                f"- The **{top_cat}** category leads in revenue contribution.",
                f"- **{top_cty}** is the strongest geographic market.",
                f"- The **{top_prod}** product is the highest revenue-generating SKU.",
            ]
        else:
            report_lines += ["- No revenue data available for the selected filters."]

        report_lines += ["", "---", ""]

        # ── 5. Business Rule Context ──────────────────────────────────────────
        report_lines += ["## 5. Business Rule Context", ""]
        if rules:
            for i, r in enumerate(rules[:3], 1):
                score = r.get("score", 0)
                rule  = r.get("rule", "")
                report_lines.append(f"{i}. {rule} *(relevance score: {score})*")
        else:
            report_lines.append("No business rules retrieved.")

        report_lines += ["", "---", ""]

        # ── 6. Prediction Insight ─────────────────────────────────────────────
        pred_rev   = pred_res.get("predicted_revenue", 0)
        latest_rev = pred_res.get("latest_month_revenue", 0)
        trend      = pred_res.get("trend_direction", "unknown")
        pred_label = pred_res.get("prediction_label", "")

        report_lines += [
            "## 6. Prediction Insight",
            "",
            f"- **Latest Month Revenue:** {format_currency(latest_rev)}",
            f"- **Predicted Next Month Revenue:** {format_currency(pred_rev)}",
            f"- **Trend Direction:** {trend.upper()}",
        ]
        if pred_label:
            report_lines.append(f"- {pred_label}")

        report_lines += ["", "---", ""]

        # ── 7. Model Reliability Note ─────────────────────────────────────────
        mae    = test_res.get("mae", 0)
        rmse   = test_res.get("rmse", 0)
        r2     = test_res.get("r2_score", 0)
        t_rows = train_res.get("training_rows", 0)
        eval_s = test_res.get("evaluation_summary", "")

        report_lines += [
            "## 7. Model Reliability Note",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Training Months | {t_rows} |",
            f"| MAE  | {format_currency(mae)} |",
            f"| RMSE | {format_currency(rmse)} |",
            f"| R²   | {r2:.4f} |",
            "",
        ]
        if eval_s:
            report_lines.append(f"> {eval_s}")
        report_lines += ["", "---", ""]

        # ── 8. Recommendations ───────────────────────────────────────────────
        recs = self._generate_recommendations(
            metrics, trend, r2, active_filters
        )
        report_lines += ["## 8. Recommendations", ""]
        for rec in recs:
            report_lines.append(f"- {rec}")
        report_lines += ["", "---", ""]

        # ── 9. Limitations ────────────────────────────────────────────────────
        report_lines += [
            "## 9. Limitations",
            "",
            "- Prediction uses Linear Regression — a baseline model only.",
            "- No external economic, seasonal, or marketing factors are modelled.",
            "- Business rules are retrieved by keyword overlap, not semantic search.",
            "- Results depend on the quality and completeness of the source data.",
            "- For production forecasting, consider ARIMA, Prophet, or LSTM models.",
            "",
            "---",
            "",
            f"*Report generated by {APP_TITLE} v{APP_VERSION} on {now}.*",
        ]

        return "\n".join(report_lines)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _generate_recommendations(metrics: dict, trend: str, r2: float,
                                   active_filters: dict) -> list:
        recs = []

        top_cat  = metrics.get("top_category", "")
        top_cty  = metrics.get("top_country", "")
        aov      = metrics.get("average_order_value", 0)
        tot_qty  = metrics.get("total_quantity_sold", 0)

        if top_cat and top_cat not in ("N/A", "See table below"):
            recs.append(
                f"Double down on **{top_cat}** — it is the highest-revenue category. "
                "Consider expanding product range or running targeted promotions."
            )

        if top_cty and top_cty not in ("N/A", "See table below"):
            recs.append(
                f"**{top_cty}** is your strongest market. "
                "Prioritise localised campaigns and supply chain optimisation there."
            )

        if aov > 0 and aov < 50:
            recs.append(
                "Average order value is relatively low. "
                "Consider bundling, upselling, or cross-selling strategies to increase it."
            )
        elif aov >= 50:
            recs.append(
                "Average order value is healthy. "
                "Maintain product quality and premium positioning to sustain it."
            )

        if trend == "upward":
            recs.append(
                "Revenue trend is **upward** — scale inventory and marketing spend "
                "to capitalise on growth momentum."
            )
        elif trend == "downward":
            recs.append(
                "Revenue trend is **downward** — investigate root causes (product, market, "
                "or seasonal) and run promotional campaigns to recover."
            )
        else:
            recs.append(
                "Revenue is **stable** — consider new product launches or market "
                "expansion to break out of the plateau."
            )

        if r2 < 0.4:
            recs.append(
                "Model R² is low — collect more historical data and consider "
                "advanced forecasting models for better prediction accuracy."
            )

        if active_filters:
            filter_str = ", ".join(f"{k}={v}" for k, v in active_filters.items())
            recs.append(
                f"This analysis was filtered by {filter_str}. "
                "Run an unfiltered overall summary for a complete business picture."
            )

        if not recs:
            recs.append(
                "Continue monitoring KPIs monthly and compare against industry benchmarks."
            )

        return recs
