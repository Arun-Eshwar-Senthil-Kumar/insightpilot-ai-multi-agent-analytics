"""
agents/export_agent.py
───────────────────────
Persists the final report and summary DataFrames to the outputs/ directory.
Returns paths to all created files for UI download buttons.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from datetime import datetime
from config.settings import OUTPUTS_DIR


class ExportAgent:
    """Writes analysis outputs to disk and returns their paths."""

    def __init__(self):
        os.makedirs(OUTPUTS_DIR, exist_ok=True)

    def run(self, report: str, tables: dict) -> dict:
        """
        Parameters
        ----------
        report : str
            Markdown report from ReportAgent.
        tables : dict
            Summary DataFrames from DashboardAgent (keys match CSV names).

        Returns
        -------
        {
            "exported_files": list[str],  # absolute paths
            "warning":        str | None,
        }
        """
        result = {
            "exported_files": [],
            "warning":        None,
        }

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # ── 1. Markdown report ────────────────────────────────────────────────
        try:
            report_path = os.path.join(OUTPUTS_DIR, "final_analysis_report.md")
            with open(report_path, "w", encoding="utf-8") as fh:
                fh.write(report)
            result["exported_files"].append(report_path)
        except Exception as exc:
            result["warning"] = f"Could not write report: {exc}"

        # ── 2. Summary CSVs ───────────────────────────────────────────────────
        csv_map = {
            "revenue_by_category": "revenue_by_category.csv",
            "revenue_by_country":  "revenue_by_country.csv",
            "monthly_revenue":     "monthly_revenue.csv",
            "top_products":        "top_products.csv",
        }

        for table_key, filename in csv_map.items():
            df = tables.get(table_key)
            if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
                try:
                    csv_path = os.path.join(OUTPUTS_DIR, filename)
                    df.to_csv(csv_path, index=False)
                    result["exported_files"].append(csv_path)
                except Exception as exc:
                    warn = f"Could not write {filename}: {exc}"
                    result["warning"] = (result["warning"] or "") + " | " + warn

        return result
