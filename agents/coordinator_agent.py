"""
agents/coordinator_agent.py
────────────────────────────
The central orchestrator.  Receives the user question, calls every specialist
agent in the correct order, merges their outputs, and returns one clean
result dictionary to app.py.

Pipeline
────────
User Question
  → QueryUnderstandingAgent
  → RAGAgent
  → SQLAgent
  → DashboardAgent
  → TrainingAgent
  → TestingAgent
  → PredictionAgent
  → ReportAgent
  → ExportAgent
"""

import sys
import os
import traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.query_understanding_agent import QueryUnderstandingAgent
from agents.rag_agent                 import RAGAgent
from agents.sql_agent                 import SQLAgent
from agents.dashboard_agent           import DashboardAgent
from agents.training_agent            import TrainingAgent
from agents.testing_agent             import TestingAgent
from agents.prediction_agent          import PredictionAgent
from agents.report_agent              import ReportAgent
from agents.export_agent              import ExportAgent


class CoordinatorAgent:
    """
    Orchestrates the full InsightPilot AI pipeline.

    Usage
    -----
    result = CoordinatorAgent().run("Show revenue by category in USA")
    """

    def __init__(self):
        self.query_agent      = QueryUnderstandingAgent()
        self.rag_agent        = RAGAgent()
        self.sql_agent        = SQLAgent()
        self.dashboard_agent  = DashboardAgent()
        self.training_agent   = TrainingAgent()
        self.testing_agent    = TestingAgent()
        self.prediction_agent = PredictionAgent()
        self.report_agent     = ReportAgent()
        self.export_agent     = ExportAgent()

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _safe_run(agent_name: str, fn, *args, **kwargs):
        """
        Execute fn(*args, **kwargs).
        Returns (result, error_str).
        Never raises — all exceptions are caught and surfaced as error strings.
        """
        try:
            return fn(*args, **kwargs), None
        except Exception as exc:
            tb = traceback.format_exc()
            return {}, f"[{agent_name}] {exc}\n{tb}"

    # ── public API ────────────────────────────────────────────────────────────

    def run(self, question: str) -> dict:
        """
        Run the full pipeline for the given user question.

        Returns a structured dictionary consumed by app.py.
        """
        errors  = []
        result  = {
            "question":          question,
            "intent":            "unknown",
            "filters":           {},
            "keywords":          [],
            # ─ agent outputs ─
            "business_rules":    {},
            "sql_query":         "",
            "row_count":         0,
            "sql_result_dataframe": None,
            "dashboard_summary": {"metrics": {}, "tables": {}},
            "training_result":   {},
            "testing_result":    {},
            "prediction_result": {},
            "final_report":      "",
            "exported_files":    [],
            "errors":            [],
        }

        # ── Step 1 — Query Understanding ──────────────────────────────────────
        qu_result, err = self._safe_run(
            "QueryUnderstandingAgent",
            self.query_agent.run, question
        )
        if err:
            errors.append(err)
        else:
            result["intent"]   = qu_result.get("intent", "unknown")
            result["filters"]  = qu_result.get("filters", {})
            result["keywords"] = qu_result.get("keywords", [])

        # ── Step 2 — RAG Agent ────────────────────────────────────────────────
        rag_result, err = self._safe_run(
            "RAGAgent",
            self.rag_agent.run,
            question,
            result["keywords"]
        )
        if err:
            errors.append(err)
        result["business_rules"] = rag_result

        # ── Step 3 — SQL Agent ────────────────────────────────────────────────
        sql_result, err = self._safe_run(
            "SQLAgent",
            self.sql_agent.run,
            result["intent"],
            result["filters"]
        )
        if err:
            errors.append(err)
        else:
            result["sql_query"]            = sql_result.get("sql_query", "")
            result["row_count"]            = sql_result.get("row_count", 0)
            result["sql_result_dataframe"] = sql_result.get("dataframe")
            if sql_result.get("error"):
                errors.append(f"[SQLAgent] {sql_result['error']}")

        # ── Step 4 — Dashboard Agent ──────────────────────────────────────────
        dashboard_result, err = self._safe_run(
            "DashboardAgent",
            self.dashboard_agent.run,
            result["sql_result_dataframe"]
        )
        if err:
            errors.append(err)
        result["dashboard_summary"] = dashboard_result

        # ── Step 5 — Training Agent ───────────────────────────────────────────
        train_result, err = self._safe_run(
            "TrainingAgent",
            self.training_agent.run
        )
        if err:
            errors.append(err)
        result["training_result"] = train_result

        # ── Step 6 — Testing Agent ────────────────────────────────────────────
        test_result, err = self._safe_run(
            "TestingAgent",
            self.testing_agent.run
        )
        if err:
            errors.append(err)
        result["testing_result"] = test_result

        # ── Step 7 — Prediction Agent ─────────────────────────────────────────
        pred_result, err = self._safe_run(
            "PredictionAgent",
            self.prediction_agent.run
        )
        if err:
            errors.append(err)
        result["prediction_result"] = pred_result

        # ── Step 8 — Report Agent ─────────────────────────────────────────────
        report_payload = {
            "question":          question,
            "intent":            result["intent"],
            "filters":           result["filters"],
            "keywords":          result["keywords"],
            "business_rules":    result["business_rules"],
            "sql_query":         result["sql_query"],
            "row_count":         result["row_count"],
            "metrics":           result["dashboard_summary"].get("metrics", {}),
            "tables":            result["dashboard_summary"].get("tables", {}),
            "training_result":   result["training_result"],
            "testing_result":    result["testing_result"],
            "prediction_result": result["prediction_result"],
        }
        final_report, err = self._safe_run(
            "ReportAgent",
            self.report_agent.run,
            report_payload
        )
        if err:
            errors.append(err)
            result["final_report"] = "Report generation failed."
        else:
            result["final_report"] = final_report

        # ── Step 9 — Export Agent ─────────────────────────────────────────────
        export_result, err = self._safe_run(
            "ExportAgent",
            self.export_agent.run,
            result["final_report"],
            result["dashboard_summary"].get("tables", {})
        )
        if err:
            errors.append(err)
        else:
            result["exported_files"] = export_result.get("exported_files", [])

        # ── Finalise errors list ──────────────────────────────────────────────
        result["errors"] = errors
        return result
