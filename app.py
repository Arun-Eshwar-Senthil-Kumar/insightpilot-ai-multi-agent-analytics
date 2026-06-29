"""
app.py — InsightPilot AI
Multi-Agent Business Intelligence Platform
Run with: streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd

from config.settings import (
    APP_TITLE, APP_SUBTITLE, APP_VERSION,
    DATABASE_PATH, MODEL_PATH, OUTPUTS_DIR,
)
from utils.database_utils import check_database_exists, get_table_row_count
from utils.formatting import format_currency, format_number

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"{APP_TITLE}",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0;
    }

    .sub-header {
        font-size: 1.05rem;
        color: #cbd5e1;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #ffffff;
        border-left: 4px solid #38bdf8;
        padding-left: 10px;
        margin-top: 1rem;
    }

    .agent-badge {
        display: inline-block;
        background: #1e293b;
        color: #38bdf8;
        border: 1px solid #334155;
        border-radius: 4px;
        padding: 2px 8px;
        margin: 2px;
        font-size: 0.8rem;
    }

    .pipeline-step {
        padding: 3px 0;
        font-size: 0.85rem;
        color: #e2e8f0;
    }

    .rule-card {
        background: #111827;
        color: #e5e7eb;
        border-left: 3px solid #38bdf8;
        padding: 8px 12px;
        margin: 6px 0;
        border-radius: 4px;
    }

    .warning-box {
        background: #422006;
        border-left: 3px solid #facc15;
        padding: 8px 12px;
        margin: 6px 0;
        border-radius: 4px;
        color: #fef3c7;
    }

    .stMetric {
        background: #111827;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 8px;
    }

    .stMetric label {
        color: #cbd5e1 !important;
    }

    .stMetric div {
        color: #ffffff !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    [data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
    }

    [data-testid="stMetricDelta"] {
        color: #22c55e !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def db_ok() -> bool:
    return check_database_exists(DATABASE_PATH)


def model_ok() -> bool:
    return os.path.exists(MODEL_PATH)


def section(title: str, icon: str = ""):
    st.markdown(f'<div class="section-title">{icon} {title}</div>', unsafe_allow_html=True)
    st.markdown("")


def warning_box(msg: str):
    st.markdown(f'<div class="warning-box">⚠️ {msg}</div>', unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(f"### 🧠 {APP_TITLE}")
    st.markdown(f"*{APP_SUBTITLE}*")
    st.markdown(f"`v{APP_VERSION}`")
    st.divider()

    # Database status
    st.markdown("**🗄️ Database Status**")
    if db_ok():
        row_cnt = get_table_row_count(DATABASE_PATH, "sales")
        st.success(f"Connected — {format_number(row_cnt)} rows")
    else:
        st.error("Not found")
        st.markdown("""
**Setup required:**
```
python create_database.py
```
""")

    # Model status
    st.markdown("**🤖 ML Model Status**")
    if model_ok():
        st.success("Model trained ✓")
    else:
        st.warning("Not trained yet (runs automatically)")

    st.divider()

    # Agent pipeline
    st.markdown("**⛓️ Agent Pipeline**")
    pipeline_steps = [
        "1 · Query Understanding",
        "2 · RAG (Business Rules)",
        "3 · SQL Data Retrieval",
        "4 · Dashboard Analytics",
        "5 · Model Training",
        "6 · Model Testing",
        "7 · Revenue Prediction",
        "8 · Report Generation",
        "9 · Export & Download",
    ]
    for step in pipeline_steps:
        st.markdown(f'<div class="pipeline-step">▸ {step}</div>', unsafe_allow_html=True)

    st.divider()

    # Quick snapshot
    if db_ok():
        st.markdown("**📊 Dataset Snapshot**")
        try:
            from utils.database_utils import run_query
            snap = run_query(DATABASE_PATH, "SELECT category, COUNT(*) AS cnt FROM sales GROUP BY category ORDER BY cnt DESC")
            if not snap.empty:
                st.dataframe(snap, hide_index=True, use_container_width=True)
        except Exception:
            pass


# ── Main header ───────────────────────────────────────────────────────────────

st.markdown(f'<div class="main-header">🧠 {APP_TITLE}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">{APP_SUBTITLE} &nbsp;|&nbsp; v{APP_VERSION}</div>',
            unsafe_allow_html=True)
st.divider()

# ── Database guard ────────────────────────────────────────────────────────────

if not db_ok():
    st.error("⛔ Database not found. Please run the setup command first:")
    st.code("python create_database.py", language="bash")
    st.stop()

# ── Question input ────────────────────────────────────────────────────────────

col_q, col_btn = st.columns([5, 1])
with col_q:
    question = st.text_input(
        "💬 Ask a business question about your sales data",
        placeholder="e.g. Show me overall sales performance or Predict next month revenue",
        label_visibility="collapsed",
    )

st.markdown("**💡 Example questions — click to use:**")
example_questions = [
    "Give me an overall sales performance summary",
    "Show revenue by category",
    "Which country generated the highest revenue?",
    "Show monthly revenue trend",
    "What are the top products?",
    "Predict next month revenue",
    "Show revenue by category in India",
    "Analyze Electronics sales in USA",
]

# Lay example buttons in 4-per-row grids
cols_ex = st.columns(4)
for idx, eq in enumerate(example_questions):
    if cols_ex[idx % 4].button(eq, key=f"ex_{idx}", use_container_width=True):
        question = eq

run_clicked = st.button("🚀 Run Analysis", type="primary", use_container_width=False)

# ── Analysis ──────────────────────────────────────────────────────────────────

if (run_clicked or question) and question.strip():
    with st.spinner("🔄 Running multi-agent pipeline…"):
        from agents.coordinator_agent import CoordinatorAgent
        result = CoordinatorAgent().run(question.strip())

    st.divider()

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 1 — Question Understanding
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("🔍 Section 1 — Question Understanding", expanded=True):
        section("Question Understanding", "🔍")
        c1, c2, c3 = st.columns(3)
        c1.metric("Detected Intent",  result.get("intent", "—"))
        kw_display = ", ".join(result.get("keywords", [])[:8]) or "—"
        c2.metric("Key Terms", kw_display[:40] + ("…" if len(kw_display) > 40 else ""))

        filters = result.get("filters", {})
        active  = {k: v for k, v in filters.items() if v}
        c3.metric("Active Filters", str(len(active)))

        if active:
            st.markdown("**Extracted Filters:**")
            for k, v in active.items():
                st.markdown(f"- `{k}` = **{v}**")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 2 — Business Rules
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("📋 Section 2 — Retrieved Business Rules", expanded=False):
        section("Retrieved Business Rules", "📋")
        rag = result.get("business_rules", {})
        rules = rag.get("rules", [])
        searched = rag.get("total_rules_searched", 0)
        st.caption(f"Searched {searched} rules · Showing top {len(rules)}")

        if rag.get("warning"):
            warning_box(rag["warning"])

        if rules:
            for r in rules:
                score    = r.get("score", 0)
                rule_txt = r.get("rule", "")
                matched  = r.get("matched_keywords", [])
                st.markdown(
                    f'<div class="rule-card">'
                    f'<b>Score {score}</b> · {rule_txt}<br>'
                    f'<small>Matched: {", ".join(matched) if matched else "—"}</small>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No rules retrieved.")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 3 — SQL Query
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("🗄️ Section 3 — SQL Query Used", expanded=False):
        section("SQL Query Used", "🗄️")
        sql_q     = result.get("sql_query", "")
        row_count = result.get("row_count", 0)

        if sql_q:
            st.code(sql_q, language="sql")
        else:
            st.warning("No SQL query generated.")

        st.metric("Rows Returned", format_number(row_count))

        df_raw = result.get("sql_result_dataframe")
        if df_raw is not None and not df_raw.empty and len(df_raw) <= 500:
            with st.expander("📄 View raw result data"):
                st.dataframe(df_raw, use_container_width=True, hide_index=True)

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 4 — Dashboard Summary
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("📊 Section 4 — Dashboard Summary", expanded=True):
        section("Dashboard Summary", "📊")
        dash    = result.get("dashboard_summary", {})
        metrics = dash.get("metrics", {})
        tables  = dash.get("tables",  {})

        if dash.get("warning") and not metrics:
            warning_box(dash["warning"])
        elif metrics:
            # KPI row
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("💰 Total Revenue",      metrics.get("total_revenue_fmt", "—"))
            m2.metric("📦 Total Orders",        metrics.get("total_orders_fmt", "—"))
            m3.metric("🛒 Avg Order Value",     metrics.get("avg_order_value_fmt", "—"))
            m4.metric("📦 Qty Sold",            metrics.get("total_quantity_sold_fmt", "—"))

            m5, m6, m7 = st.columns(3)
            m5.metric("🏆 Top Category", metrics.get("top_category", "—"))
            m6.metric("🌍 Top Country",  metrics.get("top_country",  "—"))
            m7.metric("⭐ Top Product",  metrics.get("top_product",  "—")[:30])

            st.markdown("---")

            # Charts & tables
            t_cat = tables.get("revenue_by_category")
            t_cty = tables.get("revenue_by_country")
            t_mon = tables.get("monthly_revenue")
            t_top = tables.get("top_products")

            ch1, ch2 = st.columns(2)

            if t_cat is not None and not t_cat.empty:
                with ch1:
                    st.markdown("**Revenue by Category**")
                    st.bar_chart(t_cat.set_index("category")["total_revenue"])
                    st.dataframe(t_cat, hide_index=True, use_container_width=True)

            if t_cty is not None and not t_cty.empty:
                with ch2:
                    st.markdown("**Revenue by Country**")
                    st.bar_chart(t_cty.set_index("country")["total_revenue"])
                    st.dataframe(t_cty, hide_index=True, use_container_width=True)

            if t_mon is not None and not t_mon.empty:
                st.markdown("**Monthly Revenue Trend**")
                st.line_chart(t_mon.set_index("month")["total_revenue"])
                with st.expander("Monthly data table"):
                    st.dataframe(t_mon, hide_index=True, use_container_width=True)

            if t_top is not None and not t_top.empty:
                st.markdown("**Top 10 Products by Revenue**")
                st.bar_chart(t_top.set_index("product")["total_revenue"])
                st.dataframe(t_top, hide_index=True, use_container_width=True)

            # Aggregated result (e.g. pre-grouped queries)
            has_any_table = any(
                table is not None and hasattr(table, "empty") and not table.empty
                for table in [t_cat, t_cty, t_mon, t_top]
            )

            if not has_any_table and tables.get("query_result") is not None:
                
                st.markdown("**Query Result**")
                qr = tables["query_result"]
                if not qr.empty:
                    # Try to chart it
                    num_cols = qr.select_dtypes("number").columns.tolist()
                    str_cols = qr.select_dtypes("object").columns.tolist()
                    if str_cols and num_cols:
                        st.bar_chart(qr.set_index(str_cols[0])[num_cols[0]])
                    st.dataframe(qr, hide_index=True, use_container_width=True)

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 5 — Training Status
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("🏋️ Section 5 — ML Training Status", expanded=False):
        section("ML Training Status", "🏋️")
        tr = result.get("training_result", {})

        if tr.get("warning"):
            warning_box(tr["warning"])

        status = tr.get("training_status", "—")
        color  = "🟢" if status == "success" else "🔴"
        c1, c2, c3 = st.columns(3)
        c1.metric("Status",         f"{color} {status}")
        c2.metric("Training Months", format_number(tr.get("training_rows", 0)))
        c3.metric("Feature Used",    tr.get("feature_used", "—"))

        st.caption(f"Model saved to: `{tr.get('model_path', '—')}`")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 6 — Model Testing
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("🧪 Section 6 — Model Evaluation", expanded=False):
        section("Model Evaluation", "🧪")
        te = result.get("testing_result", {})

        if te.get("warning"):
            warning_box(te["warning"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE",        format_currency(te.get("mae", 0)))
        c2.metric("RMSE",       format_currency(te.get("rmse", 0)))
        c3.metric("R² Score",   f"{te.get('r2_score', 0):.4f}")
        c4.metric("Test Months", te.get("test_rows", 0))

        eval_summary = te.get("evaluation_summary", "")
        if eval_summary:
            st.info(eval_summary)

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 7 — Prediction
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("🔮 Section 7 — Revenue Prediction", expanded=True):
        section("Revenue Prediction", "🔮")
        pr = result.get("prediction_result", {})

        if pr.get("warning"):
            warning_box(pr["warning"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Latest Month Revenue",
                  format_currency(pr.get("latest_month_revenue", 0)))
        c2.metric("Predicted Next Month",
                  format_currency(pr.get("predicted_revenue", 0)))
        c3.metric("Trend Direction",
                  pr.get("trend_direction", "—").upper())

        if pr.get("prediction_label"):
            st.success(pr["prediction_label"])

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 8 — Final Report
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("📝 Section 8 — Final Business Analysis Report", expanded=False):
        section("Final Business Analysis Report", "📝")
        report_text = result.get("final_report", "")
        if report_text:
            st.markdown(report_text)
        else:
            st.warning("Report not generated.")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 9 — Exported Files
    # ──────────────────────────────────────────────────────────────────────────
    with st.expander("📥 Section 9 — Exported Files & Downloads", expanded=False):
        section("Exported Files", "📥")
        exported = result.get("exported_files", [])

        if not exported:
            st.warning("No files exported.")
        else:
            st.success(f"{len(exported)} file(s) exported to `outputs/`")
            for fpath in exported:
                fname = os.path.basename(fpath)
                if os.path.exists(fpath):
                    with open(fpath, "rb") as fh:
                        file_bytes = fh.read()
                    mime = "text/markdown" if fpath.endswith(".md") else "text/csv"
                    st.download_button(
                        label=f"⬇️  Download {fname}",
                        data=file_bytes,
                        file_name=fname,
                        mime=mime,
                        key=f"dl_{fname}",
                    )
                else:
                    st.caption(f"📄 {fpath}")

    # ── Pipeline errors (collapsed) ────────────────────────────────────────
    errors = result.get("errors", [])
    if errors:
        with st.expander(f"⚠️ Pipeline warnings/errors ({len(errors)})", expanded=False):
            for err in errors:
                st.code(str(err)[:800])

elif not question.strip() and run_clicked:
    st.warning("Please enter a question before running analysis.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    f"<center><small>🧠 {APP_TITLE} v{APP_VERSION} — "
    "Built with Python · Streamlit · scikit-learn · SQLite</small></center>",
    unsafe_allow_html=True,
)
