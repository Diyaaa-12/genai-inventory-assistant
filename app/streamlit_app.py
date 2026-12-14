"""Streamlit entry point: `streamlit run app/streamlit_app.py`.

Why this file exists: it sets up the page, makes sure data and models exist
(first start on Streamlit Cloud), shows the login screen, and then the
navigation between the 10 pages. Pages live in app/views/ and only do layout:
every calculation is in the inventory_ai core package.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))   # make `inventory_ai` and `app` importable

import streamlit as st  # noqa: E402

st.set_page_config(page_title="GenAI Inventory Assistant", page_icon=":material/inventory_2:", layout="wide")


def copy_secrets_to_env() -> None:
    """On Streamlit Cloud the Groq key is typed into the app's "Secrets" box, not into a .env file.
    inventory_ai/config.py reads environment variables, so copy each top-level secret there
    BEFORE config is imported. Locally there is no secrets file and .env is used instead."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str):
                os.environ.setdefault(key, value)   # a real environment variable still wins
    except Exception:   # no secrets file (local run): nothing to copy
        pass


copy_secrets_to_env()
st.html(ROOT / "app" / "styles" / "motion.css")   # smooth sidebar slide, hover and light/dark cross-fade (motion only)
from app.charts import is_dark  # noqa: E402

if not is_dark():   # Clean Light design system (cards, inputs, chat bubbles); dark uses config.toml only
    st.html(ROOT / "app" / "styles" / "theme_light.css")

from app.common import approvals_title, current_user, ensure_ready, login_page, sidebar_user  # noqa: E402

ensure_ready()

if current_user() is None:
    st.navigation([st.Page(login_page, title="Sign in", icon=":material/login:")]).run()
else:
    views = ROOT / "app" / "views"
    # The sidebar is rebuilt on every run: the Approvals label carries a live count of requests waiting
    # for this user, and the status panel below the menu is scoped to their department (app/common.py).
    approvals = st.Page(views / "approvals.py", title=approvals_title(), icon=":material/task_alt:",
                        url_path="approvals")
    pages = {
        "Overview": [
            st.Page(views / "dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
            st.Page(views / "past_data.py", title="Past data", icon=":material/bar_chart:"),
        ],
        "Planning": [
            st.Page(views / "forecasts.py", title="Forecasts", icon=":material/insights:"),
            st.Page(views / "what_if.py", title="What-if simulator", icon=":material/tune:"),
            st.Page(views / "priority_weights.py", title="Priority weights", icon=":material/balance:"),
        ],
        "Decisions": [
            st.Page(views / "assistant.py", title="Assistant", icon=":material/smart_toy:"),
            approvals,
        ],
        "Governance": [
            st.Page(views / "evaluation.py", title="Evaluation", icon=":material/fact_check:"),
            st.Page(views / "audit_log.py", title="Audit log", icon=":material/history:"),
            st.Page(views / "data_upload.py", title="Data upload", icon=":material/upload_file:"),
        ],
    }
    page = st.navigation(pages)
    sidebar_user(approvals)
    page.run()
