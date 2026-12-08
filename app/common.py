"""Shared helpers for every Streamlit page: first-run setup, login, cached data, labels.

Why this file exists: pages stay short and only do layout. All data comes from the
inventory_ai core through the cached loaders below. Caching (st.cache_data with a
5-minute TTL) means repeated page views do not hit the database again; after a
change (approval, upload, retrain) the cache is cleared with refresh().
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import select
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.auth import authenticate
from inventory_ai.bootstrap import bootstrap, is_ready
from inventory_ai.db.models import User
from inventory_ai.db.session import engine

TTL = 300  # seconds


# ====================================================================== first run (Streamlit Cloud starts empty)

@st.cache_resource(show_spinner=False)
def ensure_ready() -> bool:
    """If there is no data or no trained model yet: seed, train, add synthetic decision history."""
    if is_ready(engine):
        return True
    with st.spinner("First start: generating synthetic data and training models (about 1-2 minutes)..."):
        bootstrap(engine)
    return True


def refresh() -> None:
    """Forget cached data after something changed."""
    st.cache_data.clear()


# ====================================================================== login

def current_user() -> dict | None:
    return st.session_state.get("user")


def get_user_row(session: Session) -> User:
    return session.scalar(select(User).where(User.username == current_user()["username"]))


def login_page() -> None:
    st.title("GenAI Inventory Assistant")
    st.caption("Inventory and demand planning for a multi-purpose commercial complex")
    st.info(config.SYNTHETIC_LABEL, icon="ℹ️")
    left, right = st.columns([1, 1])
    with left.form("login"):
        st.subheader("Sign in")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            with Session(engine) as s:
                user = authenticate(s, username.strip(), password)
                if user:
                    st.session_state["user"] = {"username": user.username, "role": user.role,
                                                "department_code": user.department_code}
                    st.rerun()
            st.error("Wrong username or password.")
    right.markdown(
        "**Demo accounts** (demo only)\n\n"
        "| Username | Password | Role |\n|---|---|---|\n"
        "| admin | admin123 | admin |\n| fc_manager | fc123 | Food Court manager |\n"
        "| hk_manager | hk123 | Housekeeping manager |\n| fm_manager | fm123 | Maintenance manager |\n"
        "| viewer | viewer123 | read-only |")


def sidebar_user() -> None:
    u = current_user()
    dept = f" · {config.DEPARTMENTS[u['department_code']]}" if u["department_code"] else ""
    st.sidebar.markdown(f"Signed in as **{u['username']}**  \n`{u['role']}`{dept}")
    if st.sidebar.button("Sign out"):
        st.session_state.pop("user", None)
        st.rerun()
    st.sidebar.caption("All data is synthetic (seed 42). 'Today' in the data is "
                       f"{config.HISTORY_END:%d %b %Y}.")


def synthetic_note() -> None:
    st.caption(f"⚠️ {config.SYNTHETIC_LABEL}")


def can_manage() -> bool:
    return current_user()["role"] in ("dept_manager", "admin")


# ====================================================================== cached data loaders

@st.cache_data(ttl=TTL, show_spinner=False)
def load_plan(offset: int = 0) -> pd.DataFrame:
    from inventory_ai.inventory.simulate import compute_plan, load_plan_inputs
    from inventory_ai.rag.documents import service_levels
    return compute_plan(load_plan_inputs(engine), service_levels(), plan_offset_days=offset)


@st.cache_data(ttl=TTL, show_spinner=False)
def load_forecasts() -> pd.DataFrame:
    return pd.read_sql("SELECT kind, item_id, date, p10, p50, p90, model_version FROM forecasts ORDER BY date",
                       engine, parse_dates=["date"])


@st.cache_data(ttl=TTL, show_spinner=False)
def load_table(sql: str, dates: tuple[str, ...] = ()) -> pd.DataFrame:
    return pd.read_sql(sql, engine, parse_dates=list(dates))


@st.cache_data(ttl=TTL, show_spinner=False)
def load_backtest() -> pd.DataFrame:
    """Backtest scores of the latest footfall and demand models."""
    df = pd.read_sql("SELECT * FROM backtest_results ORDER BY id", engine)
    latest = df.groupby("target")["model_version"].last()
    return df[df["model_version"].isin(latest)]


@st.cache_data(ttl=TTL, show_spinner=False)
def load_ranked(offset: int = 0) -> tuple[pd.DataFrame, dict]:
    from inventory_ai.inventory.priority import prioritise
    with Session(engine) as s:
        ranked, w = prioritise(s, load_plan(offset))
        s.commit()
    info = {"version": w.version, "source": w.source, "alpha": w.alpha,
            "weights": w.weights.to_dict(), "entropy": w.entropy, "learned": w.learned}
    return ranked, info


def dept_name(code: str) -> str:
    return config.DEPARTMENTS.get(code, code)
