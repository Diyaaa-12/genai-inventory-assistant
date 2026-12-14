"""Shared helpers for every Streamlit page: first-run setup, login, page header, cached data.

Why this file exists: pages stay short and only do layout. All data comes from the
inventory_ai core through the cached loaders below. Caching (st.cache_data with a
5-minute TTL) means repeated page views do not hit the database again; after a
change (approval, upload, retrain) the cache is cleared with refresh().
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import inspect, select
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
    with st.spinner("First start: preparing data and training the models (about 1 minute on a laptop, up to 15 on the free cloud server)."):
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


DEMO_ACCOUNTS = [   # (username, password, role shown on the sign-in page): demo accounts only
    ("admin", "admin123", "Admin: approves any order"),
    ("fc_manager", "fc123", "Food Court manager"),
    ("hk_manager", "hk123", "Housekeeping manager"),
    ("fm_manager", "fm123", "Facility Maintenance manager"),
    ("viewer", "viewer123", "Read-only"),
]
FEATURES = [   # (Material icon, title, one line): what the app does, shown next to the sign-in form
    ("insights", "Event-aware forecasts", "footfall and item demand for the next 28 days, with a likely range"),
    ("inventory_2", "Reorder plan", "safety stock, reorder point and order quantity for every item"),
    ("smart_toy", "AI assistant", "answers with numbers from tools and cites the complex's policies"),
    ("verified_user", "Human approval", "the assistant only drafts requests; managers approve them"),
]


def login_page() -> None:
    left, right = st.columns([1.2, 1], gap="large", vertical_alignment="center")
    with left:
        st.badge("Mall · Food court · Cinema · Convention hall", icon=":material/apartment:")
        st.title("GenAI Inventory Assistant")
        st.markdown("Plan stock for **Food Court**, **Housekeeping** and **Facility Maintenance** around "
                    "conventions, film releases and festivals.")
        for icon, title, text in FEATURES:
            st.markdown(f":material/{icon}: **{title}**: {text}")
    with right:
        with st.form("login", border=True):
            st.subheader("Sign in")
            username = st.text_input("Username", placeholder="e.g. admin")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary", icon=":material/login:", width="stretch"):
                with Session(engine) as s:
                    user = authenticate(s, username.strip(), password)
                    if user:
                        st.session_state["user"] = {"username": user.username, "role": user.role,
                                                    "department_code": user.department_code}
                        st.rerun()
                st.error("Wrong username or password.")
        with st.expander("Demo accounts", icon=":material/key:"):
            st.dataframe(pd.DataFrame(DEMO_ACCOUNTS, columns=["Username", "Password", "Role"]),
                         hide_index=True, width="stretch")


ROLE_LABEL = {"admin": "Admin", "dept_manager": "Manager", "viewer": "Viewer"}


@st.cache_data(ttl=TTL, show_spinner=False)
def sidebar_status(role: str, department_code: str | None) -> dict:
    """Live numbers for the sidebar, scoped to what this user looks after.

    Managers see their own department; admins and viewers see the whole complex.
    'to_decide' counts only pending requests this user is allowed to approve (POL-002)."""
    plan = load_plan()
    if department_code:
        plan = plan[plan["department_code"] == department_code]
    pending = pd.read_sql("SELECT pr.required_role, i.department_code FROM purchase_requests pr "
                          "JOIN items i ON i.id = pr.item_id WHERE pr.status = 'PENDING'", engine)
    if role == "admin":
        to_decide = len(pending)
    elif role == "dept_manager":
        to_decide = int(((pending["department_code"] == department_code)
                         & (pending["required_role"] == "dept_manager")).sum())
    else:
        to_decide = 0
    events = pd.read_sql("SELECT date, name FROM calendar_events WHERE date > :d ORDER BY date LIMIT 1", engine,
                         params={"d": config.HISTORY_END.isoformat()}, parse_dates=["date"])
    next_event = None
    if len(events):
        e = events.iloc[0]
        next_event = {"name": e["name"].split(" (day")[0],
                      "days": (e["date"] - pd.Timestamp(config.HISTORY_END)).days}
    return {"below": int(plan["below_reorder_point"].sum()), "items": len(plan),
            "order_value": float(plan["order_value"].sum()), "pending": len(pending),
            "to_decide": to_decide, "next_event": next_event}


def approvals_title() -> str:
    """Menu label for the Approvals page, with a live count of requests waiting for this user."""
    u = current_user()
    n = sidebar_status(u["role"], u["department_code"])["to_decide"]
    return f"Approvals ({n})" if n else "Approvals"


def sidebar_user(approvals_page: st.Page | None = None) -> None:
    """Below the page menu: who is signed in, a live status panel for their scope, sign out."""
    u = current_user()
    status = sidebar_status(u["role"], u["department_code"])
    scope = config.DEPARTMENTS[u["department_code"]] if u["department_code"] else "All departments"
    with st.sidebar:
        st.markdown(f":material/account_circle: **{u['username']}**  \n{ROLE_LABEL.get(u['role'], u['role'])}"
                    f" · {scope}")

        with st.container(border=True):
            st.caption(f"**Today** · {scope}")
            if status["below"]:
                st.badge(f"{status['below']} of {status['items']} items below reorder point",
                         icon=":material/warning:", color="orange")
                st.caption(f"Recommended orders ₹{status['order_value']:,.0f}")
            else:
                st.badge("All items above reorder point", icon=":material/check_circle:", color="green")
            if u["role"] == "viewer":
                st.badge(f"{status['pending']} pending approvals", icon=":material/pending_actions:", color="gray")
            elif status["to_decide"] and approvals_page is not None:
                st.page_link(approvals_page, label=f"{status['to_decide']} waiting for your decision",
                             icon=":material/pending_actions:")
            else:
                st.badge("Nothing waiting for you", icon=":material/task_alt:", color="green")
            if status["next_event"]:
                ev, days = status["next_event"], status["next_event"]["days"]
                when = "tomorrow" if days == 1 else f"in {days} days"
                st.badge(f"{ev['name']} {when}", icon=":material/event:", color="blue")

        st.caption(f"Data as of {config.HISTORY_END:%d %b %Y}")
        if st.button("Sign out", icon=":material/logout:", width="stretch"):
            st.session_state.pop("user", None)
            st.rerun()


def page_header(title: str, subtitle: str) -> None:
    """The same header on every page: a title and one line saying what the page is for."""
    st.title(title)
    st.caption(subtitle)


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
def load_past_forecasts() -> pd.DataFrame:
    """Backtest day by day: what the models would have forecast, and what really happened.
    Empty on a database trained before this table existed (the page then asks for a retrain)."""
    if not inspect(engine).has_table("past_forecasts"):
        return pd.DataFrame(columns=["kind", "item_id", "date", "actual", "p10", "p50", "p90"])
    return pd.read_sql("SELECT kind, item_id, date, actual, p10, p50, p90 FROM past_forecasts ORDER BY date",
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
