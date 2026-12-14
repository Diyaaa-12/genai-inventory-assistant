"""Smoke tests for the Streamlit pages.

Why this file exists: a page can break (a renamed column, a missing import)
without any core test failing. Streamlit's AppTest runs each page script
headlessly, as a signed-in admin and as a viewer, and fails if the page raises.
Pages run against a temporary COPY of the database with one purchase request
and audit entries added, so pages are tested with data, not only empty states.
Needs `python scripts/seed.py` and `python scripts/train.py` first (like the agent tests).
"""
import shutil
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from sqlalchemy import delete
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

import app.common
import inventory_ai.db.session as db_session
from inventory_ai import config
from inventory_ai.approvals import create_request
from inventory_ai.audit import log_event
from inventory_ai.db.models import Base, Item, PastForecast
from inventory_ai.db.session import make_engine

VIEWS = Path(__file__).resolve().parent.parent / "app" / "views"
PAGES = sorted(p.name for p in VIEWS.glob("*.py") if p.name != "__init__.py")
USERS = {
    "admin": {"username": "admin", "role": "admin", "department_code": None},
    "viewer": {"username": "viewer", "role": "viewer", "department_code": None},
}
DB_FILE = config.DATA_DIR / "inventory.db"


@pytest.fixture(scope="module", autouse=True)
def copied_db(tmp_path_factory):
    """Point the app at a copy of the database that has a pending request and audit entries."""
    copy = tmp_path_factory.mktemp("db") / "inventory.db"
    shutil.copy(DB_FILE, copy)
    eng = make_engine(f"sqlite:///{copy.as_posix()}")
    Base.metadata.create_all(eng)
    with Session(eng) as s:
        item = s.query(Item).first()
        create_request(s, item.id, 100, "admin", "smoke test")
        log_event(s, "admin", "smoke_test", {"note": "added by tests/test_app.py"})
        s.commit()
    # Pages do `from inventory_ai.db.session import engine` each run; app.common imported it once.
    saved = db_session.engine, app.common.engine
    db_session.engine = app.common.engine = eng
    st.cache_data.clear()
    yield eng
    db_session.engine, app.common.engine = saved
    st.cache_data.clear()
    eng.dispose()


@pytest.mark.parametrize("role", list(USERS))
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_error(page: str, role: str) -> None:
    at = AppTest.from_file(str(VIEWS / page), default_timeout=120)
    at.session_state["user"] = USERS[role]
    at.run()
    assert not at.exception, f"{page} as {role}: {[e.message for e in at.exception]}"


def test_past_forecast_tab_with_and_without_saved_rows(copied_db) -> None:
    """The graph needs past_forecasts rows; a database trained before that table must show a hint instead."""
    def forecasts_page() -> AppTest:
        st.cache_data.clear()
        at = AppTest.from_file(str(VIEWS / "forecasts.py"), default_timeout=120)
        at.session_state["user"] = USERS["viewer"]
        return at.run()

    with Session(copied_db) as s:
        s.execute(delete(PastForecast))
        s.commit()
    at = forecasts_page()
    assert not at.exception and any("No past forecasts saved" in i.value for i in at.info)

    with Session(copied_db) as s:      # two tested days: one 10% too high, one exactly right
        item = s.query(Item).first()
        for kind, item_id in (("footfall", None), ("demand", item.id)):
            for day, p50 in ((date(2026, 12, 6), 110), (date(2026, 12, 7), 100)):
                s.add(PastForecast(kind=kind, item_id=item_id, date=day, fold=1, actual=100, p10=90, p50=p50,
                                   p90=120, model_version="test"))
        sku = item.sku
        s.commit()
    at = forecasts_page()
    assert not at.exception
    assert next(m.value for m in at.metric if m.label == "Average error") == "5.0%"     # (10 + 0) / 200
    at.selectbox[[b.label for b in at.selectbox].index("Show")].select(sku).run()
    assert not at.exception and next(m.value for m in at.metric if m.label == "Average error") == "5.0%"


def test_past_data_page_filters_by_date() -> None:
    """Choosing one date must show that day's recorded value and nothing else."""
    at = AppTest.from_file(str(VIEWS / "past_data.py"), default_timeout=120)
    at.session_state["user"] = USERS["viewer"]
    at.run()
    day = date(2026, 12, 1)
    at.date_input[0].set_value((day, day)).run()
    assert not at.exception
    expected = pd.read_sql("SELECT total FROM footfall WHERE date = '2026-12-01'", app.common.engine).iloc[0, 0]
    assert next(m.value for m in at.metric if m.label == "Total") == f"{expected:,.0f} visitors"
    at.date_input[0].set_value((day,)).run()                     # only the start date picked so far
    assert not at.exception and any("end date" in i.value for i in at.info)


def test_there_are_ten_pages() -> None:
    assert len(PAGES) == 10, PAGES
