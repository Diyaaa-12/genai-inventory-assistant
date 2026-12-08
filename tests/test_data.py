"""Phase 1 tests: synthetic data, CSV validation, seeding and password hashing."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import func, inspect, select
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.auth import authenticate, can_approve, hash_password, verify_password
from inventory_ai.data.csv_import import import_inventory, import_usage, known_skus, validate_csv
from inventory_ai.data.generate import generate
from inventory_ai.db.models import StockLevel, Usage, User
from inventory_ai.db.seed import seed_database
from inventory_ai.db.session import make_engine


@pytest.fixture(scope="module")
def data():
    return generate()


@pytest.fixture()
def engine(tmp_path, data):
    eng = make_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    seed_database(eng, data)
    return eng


# ------------------------------------------------------------ generator

def test_generator_is_reproducible(data):
    again = generate()
    pd.testing.assert_frame_equal(data.usage, again.usage)
    pd.testing.assert_frame_equal(data.footfall, again.footfall)


def test_shape_two_years_three_departments(data):
    assert len(data.footfall) == config.HISTORY_DAYS
    assert data.footfall["date"].max().date() == config.HISTORY_END
    assert data.items.groupby("department_code").size().to_dict() == {"FC": 7, "HK": 7, "FM": 7}
    assert len(data.usage) == config.HISTORY_DAYS * 21
    assert (data.usage["quantity"] >= 0).all()


def test_weekends_and_conventions_are_busier(data):
    ff = data.footfall.set_index("date")
    weekend = ff.index.day_of_week >= 5
    assert ff["total"][weekend].mean() > 1.2 * ff["total"][~weekend].mean()
    conv_days = set(data.calendar.query("kind == 'convention'")["date"])
    is_conv = ff.index.isin(conv_days)
    assert ff["total"][is_conv].mean() > 1.3 * ff["total"][~is_conv].mean()


def test_cinema_release_adds_evening_footfall(data):
    releases = set(data.calendar.query("kind == 'cinema_release'")["date"])
    ff = data.footfall.set_index("date")
    on_release = ff.index.isin(releases)
    assert (ff["cinema_evening"][on_release] > 0).all()


def test_demo_scenario_is_in_the_forecast_horizon(data):
    conv = data.calendar.query("kind == 'convention'")
    scenario = conv[conv["name"].str.startswith("Winter Business Convention 2026")]
    assert [d.date() for d in scenario["date"]] == [date(2026, 12, 18), date(2026, 12, 19), date(2026, 12, 20)]
    assert pd.Timestamp("2026-12-18") in set(data.calendar.query("kind == 'cinema_release'")["date"])


def test_deliveries_have_positive_lead_times(data):
    lead = (data.deliveries["delivered_date"] - data.deliveries["order_date"]).dt.days
    assert (lead >= 1).all()
    assert (data.deliveries["delivered_date"] <= pd.Timestamp(config.HISTORY_END)).all()


# ------------------------------------------------------------ CSV validation

SKUS = {"FC01", "HK01"}


def test_valid_usage_csv_passes():
    df = pd.DataFrame({"date": ["2026-12-01", "2026-12-02"], "sku": ["fc01", "FC01"], "quantity": [10, 0]})
    result = validate_csv(df, "usage", SKUS)
    assert result.ok, result.errors
    assert list(result.clean["sku"]) == ["FC01", "FC01"]


@pytest.mark.parametrize("df, expected", [
    (pd.DataFrame({"date": ["2026-12-01"], "sku": ["FC01"]}), "Missing required column"),
    (pd.DataFrame({"date": ["2026-12-01"], "sku": ["FC01"], "quantity": [-5]}), "Row 2, column 'quantity'"),
    (pd.DataFrame({"date": ["not a date"], "sku": ["FC01"], "quantity": [5]}), "Row 2, column 'date'"),
    (pd.DataFrame({"date": ["2026-12-01"], "sku": ["ZZ99"], "quantity": [5]}), "Unknown SKU"),
    (pd.DataFrame({"date": ["2026-12-01"] * 2, "sku": ["FC01"] * 2, "quantity": [5, 6]}), "duplicate"),
])
def test_bad_usage_csv_is_rejected(df, expected):
    result = validate_csv(df, "usage", SKUS)
    assert not result.ok
    assert any(expected in e for e in result.errors), result.errors


def test_import_writes_only_valid_files(engine):
    with Session(engine) as s:
        good = validate_csv(pd.DataFrame({"sku": ["FC01"], "on_hand": [123], "in_transit": [0],
                                          "as_of": ["2026-12-07"]}), "inventory", known_skus(s))
        assert good.ok
        import_inventory(s, good.clean)
        usage = validate_csv(pd.DataFrame({"date": ["2026-12-07"], "sku": ["FC01"], "quantity": [999]}),
                             "usage", known_skus(s))
        import_usage(s, usage.clean)
        s.commit()
        assert s.get(StockLevel, 1).on_hand == 123
        rows = s.scalars(select(Usage).where(Usage.item_id == 1, Usage.date == date(2026, 12, 7))).all()
        assert [r.quantity for r in rows] == [999]


# ------------------------------------------------------------ database + auth

def test_seed_fills_tables_and_index(engine):
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Usage)) == config.HISTORY_DAYS * 21
        assert s.scalar(select(func.count()).select_from(User)) == 5
    index_names = {ix["name"] for ix in inspect(engine).get_indexes("usage")}
    assert "ix_usage_item_date" in index_names


def test_passwords_are_hashed_and_checked(engine):
    h, salt = hash_password("secret")
    assert h != "secret" and verify_password("secret", h, salt) and not verify_password("wrong", h, salt)
    with Session(engine) as s:
        assert authenticate(s, "fc_manager", "fc123") is not None
        assert authenticate(s, "fc_manager", "wrong") is None
        stored = s.scalar(select(User).where(User.username == "admin"))
        assert "admin123" not in stored.password_hash


def test_role_checks(engine):
    with Session(engine) as s:
        fc = authenticate(s, "fc_manager", "fc123")
        admin = authenticate(s, "admin", "admin123")
        viewer = authenticate(s, "viewer", "viewer123")
        assert can_approve(fc, "FC") and not can_approve(fc, "HK")
        assert can_approve(admin, "FM")
        assert not can_approve(viewer, "FC")
