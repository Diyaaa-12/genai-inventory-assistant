"""Tests for the REST API (api/main.py) with FastAPI's TestClient (no server needed).

Why this file exists: the API is the second door into the core. These tests check that
it keeps the same rules as the UI: login required, roles enforced, requests only PENDING,
a human decision with the value threshold, and everything in the audit log.
Runs on a COPY of data/inventory.db (needs `python scripts/seed.py` and `train.py` first).
"""
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_engine
from inventory_ai import config
from inventory_ai.auth import create_token, verify_token
from inventory_ai.db.models import Base
from inventory_ai.db.session import make_engine

DB_FILE = config.DATA_DIR / "inventory.db"
pytestmark = pytest.mark.skipif(not DB_FILE.exists(), reason="run scripts/seed.py and scripts/train.py first")


@pytest.fixture()
def client(tmp_path):
    copy = tmp_path / "inventory.db"
    shutil.copy(DB_FILE, copy)
    eng = make_engine(f"sqlite:///{copy.as_posix()}")
    Base.metadata.create_all(eng)
    app.dependency_overrides[get_engine] = lambda: eng
    yield TestClient(app)
    app.dependency_overrides.clear()
    eng.dispose()


def login(client, username, password):
    r = client.post("/auth/token", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


# ------------------------------------------------------------ tokens (no database)

def test_token_round_trip_and_tampering():
    token = create_token("fc_manager", "dept_manager", "FC", secret="s1")
    assert verify_token(token, secret="s1")["sub"] == "fc_manager"
    assert verify_token(token, secret="other-secret") is None           # wrong secret
    body, sig = token.split(".")
    forged = body[:-2] + ("AA" if body[-2:] != "AA" else "BB") + "." + sig
    assert verify_token(forged, secret="s1") is None                    # payload changed
    assert verify_token("not-a-token", secret="s1") is None
    expired = create_token("viewer", "viewer", None, secret="s1", hours=-1)
    assert verify_token(expired, secret="s1") is None


# ------------------------------------------------------------ auth

def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["items"] == 21


def test_endpoints_need_a_valid_token(client):
    assert client.get("/stock").status_code == 401
    assert client.get("/stock", headers={"Authorization": "Bearer junk"}).status_code == 401
    assert client.post("/auth/token", json={"username": "admin", "password": "wrong"}).status_code == 401


# ------------------------------------------------------------ read endpoints

def test_read_endpoints_return_tool_results(client):
    h = login(client, "viewer", "viewer123")
    stock = client.get("/stock", params={"department": "FC"}, headers=h).json()
    assert len(stock["items"]) == 7 and stock["synthetic_data"] is True
    fc = client.get("/forecast/FC02", params={"days": 7}, headers=h).json()
    assert len(fc["daily"]) == 7
    # Backward compatible: every field from before model_used is still there with the same meaning.
    assert {"sku", "name", "unit", "days", "total_p50", "peak_day", "daily", "model_version",
            "synthetic_data"} <= set(fc)
    assert fc["model_version"].startswith("demand_xgb_v") and fc["model_used"] == "XGBoost"
    assert client.get("/reorder/FC02", headers=h).json()["sku"] == "FC02"
    assert client.get("/shortages", headers=h).json()["shortages"]
    hits = client.get("/policies/search", params={"q": "Can a manager approve a request worth 40,000 rupees?"}, headers=h)
    assert hits.json()["results"][0]["doc_id"] == "POL-002"


def test_bad_input_gives_clear_errors(client):
    h = login(client, "viewer", "viewer123")
    assert client.get("/forecast/FC02", params={"days": 99}, headers=h).status_code == 422
    assert client.get("/reorder/NOPE99", headers=h).status_code == 400         # unknown item
    assert client.post("/tools/no_such_tool", json={}, headers=h).status_code == 404


def test_what_if_changes_the_plan(client):
    h = login(client, "viewer", "viewer123")
    r = client.post("/what-if", json={"attendance_pct": 20, "lead_time_delay_days": 2, "department": "FC"},
                    headers=h)
    assert r.status_code == 200, r.text
    rows = r.json()["items_needing_orders"]
    assert any(x["order_qty_whatif"] > x["order_qty_base"] for x in rows)


def test_generic_tool_endpoint_lists_only_allowed_tools(client):
    viewer = login(client, "viewer", "viewer123")
    names = {t["name"] for t in client.get("/tools", headers=viewer).json()}
    assert "get_stock" in names and "create_purchase_request" not in names
    assert client.post("/tools/get_lead_time", json={"sku": "FC01"}, headers=viewer).status_code == 200


# ------------------------------------------------------------ assistant

def test_ask_in_rule_based_mode_is_grounded(client):
    h = login(client, "viewer", "viewer123")
    r = client.post("/ask", json={"question": "Who has to approve an order worth 30,000 rupees?",
                                  "use_llm": False}, headers=h).json()
    assert r["mode"] == "rule_based" and "admin" in r["answer"]
    assert r["grounding"]["ungrounded_numbers"] == [] and r["grounding"]["unknown_citations"] == []


# ------------------------------------------------------------ approvals: the human-in-the-loop rules

def test_request_and_decision_follow_roles_and_threshold(client):
    viewer = login(client, "viewer", "viewer123")
    fc = login(client, "fc_manager", "fc123")
    hk = login(client, "hk_manager", "hk123")
    admin = login(client, "admin", "admin123")

    body = {"sku": "FC01", "quantity": 500, "reason": "Convention weekend packaging, test request"}
    assert client.post("/requests", json=body, headers=viewer).status_code == 403      # viewers cannot
    r = client.post("/requests", json=body, headers=fc)
    assert r.status_code == 201 and r.json()["status"] == "PENDING"
    rid = r.json()["request_id"]

    assert client.post(f"/requests/{rid}/decision", json={"approve": True}, headers=hk).status_code == 403
    assert client.post(f"/requests/{rid}/decision", json={"approve": False}, headers=fc).status_code == 403  # no reason
    ok = client.post(f"/requests/{rid}/decision", json={"approve": True}, headers=fc)
    assert ok.status_code == 200 and ok.json()["status"] == "APPROVED"
    assert client.post(f"/requests/{rid}/decision", json={"approve": True}, headers=fc).status_code == 403  # twice
    assert client.post("/requests/999999/decision", json={"approve": True}, headers=admin).status_code == 404

    # Above the POL-002 threshold only an admin may approve.
    big = client.post("/requests", json={**body, "quantity": 20000}, headers=fc).json()
    assert big["required_role"] == "admin"
    assert client.post(f"/requests/{big['request_id']}/decision", json={"approve": True},
                       headers=fc).status_code == 403
    assert client.post(f"/requests/{big['request_id']}/decision", json={"approve": True},
                       headers=admin).json()["status"] == "APPROVED"

    log = client.get("/audit", params={"limit": 20}, headers=admin).json()
    approved_ids = {e["details"]["request_id"] for e in log if e["action"] == "purchase_request_approved"}
    assert {rid, big["request_id"]} <= approved_ids
    assert client.get("/audit", headers=viewer).status_code == 403


def test_token_has_an_expiry(client):
    h = login(client, "viewer", "viewer123")
    payload = verify_token(h["Authorization"].split()[1])
    assert payload["exp"] - time.time() == pytest.approx(config.API_TOKEN_HOURS * 3600, abs=60)
