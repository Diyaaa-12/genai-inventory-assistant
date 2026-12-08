"""Locust load test for the REST API (api/main.py).

Why this file exists: the deck promises a system several departments use at once. This
simulates many users and measures response times and failures, so docs/LOAD_TEST.md can
report real numbers instead of claims.

Run (API must be running; use a COPY of the database, because the test writes requests):
    locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 60s --csv results

Each simulated user logs in ONCE (password hashing is deliberately slow), then repeats
tasks chosen by weight: mostly reads (like a dashboard), some policy searches and rule-based
assistant questions, a few what-if runs, and occasionally a manager creates a PENDING request.
The LLM is never called (use_llm=false): the free Groq tier allows ~15 answers a day, and an
LLM answer measures Groq's speed, not ours.
"""
from __future__ import annotations

import random

from locust import HttpUser, between, task

SKUS = [f"{d}{i:02d}" for d in ("FC", "HK", "FM") for i in range(1, 8)]
USERS = [("viewer", "viewer123"), ("fc_manager", "fc123"), ("hk_manager", "hk123"), ("fm_manager", "fm123")]
QUESTIONS = [
    "Who has to approve an order worth 30,000 rupees?",
    "Food court stock looks low for the convention weekend. What should we order?",
    "Which housekeeping items must never run out, and are any of them short?",
    "What if attendance is 20% higher and suppliers are 2 days late?",
]


class InventoryUser(HttpUser):
    wait_time = between(1, 3)          # think time between clicks, like a person

    def on_start(self) -> None:
        self.username, password = random.choice(USERS)
        r = self.client.post("/auth/token", json={"username": self.username, "password": password})
        self.client.headers["Authorization"] = f"Bearer {r.json()['access_token']}"

    # ------------------------------------------------------------ reads (most traffic)
    @task(5)
    def stock(self) -> None:
        self.client.get("/stock", params={"department": random.choice(["FC", "HK", "FM"])}, name="/stock")

    @task(4)
    def forecast(self) -> None:
        self.client.get(f"/forecast/{random.choice(SKUS)}", params={"days": 14}, name="/forecast/[sku]")

    @task(3)
    def reorder(self) -> None:
        self.client.get(f"/reorder/{random.choice(SKUS)}", name="/reorder/[sku]")

    @task(3)
    def shortages(self) -> None:
        self.client.get("/shortages", name="/shortages")

    @task(2)
    def policies(self) -> None:
        self.client.get("/policies/search", params={"q": random.choice(QUESTIONS)}, name="/policies/search")

    # ------------------------------------------------------------ heavier work
    @task(2)
    def ask_rule_based(self) -> None:
        self.client.post("/ask", json={"question": random.choice(QUESTIONS), "use_llm": False}, name="/ask")

    @task(1)
    def what_if(self) -> None:
        self.client.post("/what-if", json={"attendance_pct": random.choice([-10, 10, 20, 30]),
                                           "lead_time_delay_days": random.choice([0, 1, 2])}, name="/what-if")

    # ------------------------------------------------------------ writes (rare, managers only)
    @task(1)
    def create_request(self) -> None:
        if self.username == "viewer":
            return
        dept = {"fc_manager": "FC", "hk_manager": "HK", "fm_manager": "FM"}[self.username]
        self.client.post("/requests", json={"sku": f"{dept}0{random.randint(1, 7)}", "quantity": 10,
                                            "reason": "Load test request (synthetic)"}, name="/requests")
