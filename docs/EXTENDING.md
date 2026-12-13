# Extending the project (exam-day recipes)

On exam day the examiner asks for a new feature. Each recipe below was **tried once on a copy of the
project on 9 Dec 2026**: the code shown is the code that ran, and the "Result" line is what it produced.
Recipes 4–7 were tried together on one copy, so recipe 7's numbers include recipe 5's retrained model.

## Before you start (2 minutes)

```powershell
$HOME\venvs\genai-inv\Scripts\Activate.ps1
git status                       # clean? then make a branch so you can undo everything
git switch -c exam-feature
pytest -q                        # 102 passed: you start from green
```

Rules that keep the change safe:
- Calculations go in `inventory_ai/`, layout goes in `app/views/`. Never compute in a page.
- The LLM never calculates: if the assistant must know something new, add a **tool** (recipe 1).
- Run `pytest -q` after every step. Commit when green.
- Undo everything: `git switch main` (then `git branch -D exam-feature`).

## Which recipe do I need?

| The examiner asks for… | Recipe |
|---|---|
| "The assistant should also answer X" / a new calculation the agents can use | 1. Add a tool |
| "Show X on a new screen" | 2. Add a page |
| "Change the service level / approval limit / a business rule" | 3. Change a policy rule |
| "Add a Parking (or Security, Retail…) department" | 4. Add a department |
| "Use another signal in the forecast (salary days, weather…)" | 5. Add a forecast feature |
| "Expose X over the API" | 6. Add an API endpoint |
| "Simulate a new scenario (promotion, price change…)" | 7. Add a what-if lever |
| "Load a new dataset" | Data upload page (CSV, validated); see the end of this file |

---

## 1. Add a tool (the agents and the API get it automatically)

**Files:** `inventory_ai/agents/tools.py` only. **Time:** ~10 minutes.

Example: "Which items hold too much stock?" using the existing `excess_inventory()` metric.

**Step 1.** An input model and a function, placed just above the `# ===... registration` line:

```python
class GetExcessIn(BaseModel):
    department: Dept | None = Field(None, description="FC, HK or FM; omit for all departments")


def get_excess_inventory(ctx: ToolContext, a: GetExcessIn) -> dict:
    """Items holding more stock than needed (above reorder point + one week of demand), with rupee value."""
    from inventory_ai.evaluation import excess_inventory
    dept = _check_department(ctx, a.department)        # respects a department agent's scope
    df = excess_inventory(_plan(ctx))                   # reuse tested code; never calculate in the LLM
    if dept:
        df = df[df["department_code"] == dept]
    df = df[df["excess_units"] > 0].sort_values("excess_value", ascending=False)
    return {"items": df[["sku", "name", "department_code", "available", "target_max", "excess_units",
                         "excess_value"]].round(1).to_dict(orient="records"),
            "total_excess_value": _r(df["excess_value"].sum(), 2), "synthetic_data": True}
```

**Step 2.** Register it, with one line next to the others:

```python
register(Tool("get_excess_inventory", get_excess_inventory.__doc__, GetExcessIn, get_excess_inventory))
```

**Step 3.** Give it to an agent: add `"get_excess_inventory"` to `COORDINATOR_TOOLS` (or to `DEPARTMENT_TOOLS`).

- The docstring becomes the description the LLM reads, so write it as an instruction.
- For a tool that changes data, add `allowed_roles=("dept_manager", "admin"), sensitive=True`. It must
  only create PENDING things.
- Optional: add a test in `tests/test_agents.py` that calls `execute(REGISTRY["get_excess_inventory"], {...}, ctx)`.

**Result (tried):**
- `execute(...)` returned `ok=True`. All departments together had Rs 2,193 of excess, all HK05 (25.8 units).
- `{"department": "XX"}` was refused with "Invalid arguments: department: Input should be 'FC', 'HK' or 'FM'".
- `POST /tools/get_excess_inventory` returned 200 with no API change, and `GET /tools` listed it.
- Agent and API tests: 30 passed.

## 2. Add a page

**Files:** a new `app/views/<name>.py`, one line in `app/streamlit_app.py`, the page count in
`tests/test_app.py`. **Time:** ~10 minutes.

**Step 1.** `app/views/suppliers.py`:

```python
"""Page 10 - Suppliers: how reliable each supplier is (quoted vs real lead time)."""
import streamlit as st

from app.common import load_table, page_header
from inventory_ai.forecasting.lead_time import lead_time_stats

page_header("Suppliers", "How reliable each supplier is: quoted vs real lead time.")

deliveries = load_table("SELECT * FROM deliveries", dates=("order_date", "delivered_date"))
suppliers = load_table("SELECT * FROM suppliers")
stats = lead_time_stats(deliveries, suppliers)
stats["late_by_days"] = (stats["mean"] - stats["quoted"]).round(2)   # average days later than promised
st.dataframe(stats.round(2), hide_index=True, width="stretch")
st.bar_chart(stats.set_index("name")["late_by_days"])
```

**Step 2.** In `app/streamlit_app.py`, add it to a group of `pages`:

```python
            st.Page(views / "suppliers.py", title="Suppliers", icon=":material/local_shipping:"),
```

**Step 3.** In `tests/test_app.py`, change `test_there_are_nine_pages` to expect 10.

- Use the cached loaders in `app/common.py` (`load_plan`, `load_forecasts`, `load_table`, `load_ranked`) so the
  page stays fast. After changing data, call `refresh()`.
- Start every page with `page_header(title, one-line purpose)` so all pages look the same. Icons use
  Material names, e.g. `:material/local_shipping:` (search at fonts.google.com/icons).
- Colours and fonts come from `.streamlit/config.toml`; do not add styling code to pages.
- Use `st.metric(..., border=True)` for numbers and `st.container(border=True)` for a card section.
- Restrict a page section by role with `can_manage()` or `current_user()["role"] == "admin"`.

**Result (tried):** `tests/test_app.py` 21 passed. The new page is rendered automatically as admin and as viewer.

## 3. Change a business rule (no code)

**Files:** one policy file in `inventory_ai/rag/policies/`. **Time:** 2 minutes.

Rules the code reads live in the `## Machine-readable rules` section:
- `POL-001`: `service_level.FC/HK/FM`
- `POL-002`: `approval.admin_threshold_inr`

Example: raise the Food Court service level to 99 %.

```text
version: 2.2                      # in the header: bump the version so citations show the new one
...
## Machine-readable rules
service_level.FC: 0.99
```

Also update the prose section that states 98 %, so the text the assistant quotes matches the number the planner uses.

**Result (tried):**

| FC02 Paper cups | Before (98 %) | After (99 %) |
|---|---|---|
| Safety stock | 2,955.3 | 3,347.5 |
| Reorder point | 10,109.9 | 10,502.1 |
| Order | 4,500 | 4,900 |

`retrieve_policy` returned POL-001 **v2.2** straight away: the Chroma index rebuilds itself when any policy file
changes (`corpus_fingerprint`). In the running UI, press **R** (rerun) or wait for the 5-minute cache.

Note: `tests/test_agents.py::test_policies_have_versions_and_rules` asserts 98 / 95 / 90 %, so update it.

**A new rule the code should read:**
1. Add a line `my_rule.name: 123` to a policy's rules section.
2. Read it with `documents.load_rules()["my_rule.name"]["value"]`, as `admin_threshold()` does.

**A new policy document:**
1. Copy any `POL-00x` file to `POL-011_<topic>.md`.
2. Keep the header fields (`doc_id`, `title`, `department` = FC, HK, FM or all, `version`, `effective_date`),
   and write `## ` sections.
3. It is searchable at once.
4. Add a labelled question to `rag/evaluation.py` so the RAG metric covers it.
5. Update the document count (10) in `test_policies_have_versions_and_rules`.

## 4. Add a department

**Files:** 5 files of code and data, then rebuild the data. **Time:** ~25 minutes, including the rebuild.

Example: Parking (`PK`). Replace names and numbers as needed.

**1.** `inventory_ai/config.py`:

```python
DEPARTMENTS = {"FC": "Food Court", "HK": "Housekeeping", "FM": "Facility Maintenance", "PK": "Parking"}
DEFAULT_SERVICE_LEVELS = {"FC": 0.98, "HK": 0.95, "FM": 0.90, "PK": 0.90}
```

Tool validation (`tools.Dept`) and chart colours (`charts.DEPT_COLOR`) follow `config.DEPARTMENTS`
automatically.

**2.** `inventory_ai/data/generate.py` needs a supplier, items, a record source, and a demand driver with its
noise level:

```python
    (6, "ParkSmart Supplies", "PK", 4, 0.20, 2),                     # in SUPPLIERS
    # in ITEMS: id, sku, name, dept, unit, rate, cost, pack, moq, supplier, criticality, event boost
    ItemSpec(22, "PK01", "Parking ticket rolls", "PK", "rolls", 0.9, 140.0, 10, 20, 6, 5, 1.20),
    ItemSpec(23, "PK02", "Traffic cones", "PK", "pcs", 0.05, 450.0, 1, 2, 6, 2, 1.50),
    ItemSpec(24, "PK03", "Barrier remote batteries", "PK", "packs", 0.3, 120.0, 5, 10, 6, 3, 1.00),
SOURCES = {..., "PK": "parking_office_log"}
driver_col = {..., "PK": ("turnover", 1000.0)}     # in simulate_usage: driven by visitors, rate per 1,000
gamma_k = {..., "PK": 10.0}                         # noise: lower = lumpier
```

The new department gets its own random stream (`ORIGINAL_DEPARTMENTS` in `generate()`), so **the existing
21 items' data does not change** and the convention demo keeps its numbers.

**3.** `inventory_ai/agents/departments.py`, one entry in `DEPARTMENT_AGENTS`:

```python
    "PK": {"name": "Parking Agent", "tool": "ask_parking_agent",
           "focus": "parking consumables (ticket rolls, traffic cones, barrier remote batteries); "
                    "demand rises with visitors and convention traffic"},
```

**4.** `inventory_ai/agents/coordinator.py`: keywords for the rule-based mode, in `KEYWORDS`:

```python
    "PK": ["parking", "ticket", "cone", "barrier"],
```

**5.** `inventory_ai/rag/policies/POL-001_service_levels.md`: add `service_level.PK: 0.90` to its rules, and
a sentence about Parking in the prose. Bump the version.

**6.** Rebuild the data and models (this deletes and recreates all tables, including requests and the audit log):

```powershell
python scripts/seed.py
python scripts/train.py
python scripts/make_decision_history.py
```

Optional:
- A demo manager in `auth.DEMO_USERS`: `("pk_manager", "pk123", "dept_manager", "PK")`.
- The Coordinator prompt's first sentence names three departments: add the new one.

**Result (tried):**
- Seed: 24 items, 17,520 usage rows. Training took 22 s.
- PK stock: PK01 96 available vs reorder point 78.9.
- The existing shortage list was unchanged: 11 items, FC02 still 4,500. `ask_parking_agent` exists.
- A Parking-scoped agent asking for FC01 was refused: "This agent is scoped to Parking and cannot access Food Court".
- `pytest`: 84 passed, 4 failed. All 4 assert the old size, so update them:

| Test | Asserts |
|---|---|
| `test_data.py::test_shape_two_years_three_departments` | 3 departments |
| `test_data.py::test_seed_fills_tables_and_index` | 15,330 usage rows |
| `test_api.py::test_health_is_public` | 21 items |
| `test_agents.py::test_policies_have_versions_and_rules` | the service-level dict |

- Expect small changes in other items' forecasts: the demand model is shared by all items, so new items change
  what it learns. In the trial, FM06 joined FM03 as an item where XGBoost does not beat the best baseline.

## 5. Add a forecasting feature

**Files:** `inventory_ai/forecasting/demand.py` (3 edits), then retrain. **Time:** ~10 minutes.

Example: salary days (the last 3 days of the month).

```python
FEATURES = [..., "month",
            "is_month_end",    # last 3 days of the month (salary days)
            ...]

# in build_training_frame(), after df["month"] = ...
df["is_month_end"] = (df["date"].dt.days_in_month - df["date"].dt.day < 3).astype(int)

# in forecast_recursive(), in the row dict, after "month": d.month,
"is_month_end": int(d.days_in_month - d.day < 3),
```

Then run `python scripts/train.py`. The feature must be computed **the same way** in training and forecasting,
and it may use only information known in advance (a calendar fact, or a lag of at least 7 days).

**Result (tried):**
- Training and the backtest ran. SHAP picked the feature up automatically; it uses `FEATURES`.
- Its importance was 0.0013 (mean |SHAP|), nearly zero. Correct: the synthetic data has no month-end effect,
  so the model learns to ignore it.
- `tests/test_forecasting.py`: 8 passed.

## 6. Add an API endpoint

**Files:** `api/main.py`. **Time:** 5 minutes. Every tool is already reachable at `POST /tools/{name}`; add a
named endpoint only when the examiner wants a nicer URL.

```python
@app.get("/lead-time/{sku}", tags=["inventory"])
def lead_time(sku: str, user: dict = Depends(current_user), engine: Engine = Depends(get_engine)) -> dict:
    """Supplier lead-time statistics for one item (quoted vs real)."""
    return run_tool("get_lead_time", {"sku": sku}, user, engine)
```

Going through `run_tool()` reuses the tool's validation, roles and scope, and the 404/403/422/400 error mapping.

**Result (tried):**
- `GET /lead-time/FC01` returned `{"supplier": "PackRight Disposables", "quoted_days": 5, "mean_days": 5.51,
  "std_days": 1.09, "p90_days": 7.0, "orders_observed": 53}`.
- Without a token it returned 401.
- It appears in `/docs` automatically.

## 7. Add a what-if lever

**Files:** `inventory_ai/inventory/simulate.py` (core), `inventory_ai/agents/tools.py` (so agents can use it),
`app/views/what_if.py` (slider). **Time:** ~20 minutes.

Example: extra demand for one department (a Food Court promotion).

**`simulate.py`.** Two fields on `WhatIf`, plus one condition and four lines in `run_what_if`:

```python
    extra_demand_pct: float = 0.0        # +15 = 15% more demand for extra_demand_department
    extra_demand_department: str | None = None   # e.g. "FC" for a food court promotion

# in changes_demand:
        ... or self.add_convention_start is not None or self.extra_demand_pct != 0)

# in run_what_if, right after: fc, footfall = scenario_forecasts(engine, s)
        if s.extra_demand_pct and s.extra_demand_department:
            ids = inp.items.loc[inp.items["department_code"] == s.extra_demand_department, "id"]
            rows = fc["item_id"].isin(ids)
            fc.loc[rows, ["p10", "p50", "p90"]] *= 1 + s.extra_demand_pct / 100   # scale the forecast band
```

**`tools.py`.** One field on `RunWhatIfIn`, and pass it through:

```python
    extra_demand_pct: float = Field(0, ge=-50, le=100, description="Extra demand % for the department above")

    res = run_what_if(ctx.engine, WhatIf(a.attendance_pct, a.lead_time_delay_days, a.convention_on, a.cinema_on,
                                         None, a.plan_offset_days, a.extra_demand_pct, dept), service_levels())
```

**`what_if.py`.** Two controls above the department filter, and the two new arguments added to `simulate()`
and its call:

```python
    c7, c8 = st.columns(2)
    extra_dept = c7.selectbox("Extra demand for department", [None, *config.DEPARTMENTS],
                              format_func=lambda d: "none" if d is None else dept_name(d))
    extra_pct = c8.slider("Extra demand (%)", 0, 50, 0, step=5, disabled=extra_dept is None)
    ...
    def simulate(attendance, delay, conv, cinema, add_conv, offset, extra_pct, extra_dept):
        r = run_what_if(engine, WhatIf(attendance, delay, conv, cinema, add_conv, offset, extra_pct, extra_dept),
                        service_levels())
    ...
    comp, base, plan, footfall = simulate(attendance, delay, conv, cinema, add_conv, offset, extra_pct, extra_dept)
```

**Result (tried):**
- `run_what_if` with `{"department": "FC", "extra_demand_pct": 30}`: FC02's order went from 4,200 to 7,000, and
  FC04 and FC01 now need orders (0 → 1,100 and 0 → 1,050).
- On the page, Food Court +30 % moved "Units to order" from 18,865 to 29,395 and the value from ₹191,525 to
  ₹228,115, with no errors. `tests/test_app.py` passed.
- These numbers come from the trial copy, where recipe 5 had retrained the model; on the normal data FC02's
  base order is 4,500.

---

## Loading a new dataset

Use the **Data upload** page (managers): usage CSV (`date, sku, quantity`) or inventory CSV
(`sku, on_hand, in_transit, as_of`).
- Every row is validated first (pydantic), then the table (unknown SKUs, duplicates). Nothing is written unless
  the whole file passes.
- After importing usage, an admin presses **Retrain** (or run `python scripts/train.py`) so the forecasts use it.
- New SKUs must exist in the item list first: that is recipe 4, step 2.

## Exam-day checklist

1. Branch, then run tests (green).
2. Make the change in the core first, then the tool, then the page.
3. Run tests, then click through the page in the browser (`streamlit run app/streamlit_app.py`).
4. Explain it: which file, which function, why there (the core vs. the UI rule).
5. If the assistant should use it, ask a question with the **Use the LLM** switch on (about 12,000 tokens) or off
   (rule-based mode only uses the tools it already knows).
