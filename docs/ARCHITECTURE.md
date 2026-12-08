# Architecture

How the GenAI Inventory Assistant is built, and why. All data is **synthetic** (seed 42).
Every diagram below is drawn from the code as it is, not from the plan.

## 1. In one paragraph

A pure-Python core package, `inventory_ai`, holds every calculation: synthetic data, the database,
forecasting (Prophet for footfall, XGBoost P10/P50/P90 for item demand), the inventory formulas from
slides 5–6, shortage-priority weights, policy retrieval (RAG), the tool registry and the agents. Two thin
front ends use that same core: a **Streamlit** app (9 pages, what users see, deployed on Streamlit Cloud)
and a **FastAPI** REST API (for other systems, Docker and the load test). Heavy work (training, 28-day
forecasts) runs once in a **batch job** and is stored in the database, so a page view never trains a model.
The LLM (Groq) never calculates a number: it decides which **tool** to call, and every number in its answer is
checked against the tool results before the user sees it. Nothing is ever ordered automatically: the assistant
can only create a **PENDING** request that a human with the right role must approve.

## 2. The deck, mapped to the code

| Deck slide | Promise | Where it lives |
|---|---|---|
| 2 – Problem | Three separate departmental records | `usage.source` records which system a row came from (`food_court_stock_sheet`, `housekeeping_counts`, `maintenance_work_orders`); one shared database joins them |
| 3 – Scenario | Convention + weekend + cinema release | `data/generate.py` (convention 18–20 Dec 2026, release 18 Dec); Prophet holidays in `forecasting/footfall.py` |
| 4 – Architecture | Coordinator + 3 department agents, shared data layer, RAG, forecasting tools kept separate from the LLM, approval gate, Plan→Act→Observe→Replan | `agents/coordinator.py`, `agents/departments.py`, `db/models.py`, `rag/`, `forecasting/` (no LLM imports), `approvals.py`, `agents/loop.py` |
| 4 – Tool trace | stock low → forecast → policy (RAG) → what-if → coordinator review → approval request | `rule_based_answer()` in `coordinator.py` calls tools in exactly this order; the LLM chooses its own order |
| 5 – Numbers | RP = daily demand × lead time + SS; FC 1,900 → 3,022, order 1,422 | `inventory/formulas.py`, `inventory/simulate.py::manual_what_if`; `tests/test_inventory.py` reproduces the slide exactly |
| 6 – Decision logic | LTD, SS, available, order qty, order-by date, ranking | one function each in `inventory/formulas.py`; ranking in `inventory/priority.py` |
| 6 – Challenges | Validate records, backtesting + ranges, versioned policies, role-based access + scoped tools, grounded retrieval + tool validation | `data/csv_import.py`; `forecasting/backtest.py` + P10–P90; policy headers + Git; `auth.py` + `ToolContext.scope_department`; `agents/guardrails.py` + `tools.execute()` |
| 7 – Metrics | WAPE, stockout days, excess inventory, RAG accuracy, approval/override rate | `forecasting/metrics.py`, `evaluation.py`, `rag/evaluation.py`, `approvals.approval_stats`; shown on the Evaluation page |
| 8 – Summary | Audit logging | `audit.py` (append-only; no update or delete function exists) |

## 3. System overview

```mermaid
flowchart LR
    subgraph Users
        M[Department managers]
        A[Admin / Operations Head]
        V[Viewer]
        S[Other systems]
    end

    subgraph FrontEnds["Front ends (layout and HTTP only)"]
        UI["Streamlit app<br/>app/ (9 pages + login)"]
        API["FastAPI REST API<br/>api/main.py"]
    end

    subgraph Core["inventory_ai (all logic)"]
        AG["Agents<br/>coordinator + 3 departments"]
        TL["Tool registry<br/>agents/tools.py"]
        INV["Inventory formulas,<br/>what-if, priority"]
        FC["Forecasting<br/>Prophet + XGBoost"]
        RAG["Policy RAG<br/>Chroma / TF-IDF"]
        APR["Approvals + audit + auth"]
    end

    DB[("Database<br/>SQLite or PostgreSQL")]
    FILES[["models/ (model files)<br/>rag/policies/*.md"]]
    GROQ(("Groq LLM<br/>openai/gpt-oss-120b"))
    JOB["Batch job<br/>scripts/train.py"]

    M & A & V --> UI
    S --> API
    UI --> AG & INV & APR
    API --> TL & AG & APR
    AG <--> GROQ
    AG --> TL
    TL --> INV & RAG & APR
    INV --> FC
    INV & APR & TL --> DB
    RAG --> FILES
    JOB --> FC --> DB
    JOB --> FILES
```

**Three rules hold the design together**

1. **The core has no UI code, and the UI has no calculations.** Pages in `app/views/` only lay out what
   `inventory_ai` returns. The same numbers appear in the UI, the API and the assistant's answers.
2. **The LLM never calculates.** It picks tools; tools run tested Python. The guardrail checks every number.
3. **Training is a batch job, not a page load.** `scripts/train.py` writes forecasts to the `forecasts` table;
   the UI and API only read it.

## 4. The agents

```mermaid
flowchart TB
    Q["User question"] --> CO

    subgraph CO["Inventory Coordinator Agent (max 8 steps)"]
        direction TB
        P1[Plan] --> A1[Act] --> O1[Observe] --> R1[Replan]
        R1 --> P1
    end

    CO -->|ask_food_court_agent| FCA["Food Court Agent<br/>scope: FC only, max 4 steps"]
    CO -->|ask_housekeeping_agent| HKA["Housekeeping Agent<br/>scope: HK only"]
    CO -->|ask_facility_maintenance_agent| FMA["Facility Maintenance Agent<br/>scope: FM only"]

    FCA & HKA & FMA --> DT["Department tools:<br/>get_stock, get_forecast, get_lead_time,<br/>compute_reorder, retrieve_policy, run_what_if"]
    CO --> CT["Coordinator tools:<br/>rank_shortages, run_what_if, retrieve_policy,<br/>compute_reorder, create_purchase_request, get_audit_log"]

    CT -->|create_purchase_request| PR["PENDING purchase request"]
    PR --> H{"Human approves?<br/>role + Rs 25,000 threshold (POL-002)"}
    H -->|approve / reject + reason| DEC["APPROVED / REJECTED<br/>+ decision saved for learned weights"]

    CO --> G["Guardrails: every number and every<br/>policy citation checked"] --> ANS["Answer + trace + sources"]
```

- **Delegation is literal.** A department agent is the same loop (`run_agent`) with its own prompt and only its
  scoped tools. The Coordinator reaches it through a tool (`make_delegate_tool`), so "findings flow through the
  coordinator" (slide 4) can be seen in the trace (depth 1 = department agent).
- **Scope is enforced in code, not only in the prompt.** A department agent runs with
  `ToolContext.scope_department`; `_check_department` refuses any other department's item or code
  ("This agent is scoped to Food Court and cannot access Housekeeping").
- **Fallback.** With no Groq key, the LLM switched off, or any Groq failure (rate limit, daily limit, 404), `ask()`
  runs `rule_based_answer()`: the same tools in the deck's order, with the answer built from their results.

### One question, step by step

```mermaid
sequenceDiagram
    autonumber
    actor U as Manager
    participant UI as Assistant page
    participant C as coordinator.ask()
    participant L as run_agent (loop.py)
    participant G as Groq
    participant D as Food Court Agent
    participant T as tools.execute()
    participant DB as Database
    participant GR as guardrails

    U->>UI: "Food court stock looks low for the convention. What should we order?"
    UI->>C: ask(question, user, role)
    C->>L: Coordinator prompt + tool schemas
    L->>G: messages + tools (PLAN)
    G-->>L: tool call ask_food_court_agent
    L->>D: run_agent(scope = FC, max 4 steps)
    D->>G: department prompt + department tools
    G-->>D: get_stock(department = FC)
    D->>T: validate args, check role and scope
    T->>DB: read plan inputs
    T-->>D: result (full output kept, a compacted copy goes to the LLM)
    D->>G: observe, replan
    G-->>D: final department answer
    D-->>L: {agent, answer, tools_used}
    L->>G: observe, replan
    G-->>L: final answer text
    L-->>C: answer + trace + tool results
    C->>GR: check numbers and citations against tool outputs
    C->>DB: audit_log "assistant_answer"
    C-->>UI: answer, trace, sources, grounding report
    UI-->>U: answer with checks shown
```

## 5. Forecasting and planning pipeline

```mermaid
flowchart LR
    subgraph Batch["scripts/train.py (run nightly; about 20–60 s)"]
        H["load_history()"] --> BT["Walk-forward backtest<br/>4 folds × 28 days<br/>vs seasonal naive, MA-28"]
        BT --> BR[("backtest_results<br/>WAPE, bias, coverage,<br/>sigma_d per item")]
        H --> PF["Prophet on all footfall<br/>(holidays: festivals,<br/>convention days, releases)"]
        PF --> FF["28-day footfall<br/>P10 / P50 / P90"]
        PF --> COMP[["components.csv<br/>+ event effects"]]
        H --> XG["XGBoost P10 / P50 / P90<br/>one global model, 21 items"]
        FF --> REC["Recursive 28-day forecast<br/>(P50 fills later lags)"]
        XG --> REC
        REC --> FT[("forecasts<br/>28 footfall rows<br/>+ 588 item rows")]
        XG --> MF[["models/demand_xgb_vN_date/<br/>p10/p50/p90.json, meta.json"]]
    end

    subgraph Online["On demand (UI, API, tools)"]
        FT --> PLAN["compute_plan()<br/>LTD, SS, RP, order qty,<br/>order-by, days of cover"]
        BR -->|sigma_d| PLAN
        LT["lead_time_stats()<br/>from deliveries"] --> PLAN
        POL["POL-001 service levels"] --> PLAN
        PLAN --> PRI["prioritise()<br/>entropy + learned weights"]
        COMP --> WI["What-if: rebuild footfall,<br/>re-run XGBoost (no retraining)"]
        WI --> PLAN
    end
```

- **Why two models.** Footfall is one time series with weekly/yearly patterns and known events: Prophet's
  strength, and its components can be plotted and edited (the what-if switches events on and off by subtracting
  or adding their learned effect). Item demand depends on many tabular features (footfall, weekday, events,
  recent usage): gradient-boosted trees' strength. One **global** model learns from all items at once.
- **Why quantiles.** Three XGBoost models with the pinball loss (`reg:quantileerror`) give P10, P50, P90. P50
  feeds lead-time demand; P10–P90 is the confidence range promised on slide 6.
- **Why σd comes from the backtest.** Safety stock needs the size of real forecast errors. The backtest measures
  them on days the model never saw; the band width is too narrow to use (73 % coverage, see LIMITATIONS.md).

## 6. Data model (ER diagram)

16 tables, defined in `inventory_ai/db/models.py`. Solid lines are foreign keys. Dotted lines are links by a
version name or an id stored as plain text (no foreign key), so old versions stay readable after retraining.

```mermaid
erDiagram
    departments ||--o{ suppliers : "supplies"
    departments ||--o{ items : "owns"
    suppliers ||--o{ items : "sells"
    suppliers ||--o{ deliveries : "delivered"
    items ||--o{ deliveries : "in"
    items ||--o{ usage : "used per day"
    items ||--|| stock_levels : "current stock"
    items ||--o{ forecasts : "demand forecast"
    items ||--o{ purchase_requests : "requested"
    items ||--o{ decisions : "decided"
    purchase_requests |o..o| decisions : "decision as training row"
    model_versions |o..o{ forecasts : "model_version"
    model_versions |o..o{ backtest_results : "model_version"
    weight_sets |o..o{ purchase_requests : "weights_version"
    departments |o..o{ users : "department_code (managers)"

    departments {
        string code PK "FC, HK, FM"
        string name
    }
    suppliers {
        int id PK
        string name UK
        string department_code FK
        int quoted_lead_time_days
    }
    items {
        int id PK
        string sku UK "FC01..FM07"
        string name
        string department_code FK
        string unit
        float unit_cost
        int pack_size
        int moq
        int supplier_id FK
        int criticality "1 to 5"
        float stockout_penalty
    }
    calendar_events {
        int id PK
        date date
        string kind "festival, convention, cinema_release"
        string name
    }
    footfall {
        date date PK
        int total
        int cinema_evening
    }
    usage {
        int id PK
        int item_id FK
        date date
        float quantity
        string source "which department system"
    }
    stock_levels {
        int item_id PK, FK
        float on_hand
        float in_transit
        date as_of
    }
    deliveries {
        int id PK
        int supplier_id FK
        int item_id FK
        date order_date
        date delivered_date
        float quantity
    }
    users {
        int id PK
        string username UK
        string password_hash "PBKDF2-SHA256"
        string salt
        string role "viewer, dept_manager, admin"
        string department_code
    }
    audit_log {
        int id PK
        datetime ts
        string username
        string action
        text details "JSON"
        string weights_version
        string model_version
    }
    model_versions {
        int id PK
        string name
        string version UK
        datetime trained_at
        date train_end
        string path
        text params "JSON"
    }
    forecasts {
        int id PK
        string kind "footfall or demand"
        int item_id FK "null for footfall"
        date date
        float p10
        float p50
        float p90
        string model_version
        datetime created_at
    }
    backtest_results {
        int id PK
        string model_version
        string target
        string level "overall, department, item"
        string key
        string method
        float wape
        float bias
        int n_points
        float sigma_error
        float interval_coverage
    }
    weight_sets {
        int id PK
        string version UK
        string source "entropy, blended, learned"
        text weights "JSON"
        float alpha
        int n_decisions
        text details "JSON"
        datetime created_at
    }
    decisions {
        int id PK
        int item_id FK
        datetime decided_at
        string decided_by
        bool approved
        float shortage_ratio
        float urgency
        float criticality
        float stockout_cost
        int purchase_request_id
        bool synthetic
    }
    purchase_requests {
        int id PK
        int item_id FK
        float quantity
        float unit_cost
        float total_value
        string status "PENDING, APPROVED, REJECTED"
        string required_role
        text reason
        string source "agent or manual"
        string created_by
        datetime created_at
        text criteria "JSON snapshot"
        string weights_version
        string model_version
        string decided_by
        datetime decided_at
        text decision_reason
    }
```

Row counts after `scripts/seed.py` + `scripts/train.py` + `scripts/make_decision_history.py` (checked in
PostgreSQL on 9 Dec 2026): departments 3, suppliers 5, items 21, calendar_events 104, footfall 730,
usage 15,330, deliveries 1,091, stock_levels 21, users 5, forecasts 616 (28 + 21 × 28), backtest_results 78,
decisions 120 (synthetic), model_versions 2 per training run.

Indexes exist where the app filters: `usage (item_id, date)` (unique), `forecasts (kind, item_id, date)`,
`calendar_events.date`, `audit_log.ts`, `purchase_requests.status`, `items.department_code`.

## 7. Approval and security model

| Role | Can see | Can create requests | Can approve | Data upload |
|---|---|---|---|---|
| `viewer` | all 9 pages | no | no | no |
| `dept_manager` | all 9 pages | own department only | own department, up to Rs 25,000 per request | import CSV |
| `admin` | all 9 pages | any department | any request, including above Rs 25,000 | import CSV + retrain |

One inconsistency to know about: the **Audit log page** in the UI is open to every signed-in role, but the API's
`GET /audit` and the agents' `get_audit_log` tool are limited to managers and admins.

- The threshold is not in the code: `approvals.create_request` reads `approval.admin_threshold_inr: 25000` from
  the "Machine-readable rules" section of `POL-002`. Change the policy file and the rule changes.
- A rejection needs a written reason (POL-002). Every create/approve/reject writes an audit entry with the forecast
  model version and the priority-weights version used.
- Passwords: salted PBKDF2-SHA256, 200,000 iterations, constant-time comparison (`auth.py`).
- API: stateless HMAC-SHA256 signed tokens (8 hours), so any copy behind the load balancer can check them.
- Secrets live only in `.env` / Streamlit Secrets (`GROQ_API_KEY`, `API_SECRET`); `.gitignore` blocks `.env*`.

## 8. Deployment

```mermaid
flowchart TB
    subgraph Cloud["Streamlit Community Cloud (the live demo)"]
        SC["One Streamlit process<br/>imports inventory_ai directly<br/>SQLite on local disk"]
        SC -->|first start: seed + train ~1 min| SC
    end

    subgraph Compose["docker compose up --scale api=3 (tested 9 Dec 2026)"]
        LB["nginx :8000<br/>round robin"] --> A1["api 1<br/>uvicorn ×2"] & A2["api 2<br/>uvicorn ×2"] & A3["api 3<br/>uvicorn ×2"]
        A1 & A2 & A3 --> PG[("PostgreSQL 16")]
        INIT["init (one-off)<br/>bootstrap: seed + train"] --> PG
        UI2["ui :8501<br/>Streamlit"] --> PG
    end

    G(("Groq API")) <--> SC & A1 & A2 & A3
```

- **Why the UI does not call the API.** Streamlit Community Cloud hosts only the Streamlit process, so the app
  imports the core directly. The API exposes the same core for Docker, other systems and the load test; nothing is
  written twice.
- **One environment variable picks the database.** `DATABASE_URL` (SQLite by default, PostgreSQL in Docker); the
  SQLAlchemy models are the same.

## 9. Design decisions (what we chose, and what we did not)

| Decision | Why | Not chosen, and why |
|---|---|---|
| Hand-written agent loop (`loop.py`, ~100 lines) | Every step is visible and explainable in the viva; easy to add guardrails | LangChain / CrewAI: hidden prompts and control flow, more to justify |
| Tools return numbers; the LLM explains | LLMs are unreliable at arithmetic; tool code is tested | Letting the LLM compute reorder points |
| Prophet for footfall | Weekly/yearly seasonality + holidays + plottable components | ARIMA: no easy holiday effects; LSTM: too little data (730 days) |
| One global XGBoost, quantile loss | Learns shared patterns; scales to many SKUs; gives P10/P50/P90 | 21 separate models; a single point forecast |
| Walk-forward backtest with baselines | A model must beat simple methods on unseen days | Random train/test split (leaks the future) |
| Lead time by statistics | ~50 orders per supplier, no features explaining delay | An ML model that would learn noise |
| Entropy + learned weights | Objective at cold start, then adapts to managers' decisions | AHP (subjective pairwise judgements), fixed weights |
| Chroma + local embeddings, TF-IDF fallback | Meaning-based search, no paid API, still works offline | A hosted vector DB (cost, another account) |
| Policies as Markdown with headers | Anyone can edit; Git keeps the history; rules read by code | Rules typed into Python |
| SQLAlchemy + `DATABASE_URL` | SQLite for the demo, PostgreSQL for scale, same code | Two database layers |
| PENDING requests only | The deck's approval gate; the assistant cannot spend money | Auto-ordering |
