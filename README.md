# GenAI Inventory Assistant

Inventory and demand planning for a multi-purpose commercial complex: a mall with a food court, a cinema and a
convention hall. It:
- forecasts demand, taking events into account
- recommends reorders
- answers questions with an AI assistant that cites the complex's policies

Every purchase still needs a human approval. Departments: Food Court (FC), Housekeeping (HK) and Facility
Maintenance (FM).

> **All data in this project is synthetic**, produced by `inventory_ai/data/generate.py` with a fixed seed (42).
> The accuracy numbers show that the pipeline works; they are not evidence about a real complex.

## Team

| Name | Roll number |
|---|---|
| Diya Maheshwari | 2400291520107 |
| Kartikey Jaiswal | 2400291520132 |
| Avinash Kumar | 2400291520079 |

**Teammates: start with [`CONTRIBUTING.md`](CONTRIBUTING.md)** (reading order, setup, how to make a change).

End-semester project. The approved proposal deck is `docs/reference/GenAI-Inventory-Assistant-Final.pptx`.

## Live app

**https://genai-inventory-assistant-dpbc8ahndequuthwahjorl.streamlit.app** (Streamlit Community Cloud)

- **Sign in** with a demo user (below). The app sleeps when unused. Waking it seeds and trains again, which
  took about 13 minutes on the free server, so open it at least 15 minutes before a demo.
- **Data resets** to the synthetic starting point after a restart.

Deploy settings: repository `Diyaaa-12/genai-inventory-assistant`, branch `main`, main file
`app/streamlit_app.py`, Python 3.11, and `GROQ_API_KEY = "..."` in Secrets. `app/streamlit_app.py` copies
top-level secrets into environment variables before `inventory_ai/config.py` reads them.

## What it does

| Feature | How | Where |
|---|---|---|
| Footfall forecast | Prophet with festivals, conventions and cinema releases as holidays | `inventory_ai/forecasting/footfall.py` |
| Item demand forecast, P10/P50/P90 | One global XGBoost model per quantile, driven by footfall, 28 days ahead | `forecasting/demand.py` |
| Honest accuracy | Walk-forward backtest (4 × 28 days) against seasonal-naive and 28-day-average baselines | `forecasting/backtest.py` |
| "Why this forecast?" | SHAP contributions per feature | `forecasting/explain.py` |
| Reorder plan | Lead-time demand, safety stock (demand + lead-time uncertainty), reorder point, pack sizes and MOQ, order-by date | `inventory/formulas.py`, `inventory/simulate.py` |
| What-if scenarios | Attendance, supplier delay, events on/off, plan date; no retraining | `inventory/simulate.py` |
| Shortage priority | Entropy weights blended with weights learned from past approve/reject decisions | `inventory/priority.py` |
| Policy search (RAG) | 10 versioned policy documents, ChromaDB embeddings, TF-IDF fallback | `inventory_ai/rag/` |
| AI assistant | Coordinator + 3 department agents, hand-written Plan → Act → Observe → Replan loop, 9 tools, number and citation checks, rule-based fallback | `inventory_ai/agents/` |
| Human approval | Requests are created PENDING. Managers approve their own department; orders above ₹25,000 need an admin | `inventory_ai/approvals.py` |
| Audit log | Append-only record of answers, requests, decisions, imports and retraining | `inventory_ai/audit.py` |
| UI | 9 Streamlit pages: Dashboard, Forecasts, What-if, Priority Weights, Assistant, Approvals, Evaluation, Audit Log, Data Upload | `app/` |
| REST API | FastAPI with token login, same tools and role checks as the agents | `api/main.py` |
| Scaling | Docker Compose: PostgreSQL, nginx round robin over N API containers; Locust load test | `docker-compose.yml`, `loadtest/` |

## Results (synthetic data)

| Measure | Result |
|---|---|
| Footfall WAPE | Prophet **5.8 %** vs 15.1 % (seasonal naive) |
| Item demand WAPE | XGBoost **20.4 %** vs 29.8 % (best baseline) |
| Items where XGBoost beats the best baseline | 20 of 21 |
| Policy retrieval | hit@1 **95 %**, hit@3 100 % (20 questions we wrote) |
| Load test | Docker: 3 API containers + PostgreSQL, 50 users: 19 requests/s, median 0.16 s, 0 failures |
| Tests | 102 pytest tests |

Details and limits: `docs/MODEL_RESULTS.md`, `docs/LOAD_TEST.md`, `docs/LIMITATIONS.md`.

## Quick start (Windows, PowerShell)

```powershell
py -3.11 -m venv $HOME\venvs\genai-inv     # keep the venv outside OneDrive or other synced folders
$HOME\venvs\genai-inv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env      # then put your GROQ_API_KEY and an API_SECRET in .env
python scripts/seed.py                      # synthetic data -> SQLite
python scripts/train.py                     # backtest, train, precompute 28-day forecasts (~1 min)
python scripts/make_decision_history.py     # 120 synthetic decisions for the learned weights
pytest -q
streamlit run app/streamlit_app.py          # http://127.0.0.1:8501
```

- `streamlit run` alone also works: on an empty database the app seeds and trains by itself.
- The key file must be called exactly `.env`. Windows Notepad may save it as `.env.txt`; rename it.
- Without a key, or when Groq fails, the Assistant uses its rule-based mode: the same tools in a fixed order.

**Groq free tier:**
- Limits: 8,000 tokens per minute and 200,000 per day.
- One multi-department LLM answer uses about 13,000 tokens, so the budget is roughly 15 answers per day.
- Turn "Use the LLM" off on the Assistant page to save tokens.
- The model is `openai/gpt-oss-120b`; set `GROQ_MODEL` in `.env` to change it.

## Demo users

| Username | Password | Role |
|---|---|---|
| admin | admin123 | admin (approves anything) |
| fc_manager | fc123 | Food Court manager |
| hk_manager | hk123 | Housekeeping manager |
| fm_manager | fm123 | Facility Maintenance manager |
| viewer | viewer123 | read-only |

These are demo passwords only; they are stored as salted PBKDF2 hashes.

**Demo scenario:** the Winter Business Convention, 18–20 Dec 2026, plus a cinema release on 18 Dec. Try the
Assistant with *"Which items need ordering before the convention?"*

## REST API

```powershell
uvicorn api.main:app --port 8000 --workers 4     # interactive docs: http://127.0.0.1:8000/docs
```

- **Log in** with `POST /auth/token` (`{"username": "viewer", "password": "viewer123"}`), then send
  `Authorization: Bearer <token>`.
- **Endpoints:**
  - `/stock`, `/forecast/{sku}`, `/reorder/{sku}`, `/shortages`
  - `/what-if`, `/policies/search`, `/ask`
  - `/requests` and `/requests/{id}/decision`
  - `/audit`
  - `/tools/{name}` for any registered tool
- **`API_SECRET`** in `.env` signs the tokens.

## Docker

```powershell
docker compose up --build                  # API http://localhost:8000 (via nginx), UI http://localhost:8501
docker compose up --build --scale api=3    # three API containers behind nginx
```

- **Database:** PostgreSQL. The one-off `init` service seeds it and trains the models on the first start (63 s on
  our laptop).
- **Setup:** needs `API_SECRET` in `.env`. The first build takes about 15 minutes (3.75 GB image).
- **Changing the number of API copies on a running stack:**
  1. `docker compose up -d --scale api=3 --no-recreate`
  2. `docker compose restart lb` (nginx reads the list of copies only when it starts)

## Load test

```powershell
python loadtest/run_matrix.py              # results in loadtest/results/, write-up in docs/LOAD_TEST.md
```

## Project structure

```text
inventory_ai/        core library, no UI code
  config.py          every path, date, seed and constant
  db/                SQLAlchemy tables, session, seeding
  data/              synthetic data generator, CSV import with validation
  forecasting/       Prophet, XGBoost, backtest, metrics, SHAP, nightly pipeline
  inventory/         formulas, reorder plan, what-if, priority weights
  rag/               policy documents, retriever, retrieval evaluation
  agents/            tool registry, agent loop, Groq client, department agents, coordinator, guardrails
  approvals.py, audit.py, auth.py, evaluation.py, bootstrap.py
app/                 Streamlit UI (layout only): streamlit_app.py, common.py, charts.py, views/ (9 pages)
api/main.py          FastAPI REST API
scripts/             command-line entry points (seed, train, decisions, bootstrap)
tests/               102 pytest tests
Dockerfile, docker-compose.yml, deploy/nginx.conf
loadtest/            Locust file and the run matrix
docs/                documentation (below)
```

## Documentation

**New to the project or working on it as a team? Start with [`CONTRIBUTING.md`](CONTRIBUTING.md).**

| File | Contents |
|---|---|
| `CONTRIBUTING.md` | How to set up, read the project, make a change on a branch, and the project rules |
| `docs/ARCHITECTURE.md` | Deck → code mapping, system / agent / forecasting diagrams, database ER diagram, security, deployment |
| `docs/CODE_WALKTHROUGH.md` | Every file in reading order, the functions to know, the tests, worked traces |
| `docs/EXTENDING.md` | Tested recipes for adding a tool, page, policy rule, department, forecast feature, endpoint, what-if lever |
| `docs/SCALING.md` | What we measured, the bottlenecks, and proposed (unbuilt) next steps |
| `docs/VIVA_PREP.md` | 111 likely viva questions with short answers and file references |
| `docs/MODEL_RESULTS.md` | Forecast accuracy, SHAP, retrieval accuracy |
| `docs/LOAD_TEST.md` | Locust results for local workers and the Docker stack |
| `docs/LIMITATIONS.md` | Every known limit and failure, phase by phase |
