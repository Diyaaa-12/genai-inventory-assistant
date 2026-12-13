# Code walkthrough

Read the code in this order: each file only uses files above it. Each entry says what the file does, why it
exists, and the functions to know. Line counts are from 9 Dec 2026 (about 6,500 lines of Python in total,
including tests). Every file starts with a docstring explaining its purpose: read that first.

## Reading order at a glance

| # | Area | Files | Lines |
|---|---|---|---|
| 1 | Settings | `inventory_ai/config.py` | 71 |
| 2 | Database | `db/models.py`, `db/session.py`, `db/seed.py` | 361 |
| 3 | Synthetic data + CSV import | `data/generate.py`, `data/csv_import.py` | 527 |
| 4 | Users and roles | `auth.py` | 96 |
| 5 | Forecasting | `forecasting/*.py` (9 files) | 758 |
| 6 | Inventory formulas, plan, what-if, priority | `inventory/*.py` | 596 |
| 7 | Policies and RAG | `rag/*.py` + `rag/policies/*.md` | 283 |
| 8 | Approvals, audit, evaluation, bootstrap | `approvals.py`, `audit.py`, `evaluation.py`, `bootstrap.py` | 283 |
| 9 | Tools and agents | `agents/*.py` (6 files) | 1,035 |
| 10 | Streamlit UI | `app/` | 984 |
| 11 | REST API | `api/main.py` | 261 |
| 12 | Scripts, Docker, load test | `scripts/`, `Dockerfile`, `docker-compose.yml`, `deploy/`, `loadtest/` | |
| 13 | Tests | `tests/` (102 tests) | 978 |

---

## 1. `inventory_ai/config.py`: one place for every setting

Paths, the database URL, dates, seed, departments, service-level fallbacks, the Groq model and the API secret.

- `DATABASE_URL`: from the environment; default `sqlite:///data/inventory.db`. A relative SQLite path is made
  absolute against the project root, so the app works from any folder.
- `HISTORY_END = 2026-12-07` ("today" in the demo), `HISTORY_DAYS = 730`, `FORECAST_HORIZON_DAYS = 28`,
  `RANDOM_SEED = 42`.
- `DEPARTMENTS = {"FC": ..., "HK": ..., "FM": ...}`: the codes used everywhere. Tool argument validation
  (`tools.Dept`) and chart colours (`charts.DEPT_COLOR`) are built from this dict.
- `GROQ_MODEL`: default `openai/gpt-oss-120b`, because `llama-3.3-70b-versatile` returns 404 now.
- `AGENT_MAX_STEPS = 8`, `API_TOKEN_HOURS = 8`.

## 2. Database layer

**`db/models.py`**: 16 SQLAlchemy ORM classes, one per table (ER diagram in ARCHITECTURE.md §6). Note
`UniqueConstraint("item_id", "date")` on `usage` (one usage row per item per day) and the composite index on
`forecasts (kind, item_id, date)` (the query every page runs).

**`db/session.py`**:
- `make_engine(url)`: SQLite gets `check_same_thread=False` (Streamlit uses threads) and a 30 s busy timeout
  (a second writer waits instead of failing).
- `init_db()`: `Base.metadata.create_all`.
- `get_session()`: a context-managed session.

**`db/seed.py`**: `seed_database(engine, data)` drops and recreates all tables, then bulk-inserts the generated
data and the 5 demo users. `export_csvs()` writes CSV copies to `data/synthetic/`.

## 3. Synthetic data

**`data/generate.py`** encodes slide 3's causal chain: **calendar → footfall → department drivers → item usage**.
- `SUPPLIERS` (5) and `ITEMS` (21 `ItemSpec`s: rate, cost, pack size, MOQ, supplier, criticality, event boost).
- `build_calendar()`: festivals (with "Diwali shopping" days), a 3-day trade convention every 45–75 days,
  cinema releases on about 1 Friday in 3, plus the demo convention 18–20 Dec 2026 and the release on 18 Dec.
- `calendar_flags()`: one row per date: festival effect, `convention_day` (0, or 1–3), `cinema_day` (0, or 1–3).
- `simulate_footfall()`: `base 9,800 × growth 6%/yr × weekday × yearly × festival × convention × lognormal
  noise + cinema evening visitors` (2,600 / 1,800 / 1,300 over the opening weekend).
- `department_drivers()`: covers = 38 % of daytime visitors + 55 % of cinema-goers; turnover = visitors
  (+15 % on convention days); equipment hours = 320 + 0.022 × visitors (+90 on convention days).
- `simulate_usage()`: `rate × driver × event boost`, with Gamma-Poisson noise (whole numbers, realistic spread;
  maintenance is lumpier).
- `simulate_deliveries()`: one consolidated order per supplier every 11–17 days; real lead time = quoted + a
  random delay (sometimes) − 1 day (rarely).
- `opening_stock()`: 3–12 days of cover on hand, an order in transit for about 40 % of items.
- `generate(seed)`: runs the steps with one random generator. Departments added later (not in
  `ORIGINAL_DEPARTMENTS`) get their own random stream (`seed + 1`), so adding one leaves the existing data
  byte-for-byte identical (checked with a hash of every table).

**`data/csv_import.py`**: two-layer validation before anything is written.
- Row level: pydantic `UsageRow` / `StockRow` (types, no negatives, real dates).
- Table level: required columns, unknown SKUs, duplicate keys.
- Errors use spreadsheet row numbers (header = row 1).
- `import_usage` replaces the uploaded (sku, date) pairs; `import_inventory` overwrites the stock position.

## 4. `auth.py`: passwords, roles, API tokens

- `hash_password()`: PBKDF2-HMAC-SHA256, random 16-byte salt, 200,000 iterations.
- `verify_password()`: recompute and compare with `hmac.compare_digest` (constant time, no timing leak).
- `can_approve(user, dept)`: admin → any department; dept_manager → own department; viewer → never.
- `create_token()` / `verify_token()`: `base64(payload).hex(HMAC-SHA256)`, payload
  `{sub, role, dept, exp}`. A changed payload breaks the signature; an expired one is rejected. It's the idea
  behind JWT, using only the standard library.

## 5. Forecasting (`inventory_ai/forecasting/`)

| File | What it does | Functions to know |
|---|---|---|
| `dataset.py` | Loads history from the DB as DataFrames; builds calendar features | `load_history()`, `calendar_features()` (is_festival, convention_day 1–3, cinema_day 1–3) |
| `metrics.py` | WAPE, bias, interval coverage | `wape()`: Σ\|a−f\| / Σa (example: [100,200] vs [110,180] → 10 %) |
| `footfall.py` | Prophet, multiplicative, holidays = festivals + convention day 1/2/3 + cinema release (+2-day window) | `holidays_frame()`, `fit_footfall()`, `predict_footfall()` (seeded, so the band is reproducible) |
| `demand.py` | One global XGBoost per quantile (P10/P50/P90) | `FEATURES` (13), `build_training_frame()`, `fit_demand()`, `forecast_recursive()` |
| `lead_time.py` | Mean, std, P90 of supplier lead times; a consolidated order counts once | `lead_time_stats()` |
| `backtest.py` | 4 folds × 28 days, time split, baselines | `fold_origins()`, `time_split()`, `seasonal_naive()`, `moving_average()`, `run_backtest()`, `summarise()` |
| `explain.py` | SHAP TreeExplainer on the P50 model; values × item scale = units | `global_importance()`, `explain_forecast(sku, date)` |
| `store.py` | Finds and loads the latest saved model folder | `latest_model_dir()`, `load_demand_model()`, `load_footfall_components()` |
| `pipeline.py` | The batch job: backtest → fit → forecast → save files → register versions → write tables | `run_training()`, `footfall_components()`, `_next_version()` |

Details worth explaining in the viva:
- **Scaling the target** (`demand.py`): `y = quantity / item average`, so paper cups (~970/day) and grease
  (~3/day) share one model. Predictions are multiplied back.
- **No leakage in features**: `rmean_7` / `rmean_28` use `shift(1)` before `rolling`, so day t never sees day t.
- **Recursion**: `forecast_recursive()` appends each day's P50 to the history, so lags exist for days 8–28.
- **Quantile crossing**: predictions are sorted per row (`np.sort`) so P10 ≤ P50 ≤ P90, and clipped at 0.
- **Versioning**: `_next_version()` takes one more than the highest version in the DB *or on disk*, so a
  re-seeded DB never overwrites an old model folder.

## 6. Inventory (`inventory_ai/inventory/`)

**`formulas.py`**: one function per formula, each with the slide 5 worked example in its docstring:
`lead_time_demand` (constant × LT, or the sum of daily P50s), `z_value` (`norm.ppf`), `safety_stock`
`z × √(LT·σd² + d̄²·σLT²)`, `reorder_point`, `available_stock`, `order_quantity` (max(0, RP − available),
rounded up to packs, at least MOQ), `order_by_date`, `days_of_cover`. `EPS = 1e-9` stops binary floating point
(330 × 1.2 = 396.00000000000006) from rounding 1,422 up to 1,423.

**`simulate.py`**:
- `manual_what_if()`: slide 5 exactly (`SLIDE5_INPUTS`).
- `load_plan_inputs()`: reads stock, forecasts, σd from the backtest (bound SQL parameter), lead-time stats
  and "today".
- `compute_plan(inp, service_levels, delay, offset)`: a pure function, one row per item with every formula's
  result. Lead time is rounded up to whole days. The required-by date is the first day projected stock falls
  below safety stock. "Overdue" means the order-by date has already passed.
- `WhatIf` dataclass + `scenario_forecasts()`: rebuild footfall from Prophet's saved components (subtract an
  event's term to cancel it, add the learned convention effect to add one, scale by attendance), then re-run
  XGBoost.
- `run_what_if()`: baseline plan + scenario plan.

**`priority.py`**:
- `criteria_table()`: 4 criteria (shortage ratio, urgency = LT / days of cover with a 0.5-day floor,
  criticality, stockout cost).
- `entropy_weights()`: every step kept for the UI.
- `learned_weights()`: logistic regression on standardised criteria; negative coefficients → 0; needs ≥ 30
  decisions.
- `blend_alpha()`: 0 below 30 decisions, else min(0.8, n/100).
- `rank_shortages()`, `save_weights()` (versioned `weights_vN`, a new version only if the weights changed),
  `prioritise()`.
- `synthetic_decisions()`: a hidden preference to prove learning works.

## 7. Policies and RAG (`inventory_ai/rag/`)

- `policies/POL-001 … POL-010.md`: a header (`doc_id`, `title`, `department`, `version`, `effective_date`),
  `## ` sections, and optionally a `## Machine-readable rules` section with `key: value` lines.
- **`documents.py`**:
  - `parse_document()` and `load_chunks()`: one chunk per section; the rules section is not a chunk.
  - `load_rules()`, `service_levels()` (from POL-001), `admin_threshold()` (from POL-002).
  - `corpus_fingerprint()`: a hash of all files, so any edit rebuilds the index.
- **`retriever.py`**:
  - `ChromaRetriever`: all-MiniLM-L6-v2 via ONNX, cosine; department filter `$in [dept, "all"]`; the
    collection name includes the fingerprint.
  - `TfidfRetriever`: word bigrams, cosine.
  - `get_retriever()`: Chroma, falling back to TF-IDF on any error, or when `RAG_BACKEND=tfidf`.
  - `retrieve()`: the single entry point.
- **`evaluation.py`**: 20 labelled questions worded differently from the documents; reports hit@1 and hit@3.

## 8. Approvals, audit, evaluation, bootstrap

- **`approvals.py`**:
  - `create_request()`: PENDING; `required_role` = admin if the value is above the POL-002 threshold.
  - `check_can_decide()`, then `decide()`: a rejection needs a reason; each decision is also saved as a
    `Decision` row (training data for learned weights) and audited.
  - `approval_stats()`: approval and override rates.
- **`audit.py`**: `log_event()` appends; `read_log()` reads. There is deliberately no update or delete.
- **`evaluation.py`**: `stockout_days()` (without ordering, and with the recommended order arriving after the
  lead time) and `excess_inventory()` (above RP + 7 days of demand).
- **`bootstrap.py`**: `is_ready()` checks that forecasts exist *and* model files exist; `bootstrap()` runs
  seed → train → 120 synthetic decisions when needed. Used by the UI's first start, Docker's `init`, and
  `scripts/bootstrap.py`.

## 9. Tools and agents (`inventory_ai/agents/`)

**`tools.py`**: the only way agents touch data.
- **Types:**
  - `ToolContext`: user, role, department, scope, and a per-run cache.
  - `Tool`: name, description, pydantic input model, function, optional output model, roles, `sensitive`.
  - `Tool.schema()`: the Groq function-calling JSON, generated from the pydantic model.
  - `ToolResult.as_message_content()`: a compacted copy for the LLM (lists cut to 7 items with
    "... N more not shown (T in total)"; at most 1,500 characters).
- **`execute()`:** parse JSON → role check → validate the arguments → run → validate the output. It never
  raises; errors go back to the agent as the result.
- **The 9 tools:** `get_stock`, `get_forecast`, `get_lead_time`, `compute_reorder`, `run_what_if`,
  `retrieve_policy`, `rank_shortages`, `create_purchase_request` (sensitive; managers and admins only),
  `get_audit_log` (managers and admins).
- **Who gets which tools:** `DEPARTMENT_TOOLS` and `COORDINATOR_TOOLS`.

**`llm.py`**: `GroqLLM.chat(messages, tools) → LLMReply`.
- **Request settings:** temperature 0.1, `max_tokens` 900. For gpt-oss: `reasoning_effort="low"` and
  `include_reasoning=False`.
- **Retries:**
  - A per-minute 429 waits for `retry-after`, at most 30 s.
  - Connection errors and 5xx back off 1, 2, 4, 8 s.
  - A daily limit, a bad key or a 404 fail at once with `LLMUnavailable`.
- **Error messages** are short codes only (`_error_code`), so no account details appear in the UI or the log.

**`loop.py`**: `run_agent()`, the Plan→Act→Observe→Replan loop with a `TraceStep` per step. On the last step
no tools are offered (`FINAL_STEP_NOTE`), so the model must answer. A tool the agent was not given is refused.

**`departments.py`**: `DEPARTMENT_AGENTS` (name, delegate tool name, focus), `department_prompt()`,
`make_delegate_tool()` (runs the department agent with `ctx.scoped(code)` and `max_steps=4`, and returns only
`{agent, answer, tools_used}`).

**`guardrails.py`**:
- `extract_numbers()`: handles 1,422 / 5 664 / 98 % / 0.68.
- `check_grounding()`: every number must match a tool output, the question or our prompt, within
  max(0.5, 1 %), or as × 100 for shares up to 1; whole numbers 0–10 are skipped.
- `check_items()`: a number beside an item must come from that item's tool records. `facts_by_item()` sorts the
  tool numbers by SKU, `mark_items()` finds the items in the text, then each clause is compared.
- `check_citations()`: `<doc_id> v<version>` must be a pair `retrieve_policy` returned; a bare `POL-xxx` must be
  a retrieved document.

**`coordinator.py`**:
- `COORDINATOR_PROMPT`: 5 rules, including never calculating and citing only retrieved policies.
- `ask()`: LLM loop, or the rule-based fallback; then grounding and the audit log.
- `rule_based_answer()`: deterministic, in the deck's tool order.
- `_is_policy_question()` and `_policy_answer()`: approval questions are answered from POL-002.
- `_scenario_from_text()`: "+20%", "2 days delay", "cancel the convention".

## 10. Streamlit UI (`app/`)

- **`streamlit_app.py`**:
  - `copy_secrets_to_env()`: Streamlit Cloud secrets become environment variables before config loads.
  - `ensure_ready()`, then the login gate, then `st.navigation` with 9 pages in 4 groups.
- **`common.py`**:
  - `ensure_ready()` (`st.cache_resource`, runs once per server).
  - Login (`login_page`, `current_user`, `can_manage`).
  - Cached loaders (`st.cache_data`, TTL 300 s); `refresh()` clears them after a change.
- **`charts.py`**: one palette, `style()`, `band_chart()` (the P10–P90 band with the P50 line).
- **`views/`**, one file per page, layout only:

| Page | Shows |
|---|---|
| `dashboard.py` | 4 metrics, stock health per department (% of RP), top shortages, upcoming events |
| `forecasts.py` | footfall band, item demand band, accuracy vs baselines, SHAP "why" for one item and day |
| `what_if.py` | data-driven scenario (attendance, delay, plan date, events on/off, add a convention) and slide 5 manual mode |
| `priority_weights.py` | entropy steps, learned coefficients, blend α, ranked shortages, weight history |
| `assistant.py` | chat with the coordinator, "Use the LLM" switch, tool trace, sources, grounding checks, tokens |
| `approvals.py` | pending requests with approve/reject (reason required), manual request, history |
| `evaluation.py` | the 5 deck metrics |
| `audit_log.py` | filterable log, details as JSON |
| `data_upload.py` | CSV upload with validation (managers), retrain (admin) |

## 11. `api/main.py`: REST API

- **Shared checks:** `current_user` (Bearer token → payload, else 401). `run_tool()` maps a tool refusal to an
  HTTP code: 404 unknown tool, 403 role, 422 invalid arguments, 400 other refusals. So the API and the agents
  share validation, roles and scope.
- **Endpoints:**
  - `/health`, `/auth/token`
  - `/stock`, `/forecast/{sku}`, `/reorder/{sku}`, `/shortages`, `/what-if`, `/policies/search`
  - `/tools`, `/tools/{name}` (any registered tool, so a new tool needs no API code)
  - `/ask`
  - `/requests` (GET, POST), `/requests/{id}/decision`
  - `/audit`
- **Docs** are generated at `/docs`.

## 12. Scripts, Docker, load test

- `scripts/seed.py`, `train.py`, `make_decision_history.py`, `bootstrap.py`: thin command-line wrappers.
- **`Dockerfile`:** one image for every service. It uses python:3.11-slim plus libgomp1 (needed by XGBoost),
  runs as a non-root user, and downloads the Chroma model at build time with up to 5 tries.
- **`docker-compose.yml`:**
  - Services: `db` (PostgreSQL 16 with a health check), `init` (bootstrap, once), `api` (2 uvicorn workers;
    `--scale api=N`), `lb` (nginx round robin), `ui`.
  - `API_SECRET` is required, so the stack refuses to start without it.
- `loadtest/locustfile.py`: weighted user behaviour. `run_matrix.py`: DB copy → API with N workers → Locust →
  CSV, then stops the whole process tree (`taskkill /T` on Windows).

## 13. Tests (`tests/`, 102 tests, about 25 s)

| File | Proves |
|---|---|
| `test_data.py` (16) | reproducible generator, shape, weekends/conventions busier, cinema evenings, CSV validation and import, hashing, roles |
| `test_forecasting.py` (8) | WAPE example, no time-split overlap, baselines, lead-time stats by hand, **backtest never sees the future**, ordered quantiles, **SHAP adds up** |
| `test_inventory.py` (15) | **slide 5 reproduced exactly**, formulas, rounding/MOQ, dates, entropy hand example, learned weights recover the hidden preference, α rule, ranking, what-if consistency |
| `test_agents.py` (34) | policy rules change numbers, department filter, RAG accuracy, grounding, numbers beside the right item, citations, compaction, tool schemas, roles and scope, PENDING only, approvals, loop (answer, max steps, refused tools), delegation, fallback, Groq errors |
| `test_api.py` (10) | tokens, 401s, reads, 422/400/404, what-if, tool list per role, ask, roles + threshold flow, expiry |
| `test_app.py` (19) | every page renders as admin and as viewer; there are 9 pages |
| `conftest.py` | puts the project root on `sys.path` |

The LLM is tested with a scripted `FakeLLM` (no network), so tests are fast and repeatable.

---

## Follow one thing through the code

**"Why does the app say order 4,500 paper cups?"**
1. `compute_reorder` tool (`tools.py`) → `_plan()` → `compute_plan(load_plan_inputs(engine), service_levels())`.
2. The forecast comes from the `forecasts` table, written by `pipeline.run_training()` using `forecast_recursive()`.
3. The lead time is `ceil(mean)` from `lead_time_stats()` over FC02's supplier (PackRight, about 5.5 days → 6).
4. The service level is 98 %, from `POL-001` → `z_value(0.98) = 2.054`.
5. σd comes from `backtest_results` (sigma_error for FC02, xgboost) → `safety_stock()`.
6. RP = sum of 6 days of P50 + SS; order = RP − available, rounded up to packs of 100, at least the MOQ (1,000).
7. On the laptop's SQLite data: SS 2,955.3, RP 10,109.9, available 5,664 → order **4,500** (measured 9 Dec 2026).

**"What happens when a manager clicks Approve?"** `app/views/approvals.py` → `approvals.decide()` →
`check_can_decide()` (role, department, POL-002 threshold) → status APPROVED → a `Decision` row (training data)
→ `audit.log_event("purchase_request_approved")` → `refresh()` clears the cached pages.

**"What happens on a fresh Streamlit Cloud start?"** `streamlit_app.py` → `copy_secrets_to_env()` →
`common.ensure_ready()` → `bootstrap.is_ready()` is False → `bootstrap()` = `seed_database` + `run_training` +
`insert_synthetic_decisions` (about 40–60 s) → sign-in page.
