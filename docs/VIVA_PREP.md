# Viva preparation

Short answers to questions an examiner is likely to ask, each with the file to open if they say "show me".
Numbers come from our own runs (MODEL_RESULTS.md, LOAD_TEST.md, LIMITATIONS.md). **All data is synthetic**:
say so whenever you quote a number.

How to answer well:
1. Say *what* it does.
2. Say *why* we chose it.
3. Name the file and function.
4. State the limit honestly.

"We measured it, and here is the limit" scores better than a claim we cannot show.

---

## A. The project in general

**1. What does the project do, in one sentence?**
It forecasts how much each department of a mall-and-convention complex will use, turns that into reorder
recommendations, and lets an AI assistant explain them with numbers from tools and cited policies. Every order
needs human approval.

**2. Who are the users?**
- Department managers (Food Court, Housekeeping, Facility Maintenance)
- An admin, who approves large orders
- Viewers

Roles are in `inventory_ai/auth.py`.

**3. What problem does it solve?**
Ordering by gut feeling around events (conventions, cinema releases, festivals) causes stockouts or excess. We
forecast demand from footfall, so ordering rises before the busy days.

**4. Why is the data synthetic?**
We had no access to a real complex's records. The generator (`data/generate.py`, seed 42) follows the causal chain
in the deck. The README, docs and report state it clearly. Our accuracy numbers show the pipeline works; they are not
proof it would work on real data.

**5. What is the demo scenario?**
The Winter Business Convention, 18–20 Dec 2026 (Friday to Sunday), plus a cinema release on 18 Dec. "Today" in the
data is 7 Dec 2026.

**6. What are the main parts?**
- The core library `inventory_ai/` (data, forecasting, inventory, RAG, agents, approvals)
- The Streamlit UI `app/`
- The REST API `api/`

Both front ends use the same core. Diagram: ARCHITECTURE.md.

**7. Why is the UI separate from the calculations?**
So the same function gives the same number in the UI, the API and the agent tools. It also lets us test the
calculations without a browser. Pages in `app/views/` only lay things out.

**8. What is "GenAI" about the project, if the LLM never calculates?**
- The LLM plans which tools to call and in what order.
- It delegates questions to department agents.
- It writes the explanation in plain language, citing policies.

The numbers come from deterministic tools, so they can be checked.

**9. How big is the code?**
About 6,500 lines of Python including tests, and 102 tests. Reading order: CODE_WALKTHROUGH.md.

**10. What would you do with more time?**
- Real data
- Tuned hyper-parameters
- Calibrated P10–P90 intervals
- Cached what-if and LLM answers
- A permanent database for the live app

See SCALING.md §4 and LIMITATIONS.md.

## B. Synthetic data (`inventory_ai/data/generate.py`)

**11. How is the data generated?**
calendar → footfall → department drivers → item usage:
1. `build_calendar` marks festivals, conventions and cinema releases.
2. `simulate_footfall` combines a base, growth, the weekday, the season and events, with noise.
3. `department_drivers` turns footfall into covers (Food Court), turnover (Housekeeping) and equipment hours
   (Maintenance).
4. `simulate_usage` turns each driver into item usage.

**12. What is the footfall formula?**
`9,800 base × 6 % yearly growth × weekday × yearly season × festival × convention × lognormal noise`, plus cinema
evening visitors (2,600 / 1,800 / 1,300 over the opening weekend).

**13. Why Gamma-Poisson noise for usage?**
It gives whole numbers with more spread than plain Poisson, as real consumption has. A lower shape value makes
maintenance lumpier.

**14. How is the data reproducible?**
Fixed seed 42 and one random generator used in a fixed order. `tests/test_data.py` checks that two runs are
identical.

**15. How many items, suppliers and rows?**
- 21 items, 5 suppliers, 730 days
- 15,330 usage rows (21 × 730)

**16. How are deliveries simulated?**
One consolidated order per supplier every 11–17 days. Real lead time = quoted lead time, plus a random delay
sometimes, minus one day rarely.

**17. If you add a department, does the old data change?**
No. New departments use their own random stream (`seed + 1`). We checked that a hash of every table stayed
identical (EXTENDING.md recipe 4).

**18. How is uploaded data checked?** (`data/csv_import.py`)
1. Each row with pydantic (types, no negative numbers, valid dates).
2. The whole table (required columns, unknown SKUs, duplicates).

Errors show spreadsheet row numbers, and nothing is written unless the whole file passes.

## C. Database (`inventory_ai/db/`)

**19. Which database?**
SQLAlchemy over SQLite on the laptop and on Streamlit Cloud, and PostgreSQL in Docker. The `DATABASE_URL`
environment variable chooses.

**20. How many tables? Name the key ones.**
16 tables. The key ones:
- departments, suppliers, items, calendar_events, footfall, usage, stock_levels, deliveries
- forecasts, backtest_results, model_versions
- purchase_requests, decisions, weight_sets, audit_log, users

ER diagram: ARCHITECTURE.md.

**21. Why the unique constraint on usage (item_id, date)?**
One usage figure per item per day. A repeated import replaces the row instead of doubling it.

**22. Why an index on forecasts (kind, item_id, date)?**
Every page reads forecasts filtered by those three columns.

**23. What does the 30 s busy timeout do?**
SQLite allows one writer at a time. A second writer waits up to 30 s instead of failing with "database is locked".

**24. Why `check_same_thread=False`?**
Streamlit serves requests from several threads. SQLite would otherwise refuse a connection made on another thread.

## D. Forecasting (`inventory_ai/forecasting/`)

**25. Why two models?**
- Prophet forecasts footfall, a single series with strong seasonality and holidays.
- XGBoost forecasts item demand from footfall plus item features.

This follows the deck's chain: footfall drives demand.

**26. Why Prophet for footfall?**
It handles weekly and yearly seasonality and holiday effects out of the box. We pass festivals, convention days 1–3
and cinema releases as holidays (`holidays_frame`). It is multiplicative because events scale the crowd.

**27. Why XGBoost for demand?**
It handles non-linear effects and mixed features well, trains fast, gives quantile predictions, and works with
SHAP's exact TreeExplainer.

**28. Why one global model for all 21 items, not 21 models?**
Items share patterns: they all rise with footfall and events. One model learns from 15,000 rows instead of 730 per
item. Item and department are features.

**29. How can one model predict 970 paper cups and 3 units of grease?**
The target is scaled: `y = quantity / item average`. Predictions are multiplied back by the average
(`demand.py`).

**30. Name the features.** (13, in `FEATURES`)
- footfall
- department, item
- day of week, weekend, month
- festival, convention day, cinema day
- lag 7, lag 14
- 7- and 28-day rolling means

**31. How do you prevent data leakage?**
- Rolling means use `shift(1)` before `rolling`, so day t never sees itself.
- The backtest trains only on data before each fold.
- `tests/test_forecasting.py` checks that the backtest never sees the future.

**32. What is a recursive forecast?** (`forecast_recursive`)
Lags of 7 and 14 days are not known for days 8–28 of the horizon. So each day's P50 is appended to the history
and used as the lag for later days.

**33. What are P10, P50, P90?**
Quantiles. 10 % of outcomes are expected below P10, half below P50 and 90 % below P90. Each comes from its own
XGBoost model with a quantile loss.

**34. What is quantile crossing and how do you handle it?**
Separate models can give P10 > P50. We sort the three predictions per row (`np.sort`) and clip at 0.

**35. What is WAPE and why use it?**
WAPE = Σ|actual − forecast| / Σ actual. Unlike MAPE it does not blow up on days near zero, and it weights big items
by volume. Example from `metrics.py`: [100, 200] vs [110, 180] gives 30 / 300 = 10 %.

**36. What are your results?** (synthetic data)

| Target | Our model | Best baseline |
|---|---|---|
| Footfall | Prophet 5.8 % | seasonal naive 15.1 % |
| Item demand | XGBoost 20.4 % | moving average 29.8 % |

XGBoost loses to the best baseline on 1 of 21 items: FM03 LED tubes.

**37. What is a walk-forward backtest?**
4 folds of 28 days at the end of the history. Before each fold we retrain on data up to that point only, forecast
the 28 days, and compare with what happened. This mimics real use.

**38. Why baselines?**
A model is only useful if it beats a simple rule.
- Seasonal naive: the same weekday last week.
- MA-28: the average of the last 28 days.

**39. Why is Facility Maintenance worse (39.9 %)?**
Its usage is lumpy (spare parts are used occasionally), so daily demand is hard to predict. The baseline is also
bad (40.4 %).

**40. Is the P10–P90 interval reliable?**
Not fully. It covers 73 % of actual values; an 80 % interval should cover 80 %. It is too narrow. This is recorded
in LIMITATIONS.md. A fix would be conformal calibration.

**41. What is SHAP?** (`explain.py`)
It splits one prediction into each feature's contribution, and the parts add up to the prediction. Example: FC01
on 18 Dec, base 345, footfall +262, item +48, convention day 1 +38, … = 715 units. `test_forecasting.py` checks
the sum.

**42. Which feature matters most?**
Footfall (mean |SHAP| 0.239), then department, item and convention day.

**43. How are lead times estimated?** (`lead_time.py`)
Statistics only: the mean, standard deviation and P90 of past real lead times per supplier. A consolidated order
counts once. There is no model, because there are too few deliveries.

**44. Where are models saved, and how are they versioned?**
In `models/<version>_<date>/`. `_next_version()` takes one more than the highest version in the database or on
disk, so nothing is overwritten. Versions are also listed in the `model_versions` table.

**45. When does training run?**
`scripts/train.py`, the nightly batch job (about 1 minute). The UI only reads the `forecasts` and
`backtest_results` tables. On a fresh deploy, `bootstrap()` trains once.

**46. Why precompute forecasts instead of predicting on request?**
Reading precomputed rows takes about 5 ms; predicting takes seconds. Forecasts change once a day anyway.

## E. Inventory formulas (`inventory_ai/inventory/formulas.py`)

**47. What is the reorder point?**
RP = lead-time demand + safety stock: the stock level at which you must order so that it arrives before you run
out.

**48. What is safety stock?**
`SS = z × √(LT × σd² + d̄² × σLT²)`. It covers uncertainty in both demand (σd) and lead time (σLT).

**49. Where does z come from?**
`z = norm.ppf(service level)`, so 98 % gives 2.054. Service levels come from POL-001: FC 98 %, HK 95 %, FM 90 %.

**50. Where does σd come from?**
From the backtest: the standard deviation of forecast errors for that item (`backtest_results.sigma_error`).
It measures how wrong our forecast actually is, not just how variable demand is.

**51. Work through slide 5 (Food Court).**
- Base: 330/day × 5 days + 250 safety stock = RP 1,900.
- What-if (+20 % attendance, +2 days delay): 396/day × 7 days + 250 = 3,022.
- On hand 1,600, so the order is 1,422.

`test_inventory.py::test_slide5_manual_mode_reproduces_the_deck` checks all three departments.

**52. What does EPS = 1e-9 do?**
330 × 1.2 = 396.00000000000006 in binary floating point, which would round 1,422 up to 1,423. Subtracting a tiny
EPS before rounding up avoids it.

**53. How is the order quantity calculated?**
`max(0, RP − available)`, rounded up to whole packs, and at least the MOQ. Available = on hand + in transit.

**54. Walk through the paper cups (FC02) order of 4,500.**
On the laptop data:
- SS 2,955.3; lead time ceil(5.51) = 6 days
- RP = 6 days of P50 + SS = 10,109.9
- available 5,664
- RP − available = 4,446, rounded up to packs of 100 gives **4,500** (above the MOQ of 1,000)

**55. Why round the lead time up?**
You cannot receive part of a day early; rounding down would under-protect.

**56. What is the order-by date?**
The required-by date (the first day projected stock falls below safety stock) minus the lead time. If it has
passed, the item is "overdue".

**57. How does the data-driven what-if work?** (`simulate.py`)
It rebuilds footfall from Prophet's saved components:
- **attendance:** scale footfall
- **cancel an event:** subtract its term
- **add a convention:** add the learned convention effect

Then it re-runs the saved XGBoost on that footfall. It changes lead times by the delay and returns the baseline
and scenario plans. Nothing is retrained.

**58. Why not retrain for a what-if?**
Training takes about a minute; a what-if takes about 2 s. The model already knows how demand responds to footfall.

**59. Limit of the what-if?**
A new convention gets the average learned effect, not one specific to its size. Measured times: about 1.2–2 s
alone, 2.6 s median under load.

## F. Priority weights (`inventory_ai/inventory/priority.py`)

**60. How are shortages ranked?**
A weighted score of 4 criteria: shortage ratio, urgency (lead time / days of cover), criticality and stockout cost.

**61. What is the entropy weight method?**
A criterion whose values differ more across items carries more information, so it gets more weight:
1. Normalise each criterion.
2. Compute its entropy.
3. Weight = (1 − entropy), normalised.

Every step is shown on the Priority Weights page.

**62. What are learned weights?**
A logistic regression on past approve/reject decisions, using standardised criteria. Coefficients become weights;
negative coefficients become 0.

**63. How are the two combined?**
`w = α × learned + (1 − α) × entropy`, with α = 0 below 30 decisions, else min(0.8, n / 100). This trusts
learning more as decisions grow, but never fully.

**64. Why cap α at 0.8?**
So the data-driven entropy part always counts. Past decisions might be biased.

**65. Where do the 120 decisions come from?**
`scripts/make_decision_history.py` creates **synthetic** decisions with a hidden preference. A test checks that
learning recovers that preference. It demonstrates the method; it is not evidence about real managers.

**66. How are weight sets versioned?**
`save_weights()` stores `weights_vN` only if the weights changed, so the history shows each real change.

## G. Policies and RAG (`inventory_ai/rag/`)

**67. What is RAG here?**
Retrieval-augmented generation: before answering a policy question, the agent searches our 10 policy documents
and cites the sections it uses.

**68. How are documents split?**
One chunk per `## ` section, with metadata (doc id, version, department). The machine-readable rules section is not
a chunk.

**69. Which embedding model and vector store?**
ChromaDB with its default embedding, all-MiniLM-L6-v2 (run through ONNX), and cosine similarity. If Chroma fails,
or `RAG_BACKEND=tfidf` is set, it falls back to TF-IDF.

**70. How do you filter by department?**
Chroma metadata filter `department $in [dept, "all"]`, so a Housekeeping agent sees Housekeeping and general
policies only.

**71. How good is retrieval?**

| Retriever | hit@1 | hit@3 |
|---|---|---|
| Chroma | 95 % | 100 % |
| TF-IDF | 85 % | 95 % |

Measured on 20 labelled questions we wrote ourselves, so the scores are optimistic.

**72. What are machine-readable rules?**
`key: value` lines in a policy, e.g. `service_level.FC: 0.98` and `approval.admin_threshold_inr: 25000`. The code
reads them (`load_rules`), so changing a policy changes the numbers with no code change.

**73. How does the index know a policy changed?**
`corpus_fingerprint()` hashes all the files. The collection name includes the hash, so an edit makes a new index.

**74. How do you stop the assistant from inventing citations?**
`check_citations()` in `guardrails.py`: a cited `POL-xxx vN` must be exactly a document and version that
`retrieve_policy` returned in this conversation.

## H. Agents and the LLM (`inventory_ai/agents/`)

**75. Which LLM and why?**
`openai/gpt-oss-120b` on Groq: fast, free tier, supports tool calling. The deck named
`llama-3.3-70b-versatile`, but Groq now returns 404 for it; `GROQ_MODEL` changes the model.

**76. Why no LangChain or a similar framework?**
The loop is about 100 lines we can explain line by line in the viva. A framework would hide the steps we are graded
on.

**77. Describe the agent loop.** (`loop.py`, `run_agent`)
1. **Plan:** the LLM chooses tools.
2. **Act:** we run them.
3. **Observe:** the results go back to the LLM.
4. **Replan:** the LLM decides what to do next.

It runs at most 8 steps, and every step is saved in a trace that the Assistant page shows. On the last step no
tools are offered, so the model must answer.

**78. What are the agents?**
A Coordinator plus 3 department agents (FC, HK, FM). The coordinator delegates through tools such as
`ask_food_court_agent`. A department agent runs with its own scope and at most 4 steps, and returns only its answer
and the tools it used.

**79. Why scope department agents?**
Least privilege. A Housekeeping agent cannot read Food Court stock; `ctx.scoped()` refuses it, and a test checks
this.

**80. What is a tool, technically?**
`Tool` in `tools.py` holds:
- a name and a description (the docstring)
- a pydantic input model (which becomes the JSON schema the LLM sees)
- a function
- optional allowed roles and a `sensitive` flag

**81. What does `execute()` check?**
1. Parse the JSON.
2. Check the role.
3. Validate the arguments with pydantic.
4. Run the function.
5. Validate the output.

It never raises: an error goes back to the LLM as the result, so it can correct itself.

**82. Name the 9 tools.**
- get_stock, get_forecast, get_lead_time
- compute_reorder, run_what_if
- retrieve_policy, rank_shortages
- create_purchase_request (sensitive), get_audit_log

**83. How do you keep the LLM from making up numbers?**
- The prompt forbids calculating.
- `check_grounding()` checks every number in the answer against the tool outputs, the question or our prompt, with
  a tolerance of max(0.5, 1 %).
- `check_items()` checks that a number belongs to the item beside it. We added it after a real failure: the LLM
  gave the order quantity of takeaway boxes (500) to paper cups and straws too. Now it shows "500 (FC02, FC05)".
- Flagged numbers are shown in red on the page. It reduces the risk but does not remove it: a wrong sentence
  without a number is not caught, so a human approves every order.

**84. Why skip whole numbers 0–10 in grounding?**
Words such as "3 departments" or "step 2" would otherwise be false alarms.

**85. What if Groq is down or out of tokens?**
`ask()` falls back to `rule_based_answer()`, which calls the same tools in the deck's order with no LLM. The
"Use the LLM" switch also forces it.

**86. How do you handle rate limits?** (`llm.py`)
- A per-minute 429: wait for `retry-after` (at most 30 s).
- Connection errors and 5xx: back off 1, 2, 4, 8 s.
- A daily limit, a bad key or a 404: fail at once and use the fallback.

**87. How many tokens does an answer use?**
About 13,000 for a multi-department question; 2,955 for a single-department one on the live app. The free tier
allows 200,000 per day, so about 15 answers.

**88. What problem did you hit in the first live test?**
One question used 66,495 tokens and 296 s and produced no answer (42 tool calls). We fixed it:
- a 4-step limit for department agents
- a forced final answer on the last step
- compacted tool results (lists cut to 7 items, at most 1,500 characters)

It then took 13,501 tokens.

**89. Why temperature 0.1?**
We want consistent, factual answers, not creative ones.

**90. How are agent tools tested without the network?**
A scripted `FakeLLM` returns planned tool calls, so the tests are fast and repeatable.

## I. Approvals, security, audit

**91. Can the AI place an order?**
No. `create_purchase_request` only creates a **PENDING** request. A human must approve it on the Approvals page or
through the API.

**92. Who can approve what?**
- A dept_manager can approve their own department, up to ₹25,000.
- Above ₹25,000 (POL-002), only an admin can approve.
- A viewer can never approve.

The rules are in `approvals.check_can_decide` and `auth.can_approve`.

**93. Why does a rejection need a reason?**
For accountability. The reason is saved in the audit log and the decision becomes training data for the learned
weights.

**94. How are passwords stored?**
PBKDF2-HMAC-SHA256 with a random 16-byte salt and 200,000 iterations. They are compared with
`hmac.compare_digest` (constant time).

**95. How do API tokens work?**
`base64(payload).HMAC-SHA256 signature`, where the payload is `{sub, role, dept, exp}`. It is the idea behind JWT,
using only the standard library. They expire after 8 hours.

**96. What is the audit log?**
An append-only table: `audit.log_event()` writes, and there is no update or delete function. It records each assistant
answer (question, mode, tools used, grounding problems, tokens), purchase requests, decisions, CSV imports and
retraining, with the model and weight versions.

**97. Where are secrets kept?**
- In `.env` locally (blocked by `.gitignore`)
- As Streamlit Cloud secrets on the live app
- `API_SECRET` is required by docker-compose

They are never committed or printed.

**98. Security limits?**
- Tokens cannot be revoked early.
- The API itself has no HTTPS or rate limiting (these belong in the load balancer).
- The demo passwords are public.

All are in LIMITATIONS.md.

## J. UI, API, deployment, scaling

**99. Why Streamlit?**
It is pure Python: one language for the whole team, and free hosting on Streamlit Community Cloud. It has 9 pages
in `app/views/`.

**100. How does the UI stay fast?**
`st.cache_data` with a 5-minute TTL for loaded data, and `st.cache_resource` for one-time setup. `refresh()` clears
the cache after a change.

**101. Why FastAPI as well?**
For other systems and for scaling. It reads through the same tool registry (`run_tool`), so roles and validation
match the agents. `POST /tools/{name}` exposes every tool, and the docs are at `/docs`.

**102. How is the app deployed?**
- Live on Streamlit Community Cloud from the GitHub repo.
- Secrets come from its Secrets settings.
- On first start `bootstrap()` seeds the data and trains (about 40–60 s).
- Docker Compose runs: PostgreSQL, an init job, N API containers behind nginx, and the UI.

**103. Limits of the live app?**
- At most 2.7 GB of RAM and 2 cores.
- It sleeps when unused.
- Its SQLite data resets when it restarts.

**104. What did the load test show?**
- 1 → 4 workers: 2.4× the throughput.
- Docker with 3 containers × 2 workers and PostgreSQL: 19 requests/s, median 0.16 s, 0 failures, 50 users.

LLM calls were excluded (LOAD_TEST.md).

**105. What is the bottleneck?**
- The free LLM budget (about 15 answers/day)
- Then `/what-if` (about 2.6 s)
- Then memory per worker

**106. How would you scale further?**
- Cache what-if and LLM answers.
- Run slow work on a background queue.
- Use managed PostgreSQL.
- Add more API copies on more machines (possible because the API is stateless).

None of this is built or measured yet (SCALING.md §4).

**107. Why is the API stateless, and why does it matter?**
The token carries the user. No server keeps sessions, so any copy behind nginx can answer any request.

**108. Why GIL → more processes rather than threads?**
pandas and XGBoost work holds Python's GIL for much of the time, so threads in one process mostly wait. Separate
processes run truly in parallel.

## K. Testing and process

**109. How do you know the code is right?**
102 pytest tests. Key ones:
- slide 5 is reproduced exactly
- the backtest never sees the future
- SHAP parts add up
- learned weights recover a known preference
- agent scope and roles
- the approval flow
- every page renders as admin and viewer

**110. How is the UI tested?**
`test_app.py` uses Streamlit's AppTest to render all 9 pages as admin and as viewer on a copy of the database. A
new page is tested automatically.

**111. What failed during the project, and what did you learn?**
- The deck's LLM was retired (404).
- The first agent test was too expensive in tokens.
- Leftover uvicorn workers exhausted Windows memory.
- The Docker model download timed out (we added retries).
- Linux and Windows forecasts differ by 0.7 %.

All of these are in LIMITATIONS.md.

---

## Likely exam-day feature requests

Each has a tested recipe with the exact code in **EXTENDING.md**.

| Request | Recipe | Time |
|---|---|---|
| "Let the assistant answer about excess / slow-moving stock" | 1 (tool) | 10 min |
| "Add a supplier reliability page" | 2 (page) | 10 min |
| "Change the Food Court service level to 99 %" | 3 (policy, no code) | 2 min |
| "Change the admin approval limit" | 3 (POL-002 `approval.admin_threshold_inr`) | 2 min |
| "Add a Parking department" | 4 | 25 min |
| "Add salary days / weather to the forecast" | 5 | 10 min |
| "A new API endpoint" | 6 | 5 min |
| "A promotion scenario in the what-if" | 7 | 20 min |
| "Email / alert when an item is overdue" | a tool that lists overdue items (recipe 1) + a page button; sending email needs an SMTP account, so show it as a PENDING alert | 20 min |
| "Export the plan to Excel" | in a page: `st.download_button(data=plan.to_csv(index=False), file_name="plan.csv")` | 5 min |
| "Show the forecast for one more week" | change `FORECAST_HORIZON_DAYS` in `config.py`, then re-seed (the calendar of future events uses it) and retrain. Recursion makes later days less accurate, so say so. Not tried | 5 min + rebuild |

Before you start: `git switch -c exam-feature`, then `pytest -q`. After the change: `pytest -q`, click through,
and explain which file you changed and why there.
