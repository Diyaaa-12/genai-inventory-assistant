# Scaling: what we measured and what we would do next

This file keeps two things apart:
- **Measured**: numbers from our own runs, in `docs/LOAD_TEST.md` (raw files in `loadtest/results/`).
- **Proposed**: changes we have not built or tested. They are marked as such and are not results.

Data is SYNTHETIC: 21 items, 3 departments, 730 days.

## 1. Design choices that make it scale (built)

| Choice | Where | Why it helps |
|---|---|---|
| **Forecasts are precomputed** | `forecasting/pipeline.py` writes the `forecasts` table at night; the UI and API only read it | A page view does not run Prophet or XGBoost. Reading a forecast costs about 5 ms. |
| **Stateless API** | `api/main.py`, HMAC tokens in `auth.create_token` / `verify_token` | No session is stored on a server, so any copy can answer any request. This is why the API can sit behind nginx. |
| **Several worker processes** | `uvicorn --workers N`, or `--scale api=N` in Docker | Python runs one request at a time per process (the GIL), so more processes means more parallel requests. |
| **Load balancer** | `deploy/nginx.conf`, round robin | Spreads requests over the API copies. |
| **Database chosen by env var** | `config.DATABASE_URL` | SQLite on a laptop, PostgreSQL in Docker, with the same code. PostgreSQL allows many writers at once. |
| **Caching in the UI** | `app/common.py`: `st.cache_data(ttl=300)`, models in `st.cache_resource` | Each Streamlit page reuses the plan and forecasts for 5 minutes instead of reloading them. |
| **One core, two front ends** | `inventory_ai/` is used by both `app/` and `api/` | Scaling the API does not need a second copy of the logic. |

## 2. Measured

All runs used the same laptop (16 cores, 24 GB) with Locust on the same machine. Users wait 1–3 s between
requests. The LLM was off (`use_llm=false`). Each configuration ran once for 60 s.

| Setup | Users | Requests/s | Median | 95th pct | Failures |
|---|---|---|---|---|---|
| 1 worker, SQLite | 20 | 3.5 | 1.3 s | 12 s | 0 |
| 4 workers, SQLite | 20 | 8.4 | 0.14 s | 2.3 s | 0 |
| 4 workers, SQLite | 50 | 10.0 | 1.1 s | 6.7 s | 0 |
| 8 workers, SQLite | 50 | 14.6 | 0.40 s | 5.9 s | 0 |
| Docker: nginx + 3 containers × 2 workers, PostgreSQL | 50 | 19.0 | 0.16 s | 2.5 s | 0 |

What this shows:
- **Going from 1 to 4 workers** gave 2.4× the throughput and a 9× lower median for the same 20 users. The single
  process was the bottleneck.
- **nginx spread the load evenly**: 10 / 10 / 10 health requests across the three containers.
- **Memory is the limit on how many workers fit.**
  - On Windows a warm worker commits about 2 GB, with about 420 MB actually in RAM.
  - A Docker API container used 350 MB idle and 1.0–1.4 GB under load.
  - Leftover workers once used up the Windows commit limit (see LOAD_TEST.md).
- **Do not read the Docker row as "PostgreSQL is faster".** The OS, the database and the worker count all differ,
  and each setup ran once.

### Cost of one request, measured alone

| Work | Time | Note |
|---|---|---|
| Forecast (read precomputed rows) | 5 ms | |
| Stock | 37 ms | |
| Reorder | 39 ms | |
| Shortages | 58 ms | |
| Policy search | 255 ms | embedding plus Chroma |
| Rule-based `/ask` | under 1 s | 5 tool calls |
| What-if | about 1.2–2 s | re-forecasts 21 items × 28 days with XGBoost |
| Login | | deliberately slow, PBKDF2 with 200,000 rounds |

### Live LLM

Measured on the free Groq tier:
- Limits: 8,000 tokens per minute and 200,000 tokens per day.
- One answer takes about 13,000 tokens with the limits in `agents/loop.py`.
- So the budget gives **about 15 answers per day** (see LIMITATIONS.md).
- The live deployment answered a single-department question in 1.75 s with 2,955 tokens.

### Streamlit Community Cloud

The live app gets at most 2.7 GB of RAM and 2 CPU cores, uses SQLite, and its data resets when the app restarts.
It is a demo host, not a production one.

## 3. Bottlenecks, in order

1. **The LLM budget**: about 15 answers per day on the free tier. This runs out long before the server does.
2. **`/what-if`**: about 2.6 s median in Docker. It is CPU-heavy, and the cost grows with items × days.
3. **`/ask` in rule-based mode**: about 1 s. It runs several tools in a row.
4. **Policy search**: 255 ms, mostly the embedding model.
5. **Memory per worker**: this caps how many workers fit on one machine.
6. **Nightly training**: about 1 minute today. Its time grows with the number of items, because the XGBoost model
   is global (one model for all items).

## 4. Proposed next steps (not built, not measured)

Ordered by how much each would help for how much work.

| Step | Fixes | How |
|---|---|---|
| Cache what-if results | Bottleneck 2 | Key on the scenario (attendance, delay, events, offset) plus the forecast run id. Store results in Redis or a table, so the same scenario is computed once per night. |
| Cache LLM answers | Bottleneck 1 | Key on the question text, the user's role and department, and the data version. Repeated questions cost no tokens. Expire entries after the nightly run. |
| Paid LLM tier or a smaller model for department agents | Bottleneck 1 | Change `GROQ_MODEL`. The rule-based fallback stays the safety net. |
| Background jobs for what-if and the agent | 2, 3 | Run them on a task queue (e.g. Celery or RQ) and let the page poll for the result, so a web worker is never blocked for seconds. |
| Rate limiting and HTTPS in nginx | Security / fairness | `limit_req` per token or IP. HTTPS belongs in nginx, not in the app. |
| Managed PostgreSQL with backups | Data permanence | Removes the "data resets on restart" limit of the demo host. |
| Several machines | Capacity | The API is stateless, so copies can run on any machine behind one load balancer. Needs a shared database and a shared model store (object storage) for `models/`. |
| Per-store / per-department models | Training time at many items | Train in parallel when one global model becomes slow. Compare WAPE against the global model before switching. |
| Token revocation | Security | A small deny-list table checked by `verify_token`. Tokens are currently valid until they expire (8 h). |

## 5. How we would check a proposed step

Use the same method as before:
1. Run `python loadtest/run_matrix.py` (or the Docker compose run) **before and after** the change, with the same
   users and request mix.
2. Report requests/s, median, 95th percentile and failures, as in section 2.
3. A change counts as an improvement only if those numbers show it.
