# Load test of the REST API (Locust)

All numbers below come from real runs on 8 Dec 2026. The raw Locust files are in
`loadtest/results/` (`w<workers>_u<users>_stats.csv`). Data is SYNTHETIC.

## Setup

| | |
|---|---|
| Machine | Laptop, Intel Core i7-14650HX (16 cores / 24 threads), 24 GB RAM, Windows 11 |
| Server | `uvicorn api.main:app` on the same laptop, N worker processes, SQLite on a **copy** of the database |
| Load generator | Locust 2.48 on the same laptop (so it competes for the same CPU) |
| Users | each logs in once, then waits 1-3 s between requests (a person clicking, not a flood) |
| Duration | 60 s per run, users added at 5 per second |
| Repeat with | `python loadtest/run_matrix.py` (script: copies the DB, starts the API, runs Locust, stops everything) |

Request mix per user (Locust task weights): `/stock` 5, `/forecast` 4, `/reorder` 3, `/shortages` 3,
`/policies/search` 2, `/ask` 2 (rule-based mode), `/what-if` 1, `/requests` 1 (managers only).
**The LLM is not part of the test** (`use_llm=false`): the free Groq tier allows about 15 LLM answers per day,
and an LLM answer measures Groq's speed (20-50 s, see LIMITATIONS.md), not our server's.

## Results

| API workers | Users | Requests | Failures | Requests/s | Median | 95th pct | 99th pct |
|---|---|---|---|---|---|---|---|
| 1 | 20 | 206 | 0 | 3.5 | 1.3 s | 12 s | 23 s |
| 4 | 20 | 499 | 0 | 8.4 | 0.14 s | 2.3 s | 3.5 s |
| 4 | 50 | 591 | 0 | 10.0 | 1.1 s | 6.7 s | 13 s |
| 8 | 50 | 864 | 0 | 14.6 | 0.40 s | 5.9 s | 12 s |

Median response time per endpoint (ms):

| Endpoint | 1 w / 20 u | 4 w / 20 u | 4 w / 50 u | 8 w / 50 u |
|---|---|---|---|---|
| `GET /forecast/[sku]` (read precomputed rows) | 330 | 16 | 240 | 55 |
| `GET /stock` | 1,500 | 110 | 1,500 | 340 |
| `GET /reorder/[sku]` | 2,600 | 110 | 1,200 | 320 |
| `GET /shortages` (plan + priority weights) | 2,400 | 140 | 1,800 | 530 |
| `GET /policies/search` (embedding + Chroma) | 690 | 450 | 770 | 1,000 |
| `POST /ask` (rule-based, 5 tools) | 3,800 | 830 | 4,200 | 2,100 |
| `POST /what-if` (re-runs XGBoost for 21 items x 28 days) | 20,000 | 2,400 | 7,700 | 8,200 |
| `POST /auth/token` (PBKDF2, 200,000 rounds) | 340 | 170 | 220 | 220 |

## What the numbers show

1. **One worker process is the bottleneck.** Each request is CPU work in Python (pandas, XGBoost). One process
   runs Python code one request at a time (the GIL), so with 20 users requests wait in a queue: a 40 ms
   `/stock` took 1.5 s. Measured alone, the tools cost: forecast 5 ms, stock 37 ms, reorder 39 ms,
   shortages 58 ms, policy search 255 ms, what-if about 1.2-2 s.
2. **More worker processes fix it, up to the memory limit.** 4 workers: 2.4x the throughput and a 9x lower
   median for the same 20 users. 8 workers handled 50 users at 14.6 requests/s with no failures.
   With 50 users waiting 1-3 s each, the most they can send is roughly 50 / (2 s + response time), so at
   8 workers the users, not the server, start to be the limit.
3. **`/what-if` and `/ask` are the slow endpoints.** what-if re-forecasts every item; it is meant for a
   planner trying scenarios, not for every page view. Caching results per scenario would help if it were
   popular (see SCALING.md).
4. **No request failed in any of the four runs** (0 of 2,160).

## Problems found while testing (and what we changed)

- **"localhost" was slower than "127.0.0.1"** on this Windows laptop: about 0.2 s extra per new connection
  (it tries IPv6 first). All runs above use `127.0.0.1`.
- **Leftover worker processes.** On Windows, stopping uvicorn's main process left its worker processes
  running. Each warm worker commits about 2 GB of virtual memory (about 420 MB is actually in RAM; most of
  the rest is reserved by native libraries such as XGBoost and the ONNX embedding model). In a first series
  of runs, 13 leftover workers used up the Windows commit limit, and the 8-worker run then failed 42 of 372
  requests with `MemoryError` / "paging file is too small". After stopping the leftovers (free commit went
  from 1.5 GB to 9.9 GB) and changing `run_matrix.py` to stop the whole process tree, the clean re-run above
  had no failures. That first series is not reported in the tables.
- **Concurrent writes to SQLite.** SQLite allows one writer at a time; we set a 30 s busy timeout so a second
  writer waits instead of failing. No "database is locked" errors were seen.

## Docker stack: PostgreSQL + nginx + 3 API containers (9 Dec 2026)

Same laptop, same Locust file and request mix, 50 users, 60 s. `docker compose up -d --scale api=3`:
nginx (round robin) in front of 3 API containers with 2 uvicorn workers each (6 workers), PostgreSQL 16.
Raw files: `loadtest/results/docker_3x2w_u50_*.csv`.

| Setup | Requests | Failures | Requests/s | Median | 95th pct | 99th pct |
|---|---|---|---|---|---|---|
| Docker, 3 containers x 2 workers, PostgreSQL | 1,123 | 0 | 19.0 | 0.16 s | 2.5 s | 6.5 s |
| Windows, 8 workers, SQLite (from the table above) | 864 | 0 | 14.6 | 0.40 s | 5.9 s | 12 s |

Median per endpoint in the Docker run (ms): forecast 28, reorder 99, stock 160, shortages 160, auth 97,
requests (write) 180, policy search 370, ask (rule-based) 970, what-if 2,600.

- **nginx spreads the load evenly**: 30 health requests went 10 / 10 / 10 to the three containers
  (counted in each container's log).
- **Memory**: an idle API container used about 350 MB of RAM and 1.0-1.4 GB under this load; PostgreSQL about
  100 MB, nginx 5 MB.
- **Do not read the comparison as "Docker is faster".** Too many things differ: Linux instead of Windows,
  PostgreSQL instead of SQLite, 6 workers instead of 8, one run each. It shows that the multi-container
  setup works with no failures and is at least as fast; it does not isolate any single cause.

## Limits of this test

- Server and load generator share one laptop, so the numbers are lower than on separate machines, and each
  configuration was run once (60 s), so expect some run-to-run variation. During the Docker run other,
  unrelated containers were also running on the laptop (idle).
- All containers ran on one machine, so "3 API copies" shows that load balancing works, not that the system
  scales across machines.
- No LLM calls (see above). With the LLM on, the free Groq tier, not the server, limits the assistant.
