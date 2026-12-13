# Limitations

Recorded honestly as they are found, phase by phase.

## Data (Phase 1)
- **All data is synthetic** (`inventory_ai/data/generate.py`, seed 42). The generator encodes our
  own assumptions about how footfall drives usage, so forecast accuracy measured on it shows the
  pipeline works end to end. It does not prove accuracy on a real complex.
- Festival dates are approximate, and convention and cinema-release dates are invented.
- Stockouts are not simulated: recorded usage is assumed equal to true demand (no censored demand).
- Lead-time history is about 50 consolidated orders per supplier; delays are random, not seasonal.

## Forecasting (Phase 2)
- **Only two years of history.** Prophet warns that yearly seasonality is under-identified with
  less than about 2 years of data (the backtest folds have 1.7–1.9 years). We use a smooth yearly curve
  (6 Fourier terms) to limit this.
- **Confidence ranges are slightly too narrow.** In the 4-fold backtest the P10–P90 band contained
  the actual value 73% of the time for footfall and 73% for item demand; the ideal is 80%. Reasons:
  Prophet's interval mainly reflects trend uncertainty, and recursive demand forecasting feeds
  P50 values back as lags, which understates uncertainty further out. Safety stock therefore uses
  σd from the backtest errors, not the width of the band.
- **XGBoost does not beat the baselines for every item.** In the run recorded in `docs/MODEL_RESULTS.md`,
  LED tube lights (FM03) were forecast better by the 28-day moving average. Maintenance items are
  low-volume and lumpy, so all methods have high WAPE (about 40%) there.
- **Training uses actual footfall, forecasting uses Prophet's forecast.** The backtest feeds the
  demand model Prophet's footfall forecast, so the reported WAPE includes both models' errors.
- **Hyper-parameters are fixed, not tuned.** Tuning would need a separate time-based validation split.

## Inventory and priority (Phase 3)
- **Reorder points only look one lead time ahead** (the deck's formula). An event 10 days away does
  not change today's order; it shows up when planning closer to the event. The what-if simulator has a
  "plan as of N days from today" option to show this. The projected stock on that day assumes no
  deliveries other than what is already in transit.
- **Lead-time variability dominates safety stock** for most items (σLT ≈ 0.5–1.5 days times a high
  daily demand), so safety stocks are large compared with the slide's illustrative 250 / 180 / 100.
- **Event effects in the what-if come from Prophet's learned averages.** A new convention gets the average
  convention-day effects, so it cannot describe a convention that is unusually large or small.
- **Learned weights are demonstrated on synthetic decisions** (`scripts/make_decision_history.py`,
  labelled `synthetic = True`). With 120 noisy decisions the learner recovers the two most important
  criteria (urgency, criticality) but not the exact order of the two least important.
- **Service levels currently come from config defaults** (98 / 95 / 90 %); Phase 4 reads them from the
  policy documents.

## Agents, RAG and approvals (Phase 4)
- **The LLM path is not yet tested against the live Groq API** (no API key on the development machine when
  Phase 4 was built). Tool calling, the agent loop and delegation are tested with a scripted fake LLM; the
  rule-based fallback is tested end to end.
- **RAG evaluation uses 20 questions we wrote ourselves** with labels we chose, so it is a small, possibly
  optimistic test, not an independent benchmark.
- **Policies are short documents we wrote** for the synthetic complex; they are not real company policy.
- **The grounding check ignores whole numbers from 0 to 10** (list numbers, "3 departments"), so a wrong
  small number would not be flagged. Since 13 Dec 2026 it also
  flags a real number written next to the wrong item (see the last section for what it still misses).
- **The rule-based fallback recognises only simple phrasings** for scenarios ("+20%", "2 days delay",
  "cancel the convention"), and it always reports the single top-ranked shortage.
- **The admin approval threshold is Rs 25,000** (POL-002), lower than the Rs 50,000 example in the brief,
  so both approval paths appear with our synthetic order values. It is one line in the policy file.

## User interface and live LLM (Phase 5)
- **The model named in the brief, `llama-3.3-70b-versatile`, is no longer served by Groq** (HTTP 404
  "model_not_found" when tested on 8 Dec 2026). The default is now `openai/gpt-oss-120b`, the largest
  tool-calling model the key can use; `GROQ_MODEL` in `.env` changes it. Any Groq error (no key, wrong key,
  404, rate limit after retries) falls back to the rule-based answer instead of crashing.
- **The free Groq tier allows 8,000 tokens per minute** (same for every model on our key). The first live
  test of the agent loop used 66,495 tokens and 296 s for one question and ended with no answer (42 tool
  calls, step limit hit). After compacting tool results sent to the LLM (full results are still used for
  grounding), returning only the department agent's answer to the Coordinator, low reasoning effort, a
  department step limit of 4 and a forced final answer on the last step, the same question took 13,501 tokens
  and 48 s. LLM answers are still much slower than the rule-based mode (about 1 s); the Assistant page has a
  "Use the LLM" switch for the demo.
- **The free tier also allows only 200,000 tokens per day**, about 15 LLM answers at ~13,000 tokens each.
  Our own testing on 8 Dec 2026 used the whole day's budget; after that every question fell back to the
  rule-based mode (which still answered correctly, with grounded numbers and verified citations). On the exam
  day, do not spend the budget on rehearsals, or use a paid Groq tier. A daily-limit error now fails at once
  instead of retrying.
- **The LLM can put a correct number in the wrong place.** In one live answer it reported the all-department
  count of items below reorder point (19) as each department's count. The grounding check cannot catch this
  (the number exists in a tool result). The tool-call trace is shown so a human can check.
- **LLM answers vary between runs** (temperature 0.1, and the model chooses which tools to call), so the
  numbers above are single measurements, not averages.
- **Login is a demo login**: passwords are hashed (PBKDF2), but the demo accounts and passwords are printed
  on the sign-in page on purpose, and the session lives only in the browser tab.
- **Reloading the page or opening a page URL directly signs you out** (Streamlit keeps the login in the
  session); a deep link while signed out shows "Page not found" and the sign-in page.
- **Pages are tested by rendering them** (tests/test_app.py, admin and viewer), not by clicking every
  button; the Assistant → Approvals → Audit log flow was checked by hand in the browser.
- **One audit-log bug was found only by hand**: the filter crashed once the log had entries; it was fixed
  and the smoke tests now run on a database copy that has entries.

## API, Docker and load test (Phase 6)
- **Docker was tested on one laptop only, after a fight with Docker Desktop.** Docker Desktop first crashed on
  start ("The file cannot be accessed by the system"): old socket files left in its data folders could not be
  deleted; moving those folders aside fixed it. Then the build failed twice at the same step, a time-out while
  downloading Chroma's embedding model; the Dockerfile now retries that download up to 5 times. After that,
  PostgreSQL, the `init` seeding/training (63 s), nginx with 3 API copies and the UI all worked (9 Dec 2026).
- **The same code gives slightly different forecasts on Linux (Docker) and Windows.** With the same data and
  seeds, the 28-day P50 total for paper cups (FC02) was 33,156 in the container and 33,382 on Windows (-0.7%),
  enough to change the rounded order from 4,500 to 4,300 (orders are rounded to pack size). Prophet's Stan
  build and XGBoost's floating-point work differ between platforms. Results are reproducible on one platform,
  not across platforms.
- **Times in the container are UTC** (the audit log shows 19:18 for 00:48 Indian time); the SQLite runs on the
  laptop use local time. The demo dates themselves are fixed in config, so plans are not affected.
- **The image is large (3.75 GB on disk)**: Prophet, XGBoost, SHAP, Chroma and its embedding model. A first
  build took about 15 minutes on our connection.
- **Load-test numbers come from one laptop** running both the server and Locust, one 60 s run per setting,
  SQLite, no LLM. See LOAD_TEST.md for the exact setup.
- **Each API worker commits about 2 GB of virtual memory** (Prophet, XGBoost, SHAP and the embedding model
  are all loaded), so the number of workers is limited by memory, not only by CPU cores.
- **API tokens cannot be revoked before they expire** (8 hours): they are checked by signature only, with no
  server-side list. Changing API_SECRET logs everyone out. A demo secret is used if API_SECRET is not set
  (the API logs a warning; docker-compose refuses to start without it).
- **No HTTPS and no rate limiting** in the API itself; in a real deployment both belong in the load balancer.

## Deployment on Streamlit Community Cloud (Phase 7)
- **Live app:** https://genai-inventory-assistant-dpbc8ahndequuthwahjorl.streamlit.app (deployed 9 Dec 2026,
  Python 3.11, GROQ_API_KEY in the app's Secrets). All 9 pages were checked by hand as admin; one live LLM
  question ("Who has to approve an order worth 30,000 rupees?") answered correctly with a verified POL-002
  citation in 1.75 s and 2,955 tokens.
- **The data on the cloud copy is not permanent.** The app uses SQLite on the server's disk, which is wiped
  when Streamlit restarts or wakes the app; it then regenerates the same synthetic data and retrains on first
  open (forecasts are reproducible). Requests, approvals and audit entries made on the live app are lost then.
  A permanent copy would set DATABASE_URL to a hosted PostgreSQL database (no code change).
- **The app sleeps after a few days without visitors**; open it at least 15 minutes before a demo. Waking it
  on 10 Dec 2026 took about 13 minutes of seeding and training on the free server (about 1 minute on our laptop).
- **The demo passwords are shown on the public sign-in page**, so anyone with the link can sign in, also as
  admin. Acceptable for synthetic data and a demo; a real deployment would need real accounts.
- **Free tier limits:** about 2.7 GB of memory and 2 CPU cores at most, shared Groq daily token budget
  (200,000 tokens/day) between the laptop and the live app.

## UI redesign and report screenshots (Phase 9, 10 Dec 2026)

- **A live LLM answer cited a policy that does not exist.** Question (as admin, LLM on): "Food court stock looks
  low for the convention weekend. What should we order?" (14.2 s, 9,494 tokens). The answer cited
  "POL-FC-R1 v1.2"; the citation guardrail flagged it on screen ("Cited but never retrieved (possibly
  invented)"), as designed. The trace shows the Food Court agent never called `retrieve_policy`.
- **The same answer generalised from one item.** The agent ran `compute_reorder` only for FC01 (order 500) and
  then recommended 500 for FC01, FC02 and FC05. The plan's real orders are 500, 4,500 and 3,750. The number
  check passed because 500 does appear in a tool result: the guardrail checks that numbers come from tools,
  not that they are applied to the right item. **Fixed on 13 Dec 2026**, see the next section.
- **The citation check shortened the invented id** to "FC-R1 v1.2" in its warning. Fixed on 13 Dec 2026.
- **The stockout-days metric assumes a single order per item.** With the recommended orders, 393 item-days
  are still short (424 without), because later re-orders within the 28 days are not simulated.
- **The UI no longer shows a "synthetic data" banner** (team decision). The data is still generated, and the
  README, docs and report say so.

## Per-item number check (13 Dec 2026)

`check_items()` in `guardrails.py` flags a real number written next to an item the tools did not give it for.
Replaying the saved answer of 10 Dec now gives the warning "500 (FC02, FC05)". Two holes were closed as well:
- a department agent's reply is LLM text and no longer counts as a source (an invented number in it used to
  confirm itself);
- the percentage rule (0.98 = 98%) now applies only to shares up to 1 (a 5 used to "confirm" 500).

What it still misses:
- **Sentences that name no item** are skipped, unless they say "each" or are bullets under an item.
- **The right item but the wrong quantity type**, e.g. "order 5,664 paper cups" when 5,664 is the stock.
- **Numbers that belong to no item** (totals, policy text, the user's question) are accepted for every item.
- **Statements without a number.** In a live run on 13 Dec (same question, 21.4 s, 10,392 tokens) the answer
  said all other packaging items were above their reorder points. That is false: paper cups (FC02) and straws
  (FC05) are below. No number was wrong, so nothing was flagged except an invented policy name. The
  model also raised a PENDING request without being asked to. The Dashboard, which uses no LLM, lists every
  shortage correctly, and a human must still approve the request.
