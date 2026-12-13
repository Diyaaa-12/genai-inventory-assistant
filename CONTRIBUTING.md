# Working on this project as a team

For Diya, Kartikey and Avinash. Read this once before your first change.

## 1. Understand the project (about 2 hours)

Read in this order:

| # | File | Gives you |
|---|---|---|
| 1 | `README.md` | What the app does, the results, how to run it |
| 2 | `docs/reference/GenAI-Inventory-Assistant-Final.pptx` | The approved proposal; the app must stay faithful to it |
| 3 | `docs/ARCHITECTURE.md` | Which slide became which code, plus diagrams |
| 4 | `docs/CODE_WALKTHROUGH.md` | Every file in reading order, with the functions to know |
| 5 | `docs/VIVA_PREP.md` | 111 likely viva questions; test yourself on them |
| 6 | `docs/LIMITATIONS.md` | What does not work well, and why (examiners ask about this) |

Then open the live app and click through all 9 pages as `admin` and as `viewer`:
https://genai-inventory-assistant-dpbc8ahndequuthwahjorl.streamlit.app

**Everyone must be able to explain every line**: the viva is individual. Split the reading if you like, then
explain your part to the others.

## 2. Run it on your laptop (about 15 minutes)

You need Python 3.11 and Git.

```powershell
git clone https://github.com/Diyaaa-12/genai-inventory-assistant.git
cd genai-inventory-assistant
py -3.11 -m venv $HOME\venvs\genai-inv              # keep the venv OUTSIDE OneDrive or other synced folders
$HOME\venvs\genai-inv\Scripts\Activate.ps1
pip install -r requirements-dev.txt                  # can take several minutes the first time
copy .env.example .env
python scripts/seed.py
python scripts/train.py
python scripts/make_decision_history.py
pytest -q                                            # expect: 102 passed
streamlit run app/streamlit_app.py                   # http://127.0.0.1:8501
```

This was checked on a fresh clone on 9 Dec 2026: the setup scripts took 49 s and all 88 tests at that time passed. No
`.env` key is needed for the tests.

### `.env`

- **Without a Groq key** the assistant uses its rule-based mode. Everything else works.
- **To try the LLM**, make your own free key at console.groq.com and put it in `.env` as `GROQ_API_KEY=...`.
- **Never commit `.env` or paste a key into chat or code.** `.gitignore` already blocks it.
- **Each free key allows about 15 LLM answers per day**, so use your own key for practice and keep the demo
  account's budget for exam day.

### Common Windows problems

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `.env` is not read | Notepad saved it as `.env.txt`: rename it |
| Slow installs or "file in use" errors | The venv is inside OneDrive; create it outside, as above |
| ₹ sign crashes a script in the terminal | `$env:PYTHONIOENCODING = "utf-8"` |
| API feels slow | Use `127.0.0.1`, not `localhost` |

## 3. Making a change

**Never push straight to `main`.** The live app redeploys from `main` shortly after every push, so a broken
`main` means a broken demo. Work on a branch and merge through a pull request:

```powershell
git switch main
git pull                                   # start from everyone's latest work
git switch -c kartikey/supplier-page       # your name / what you are doing
# ... make the change ...
pytest -q                                  # must stay green
streamlit run app/streamlit_app.py         # click through the pages you touched
git add <the files you changed>            # not "git add ." blindly; check git status first
git commit -m "Add supplier reliability page"
git push -u origin kartikey/supplier-page
```

Then on GitHub:
1. Open a **pull request** into `main`.
2. Ask a teammate to read it. They should be able to explain it in the viva too.
3. Merge it.
4. Everyone runs `git pull` on `main`.

**If `git pull` reports a conflict:**
1. Open the file and keep the right lines between `<<<<<<<` and `>>>>>>>`.
2. Delete the markers.
3. Run `pytest -q`, then `git add <file>` and `git commit`.

If unsure, ask before forcing anything. Never use `git push --force` on `main`.

**Avoiding conflicts:** tell the group which files you are changing. Two people editing
`inventory_ai/agents/tools.py` at the same time is the most likely conflict.

## 4. How to add things

`docs/EXTENDING.md` has a tested recipe, with exact code, for each of these:
- a tool for the assistant
- a page
- a policy rule (no code)
- a department
- a forecast feature
- an API endpoint
- a what-if lever

It is also the plan for the **live feature on exam day**, so practise one recipe each before the exam, on a
branch you then delete.

## 5. Project rules (keep the code explainable)

1. **Calculations live in `inventory_ai/`, layout lives in `app/views/`.** A page never computes a number itself.
2. **The LLM never calculates.** Every number comes from a tool in `inventory_ai/agents/tools.py`.
3. **Every file starts with a docstring** saying what it does and why it exists. Add type hints, keep functions
   small, and put a comment on every formula.
4. **All data is generated (synthetic)**: say so in reports and the viva, and never present an estimate as a
   measured result. Pages start with `page_header(...)`; colours live in `.streamlit/config.toml`.
5. **Write down what fails or is limited** in `docs/LIMITATIONS.md`, with the date.
6. **Add or update a test** in `tests/` for new logic. `tests/test_app.py` renders every page automatically.
7. **Keep it simple.** If you cannot explain a library in the viva, do not add it.

## 6. What never goes into the repo

The following are already ignored; `git status` should not show them:
- `.env` (keys)
- `data/*.db`, `data/chroma/`, `models/*`: generated by the scripts
- the project report (`report/`) and raw load-test output (`loadtest/results/`)

## 7. Rebuilding after a change to data or models

| You changed | Run |
|---|---|
| `inventory_ai/data/generate.py`, departments, items | `python scripts/seed.py`, `python scripts/train.py`, `python scripts/make_decision_history.py` |
| `inventory_ai/forecasting/*` | `python scripts/train.py` |
| A policy in `inventory_ai/rag/policies/` | nothing: the search index rebuilds itself |
| Only `app/` or `api/` | nothing: restart Streamlit / uvicorn |

The live app builds its data and models only when its database is empty (on a fresh start, about a minute). After
merging a change to data or forecasting, the app owner (Diya) should reboot it from the Streamlit Cloud dashboard
(Manage app → Reboot app) so it rebuilds them.
