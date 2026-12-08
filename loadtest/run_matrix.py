"""Run the Locust test for several (API workers, users) settings and save the results.

Why this file exists: docs/LOAD_TEST.md must report real, repeatable numbers. For each
setting this script copies the database (the test writes requests), starts the API with
N worker processes, runs Locust headless and saves Locust's CSV files to loadtest/results/.

Usage:
    python loadtest/run_matrix.py                       # the default matrix below
    python loadtest/run_matrix.py --runs 4x50 8x50 --seconds 60
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "loadtest" / "results"
HOST = "http://127.0.0.1:8000"     # not "localhost": on Windows that adds ~0.2 s per new connection (IPv6 first)
DEFAULT_RUNS = ["1x20", "4x20", "4x50", "8x50"]   # "<workers>x<users>"


def wait_for_api(timeout: float = 120) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(HOST + "/health", timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError("API did not start")


def stop_tree(proc: subprocess.Popen) -> None:
    """Stop uvicorn AND its worker processes. On Windows, terminate() stops only the parent and
    leaves the workers running (each holds ~2 GB of committed memory), which spoils later runs."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
    proc.wait(timeout=30)


def run(workers: int, users: int, seconds: int) -> None:
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(ROOT / "data" / "inventory.db", tmp / "inventory.db")
    env = {**os.environ, "DATABASE_URL": f"sqlite:///{(tmp / 'inventory.db').as_posix()}",
           "API_SECRET": "load-test-secret"}
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000",
                            "--workers", str(workers), "--log-level", "warning"], cwd=ROOT, env=env)
    try:
        wait_for_api()
        name = f"w{workers}_u{users}"
        print(f"--- {workers} workers, {users} users, {seconds} s", flush=True)
        subprocess.run([sys.executable, "-m", "locust", "-f", "loadtest/locustfile.py", "--host", HOST, "--headless",
                        "-u", str(users), "-r", "5", "-t", f"{seconds}s", "--csv", str(RESULTS / name),
                        "--only-summary"], cwd=ROOT, check=False)
    finally:
        stop_tree(api)
        time.sleep(2)                          # let the port close before the next run
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for r in args.runs:
        workers, users = map(int, r.split("x"))
        run(workers, users, args.seconds)


if __name__ == "__main__":
    main()
