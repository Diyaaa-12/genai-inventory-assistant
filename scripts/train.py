"""Command-line entry point for the nightly batch job: backtest, retrain, precompute forecasts.

Usage (from the project root, after scripts/seed.py):
    python scripts/train.py            # 4-fold backtest (about 1 minute)
    python scripts/train.py --folds 1  # quicker
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `inventory_ai` importable

import pandas as pd  # noqa: E402

from inventory_ai.db.session import engine  # noqa: E402
from inventory_ai.forecasting.pipeline import run_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=4, help="walk-forward backtest folds of 28 days")
    args = parser.parse_args()

    report = run_training(engine, n_folds=args.folds)
    s = report.scores
    pd.set_option("display.width", 160)
    print(f"\nTrained {report.footfall_version} and {report.demand_version}")
    print("\nBacktest WAPE (lower is better), synthetic data:")
    table = s[s["level"] != "item"].pivot_table(index=["target", "key"], columns="method", values="wape")
    print((table * 100).round(1).astype(str).add(" %").to_string())
    items = s[s["level"] == "item"].pivot(index="key", columns="method", values="wape")
    worse = items[items["xgboost"] > items[["seasonal_naive", "moving_avg_28"]].min(axis=1)]
    print(f"\nItems where XGBoost does NOT beat the best baseline: {', '.join(worse.index) or 'none'}")
    cov = s[(s["method"].isin(["xgboost", "prophet"])) & (s["level"] == "overall")]
    for r in cov.itertuples():
        print(f"P10-P90 coverage {r.target}: {r.interval_coverage:.0%} (ideal 80%)")
    print(f"\nForecasts written: {len(report.footfall_forecast)} footfall days, "
          f"{len(report.demand_forecast)} item-days")


if __name__ == "__main__":
    main()
