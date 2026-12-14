"""Page 9 - Data upload: CSV import of usage or inventory with validation; optional retrain (admin)."""
import pandas as pd
import streamlit as st
from sqlalchemy.orm import Session

from app.common import can_manage, current_user, refresh, page_header
from inventory_ai import config
from inventory_ai.audit import log_event
from inventory_ai.data.csv_import import REQUIRED, import_inventory, import_usage, known_skus, validate_csv
from inventory_ai.db.session import engine

page_header("Data upload", "Import daily usage or current stock from a CSV file; every row is checked first.")
st.markdown("Upload a **usage** file (daily consumption) or an **inventory** file (current stock). Each row is "
            "checked by a pydantic model, then the whole table is checked for duplicates and unknown items. "
            "Nothing is saved unless the whole file passes (policy POL-010).")

kind = st.radio("File type", ["usage", "inventory"], horizontal=True)
st.caption(f"Required columns: {', '.join(REQUIRED[kind])}")
sample = config.SYNTHETIC_CSV_DIR / ("usage.csv" if kind == "usage" else "inventory.csv")
if sample.exists():
    sample_df = pd.read_csv(sample)
    data = (sample_df.tail(200) if kind == "usage" else sample_df).to_csv(index=False)
    st.download_button(f"Download a sample {kind} file", data, f"sample_{kind}.csv", "text/csv")

file = st.file_uploader("CSV file", type="csv")
if file is not None:
    try:
        df = pd.read_csv(file)
    except Exception as exc:   # not a readable CSV
        st.error(f"Could not read the file: {exc}")
        st.stop()
    with Session(engine) as s:
        result = validate_csv(df, kind, known_skus(s))
    if not result.ok:
        st.error(f"❌ {len(result.errors)} problem(s) found. Nothing was imported.")
        st.dataframe(pd.DataFrame({"problem": result.errors}), hide_index=True, width="stretch")
        st.stop()
    st.success(f"✅ {len(result.clean)} rows passed validation.")
    st.dataframe(result.clean.head(20), hide_index=True, width="stretch")
    if not can_manage():
        st.info("🔒 Viewers can validate files but not import them.")
        st.stop()
    if st.button("Import into the database", type="primary"):
        with Session(engine) as s:
            n = (import_usage if kind == "usage" else import_inventory)(s, result.clean)
            log_event(s, current_user()["username"], f"csv_import_{kind}", {"rows": n, "file": file.name})
            s.commit()
        refresh()
        st.success(f"Imported {n} rows. Stock-based pages update now; new usage affects forecasts after a retrain.")

if current_user()["role"] == "admin":
    st.divider()
    st.subheader("Retrain forecasts (admin)")
    st.caption("Runs the nightly batch job now: 4-fold backtest, retrain Prophet and XGBoost, precompute 28 days "
               "(about 1 minute). Also redraws the past forecast vs actual graph from the data now stored.")
    if st.button("Retrain now"):
        from inventory_ai.forecasting.pipeline import run_training
        with st.spinner("Training..."):
            report = run_training(engine)
        with Session(engine) as s:
            log_event(s, current_user()["username"], "retrain", {"footfall": report.footfall_version, "demand": report.demand_version})
            s.commit()
        refresh()
        st.success(f"Trained {report.footfall_version} and {report.demand_version}.")
