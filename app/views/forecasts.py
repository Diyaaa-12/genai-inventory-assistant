"""Page 2 - Forecasts: footfall (Prophet) and item demand (XGBoost P10-P90), past forecast vs actual,
accuracy vs baselines, SHAP."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.charts import DEPT_COLOR, SERIES, STATUS, band_chart, ink, past_chart, style
from app.common import dept_name, load_backtest, load_forecasts, load_past_forecasts, load_table, page_header
from inventory_ai import config
from inventory_ai.forecasting.metrics import interval_coverage, wape

page_header("Forecasts", "Footfall and item demand for the next 28 days, how accurate the models are, and why a forecast is what it is.")

fc = load_forecasts()
items = load_table("SELECT id, sku, name, department_code, unit FROM items ORDER BY id")
cal = load_table("SELECT date, kind, name FROM calendar_events", ("date",))
bt = load_backtest()

tab_ff, tab_item, tab_past, tab_acc, tab_shap = st.tabs(["Footfall", "Item demand", "Past forecast vs actual",
                                                         "Accuracy vs baselines", "Why this forecast? (SHAP)"])

# ---------------------------------------------------------------- footfall
with tab_ff:
    hist = load_table("SELECT date, total FROM footfall ORDER BY date", ("date",)).tail(84)
    f = fc[fc["kind"] == "footfall"]
    fig = band_chart(f["date"], f["p10"], f["p50"], f["p90"], "Footfall", SERIES[0],
                     hist["date"], hist["total"], unit="visitors per day")
    upcoming = cal[cal["date"] > pd.Timestamp(config.HISTORY_END)]
    for kind, label in (("convention", "convention"), ("cinema_release", "film release")):
        days = upcoming[upcoming["kind"] == kind]["date"]
        if len(days):
            fig.add_trace(go.Scatter(x=days, y=[f["p90"].max() * 1.05] * len(days), mode="markers", name=label,
                                     marker=dict(symbol="triangle-down" if kind == "convention" else "star",
                                                 size=10, color=ink("muted"))))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Model {f['model_version'].iloc[0]}: Prophet with weekly and yearly seasonality; festivals, "
               "convention days and film releases are passed as known holidays. The shaded band is the "
               "80% interval (P10 to P90).")

# ---------------------------------------------------------------- item demand
with tab_item:
    c1, c2 = st.columns([1, 2])
    dept = c1.selectbox("Department", list(config.DEPARTMENTS), format_func=dept_name)
    opts = items[items["department_code"] == dept]
    sku = c2.selectbox("Item", opts["sku"], format_func=lambda s: f"{s} · {opts.set_index('sku').loc[s, 'name']}")
    item = items.set_index("sku").loc[sku]
    hist = load_table(f"SELECT date, quantity FROM usage WHERE item_id = {int(item['id'])} ORDER BY date",
                      ("date",)).tail(56)
    f = fc[(fc["kind"] == "demand") & (fc["item_id"] == item["id"])]
    color = DEPT_COLOR[dept]   # from config.DEPARTMENTS, so a new department also has a colour
    st.plotly_chart(band_chart(f["date"], f["p10"], f["p50"], f["p90"], item["name"], color,
                               hist["date"], hist["quantity"], unit=item["unit"] + " per day"),
                    width="stretch")
    m1, m2, m3 = st.columns(3)
    m1.metric("Next 7 days (P50)", f"{f['p50'].head(7).sum():,.0f} {item['unit']}", border=True)
    m2.metric("Next 28 days (P50)", f"{f['p50'].sum():,.0f} {item['unit']}", border=True)
    peak = f.loc[f["p50"].idxmax()]
    m3.metric("Peak day", f"{peak['date']:%a %d %b}", f"{peak['p50']:,.0f} {item['unit']}", delta_color="off", delta_arrow="off", border=True)

# ---------------------------------------------------------------- past forecast vs actual (backward forecasting)
with tab_past:
    st.markdown("**If we had used this model in the past, would it have been right?** We go back in time, train only "
                "on the days before, forecast the next 28 days, and compare with what really happened (4 times).")
    past = load_past_forecasts()
    if past.empty:
        st.info("No past forecasts saved yet. An admin can create them with **Retrain now** on the Data upload page "
                "(about 1 minute).")
    else:
        c1, c2 = st.columns([2, 1])
        names = items.set_index("sku")["name"]
        what = c1.selectbox("Show", ["Visitors", *items["sku"]],
                            format_func=lambda s: s if s == "Visitors" else f"{s} · {names[s]}")
        span = c2.segmented_control("Old data", ["Tested days", "All old data"], default="Tested days")
        if what == "Visitors":
            actual = load_table("SELECT date, total AS value FROM footfall ORDER BY date", ("date",))
            p, f = past[past["kind"] == "footfall"], fc[fc["kind"] == "footfall"]
            color, unit = SERIES[0], "visitors"
        else:
            it = items.set_index("sku").loc[what]
            actual = load_table(f"SELECT date, quantity AS value FROM usage WHERE item_id = {int(it['id'])} "
                                "ORDER BY date", ("date",))
            p, f = past[past["item_id"] == it["id"]], fc[fc["item_id"] == it["id"]]
            color, unit = DEPT_COLOR[it["department_code"]], it["unit"]
        if span != "All old data":
            actual = actual[actual["date"] >= p["date"].min()]
        st.plotly_chart(past_chart(actual, p, f, color, unit + " per day"), width="stretch")
        m1, m2, m3 = st.columns(3)
        m1.metric("Average error", f"{wape(p['actual'], p['p50']):.1%}", border=True,
                  help="WAPE = Σ|actual − forecast| / Σ actual over the tested days. Lower is better.")
        m2.metric("Days inside the range", f"{interval_coverage(p['actual'], p['p10'], p['p90']):.0%}", border=True,
                  help="Share of tested days where the actual value was between P10 and P90. The target is 80%.")
        m3.metric("Days tested", f"{len(p)}", f"{p['date'].min():%d %b} – {p['date'].max():%d %b %Y}",
                  delta_color="off", delta_arrow="off", border=True)
        st.caption("Grey = what really happened. Solid line = what the model would have forecast, without seeing "
                   "those days. Dotted line = the forecast for the next 28 days.")

# ---------------------------------------------------------------- accuracy
with tab_acc:
    st.markdown("**Walk-forward backtest:** 4 folds × 28 days at the end of history, retrained before each "
                "fold. WAPE = Σ|actual − forecast| / Σ actual (lower is better).")
    table = bt[bt["level"] != "item"].pivot_table(index=["target", "key"], columns="method", values="wape") * 100
    table = table.rename(index=lambda k: dept_name(k) if k in config.DEPARTMENTS else k)
    st.dataframe(table.round(1), width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%.1f %%") for c in table.columns})
    per_item = bt[bt["level"] == "item"].pivot(index="key", columns="method", values="wape")
    per_item["XGBoost beats best baseline"] = per_item["xgboost"] < per_item[["seasonal_naive",
                                                                            "moving_avg_28"]].min(axis=1)
    losers = per_item.index[~per_item["XGBoost beats best baseline"]].tolist()
    if losers:
        st.warning(f"XGBoost does **not** beat the best baseline for {', '.join(losers)}.")
    fig = go.Figure()
    for i, m in enumerate(["xgboost", "moving_avg_28", "seasonal_naive"]):
        fig.add_trace(go.Bar(x=per_item.index, y=per_item[m] * 100, name=m, marker_color=SERIES[i]))
    st.plotly_chart(style(fig, y_title="WAPE %").update_layout(barmode="group"), width="stretch")
    cov = bt[(bt["level"] == "overall") & bt["interval_coverage"].notna()]
    st.caption("P10–P90 coverage (ideal 80%): " + ", ".join(f"{r.target} {r.interval_coverage:.0%}"
                                                            for r in cov.itertuples()))

# ---------------------------------------------------------------- SHAP
with tab_shap:
    from inventory_ai.forecasting.explain import explain_forecast
    from inventory_ai.forecasting.store import latest_model_dir

    c1, c2 = st.columns(2)
    sku_s = c1.selectbox("Item ", items["sku"], format_func=lambda s: f"{s} · {items.set_index('sku').loc[s, 'name']}")
    dates = sorted(fc[fc["kind"] == "demand"]["date"].unique())
    default = dates.index(pd.Timestamp("2026-12-18")) if pd.Timestamp("2026-12-18") in dates else 0
    day = c2.selectbox("Date", dates, index=default, format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b %Y"))
    exp = explain_forecast(sku_s, str(pd.Timestamp(day).date()))
    st.markdown(f"**{items.set_index('sku').loc[sku_s, 'name']} on {pd.Timestamp(day):%d %b}:** the model starts "
                f"from an average of **{exp.base_units:,.0f}** and each feature pushes it up or down, ending at "
                f"the forecast **{exp.forecast_units:,.0f}** (P50).")
    c = exp.contributions.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=c["contribution_units"], y=[f"{f} = {v:.2f}" if isinstance(v, float) else f"{f} = {v}"
                                     for f, v in zip(c["feature"], c["value"])],
        orientation="h", marker_color=[STATUS["critical"] if v < 0 else SERIES[0] for v in c["contribution_units"]],
        hovertemplate="%{y}<br>%{x:+,.1f} units<extra></extra>"))
    st.plotly_chart(style(fig, height=420, x_title="effect on forecast (units)").update_layout(hovermode="closest"),
                    width="stretch")
    st.caption("Blue = pushes the forecast up, red = pushes it down. Values are SHAP contributions from the P50 "
               "model, converted to units of this item.")
    meta = json.loads((latest_model_dir("demand_xgb") / "meta.json").read_text())
    imp = pd.Series(meta["feature_importance"]).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=SERIES[0]))
    st.markdown("**Global feature importance** (mean |SHAP| across all items and forecast days)")
    st.plotly_chart(style(fig, height=380).update_layout(hovermode="closest"), width="stretch")
