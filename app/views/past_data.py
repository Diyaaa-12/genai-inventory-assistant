"""Page 10 - Past data: what was really recorded on each date (visitors, items used), as a bar or line graph."""
from datetime import timedelta

import pandas as pd
import streamlit as st

from app.charts import DEPT_COLOR, SERIES, history_chart
from app.common import load_table, page_header
from inventory_ai.history import PERIODS, by_period

page_header("Past data", "Pick any dates and see what was recorded: visitors, or how much of an item was used.")

items = load_table("SELECT id, sku, name, department_code, unit FROM items ORDER BY id").set_index("sku")

# ---------------------------------------------------------------- what to show
c1, c2 = st.columns(2)
what = c1.selectbox("Show", ["Visitors", *items.index],
                    format_func=lambda s: s if s == "Visitors" else f"{s} · {items.loc[s, 'name']}")
if what == "Visitors":
    df = load_table("SELECT date, total AS value FROM footfall ORDER BY date", ("date",))
    unit, color = "visitors", SERIES[0]
else:
    item = items.loc[what]
    df = load_table(f"SELECT date, quantity AS value FROM usage WHERE item_id = {int(item['id'])} ORDER BY date",
                    ("date",))
    unit, color = item["unit"], DEPT_COLOR[item["department_code"]]
if df.empty:
    st.info("Nothing has been recorded for this yet.")
    st.stop()

first, last = df["date"].min().date(), df["date"].max().date()
dates = c2.date_input("Dates (from – to)", (max(first, last - timedelta(days=29)), last), min_value=first,
                      max_value=last, format="DD/MM/YYYY", help="For a single day, click the same date twice.")
if len(dates) != 2:                       # only the first date has been clicked so far
    st.info("Now pick the end date.")
    st.stop()
c3, c4 = st.columns(2)
period = c3.segmented_control("Add up by", list(PERIODS), default="Day") or "Day"
kind = c4.segmented_control("Graph", ["Bar", "Line"], default="Bar") or "Bar"

# ---------------------------------------------------------------- numbers and graph
daily = by_period(df, *dates)
if daily.empty:
    st.info("Nothing was recorded on these dates.")
    st.stop()
top = daily.loc[daily["value"].idxmax()]
m1, m2, m3 = st.columns(3)
m1.metric("Total", f"{daily['value'].sum():,.0f} {unit}", border=True)
m2.metric("Average per day", f"{daily['value'].mean():,.0f} {unit}", border=True)
m3.metric("Highest day", f"{top['date']:%a %d %b %Y}", f"{top['value']:,.0f} {unit}", delta_color="off",
          delta_arrow="off", border=True)

shown = by_period(df, *dates, period)
cal = load_table("SELECT date, name FROM calendar_events", ("date",))
events = cal.groupby("date")["name"].agg("; ".join).reindex(daily["date"]).dropna()
st.plotly_chart(history_chart(shown, kind, color, f"{unit} per {period.lower()}", period,
                              events if period == "Day" else None), width="stretch")
cut = shown[shown["days"] < shown["full_days"]]
if len(cut):
    st.caption(f":material/info: Looks low only because the {period.lower()} is not complete: "
               + "; ".join(f"{r.date:%d %b %Y} has {r.days} of {r.full_days} days" for r in cut.itertuples()) + ".")

# ---------------------------------------------------------------- the same numbers as a table
table = pd.DataFrame({"date": shown["date"].dt.date, unit: shown["value"].round(1)})
if period == "Day":
    table["event"] = shown["date"].map(events).fillna("")
else:
    table = table.rename(columns={"date": f"{period.lower()} starting"})
    table["days counted"] = shown["days"]
with st.expander(f"See the numbers ({len(table)} rows)"):
    st.dataframe(table.iloc[::-1], hide_index=True, width="stretch")      # newest first
    st.download_button("Download as CSV", table.to_csv(index=False), f"past_data_{what}.csv", "text/csv",
                       icon=":material/download:")
