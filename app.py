"""
Benchmark Attribution Tool — Streamlit UI
=========================================
Compare a portfolio's returns against a global benchmark and break the
difference down by sector and asset class.

Run with:
    pip install -r requirements.txt
    streamlit run app.py

The UI lets you:
  * enter tickers + weights in an editable table
  * pick any of ~30 global benchmarks (US, India, China, Japan, Europe, ...)
  * choose a period preset or custom date range
  * view performance comparison, sector attribution and asset-class attribution
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import attribution as att

st.set_page_config(page_title="Benchmark Attribution Tool", page_icon="📊", layout="wide")

# ---------------------------------------------------------------------------
# Sidebar — inputs
# ---------------------------------------------------------------------------
st.sidebar.title("📊 Portfolio Inputs")

DEFAULT_PORTFOLIO = pd.DataFrame({
    "Ticker": ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "JNJ"],
    "Weight": [0.25, 0.20, 0.20, 0.15, 0.10, 0.10],
})

st.sidebar.caption("Enter tickers and weights. Weights are renormalised to 100%.")
editor = st.sidebar.data_editor(
    DEFAULT_PORTFOLIO,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "Ticker": st.column_config.TextColumn("Ticker", required=True),
        "Weight": st.column_config.NumberColumn("Weight", min_value=0.0, step=0.01, format="%.4f"),
    },
    key="portfolio_editor",
)

benchmark_label = st.sidebar.selectbox("Benchmark", list(att.BENCHMARKS.keys()), index=0)
benchmark_ticker = att.BENCHMARKS[benchmark_label]

use_custom = st.sidebar.checkbox("Use custom date range", value=False)
if use_custom:
    c1, c2 = st.sidebar.columns(2)
    start = c1.date_input("Start").isoformat()
    end = c2.date_input("End").isoformat()
    period = None
    period_kwargs = dict(start=start, end=end)
else:
    period_label = st.sidebar.select_slider(
        "Period", options=list(att.PERIODS.keys()), value="1 Year"
    )
    period = att.PERIODS[period_label]
    period_kwargs = dict(period=period)

run = st.sidebar.button("Run attribution", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Benchmark Attribution Tool")
st.markdown(
    "Compare your portfolio against a global benchmark and see **what drove the "
    "difference**, broken down by **sector** and **asset class**."
)


def _pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.2%}"


def _style_pct(df, cols):
    fmt = {c: "{:.2%}" for c in cols if c in df.columns}
    return df.style.format(fmt)


if not run:
    st.info("Set up your portfolio in the sidebar and click **Run attribution**.")
    st.stop()

tickers = [str(t).strip().upper() for t in editor["Ticker"].tolist() if str(t).strip()]
weights = [float(w) for t, w in zip(editor["Ticker"], editor["Weight"]) if str(t).strip()]

if not tickers:
    st.error("Add at least one ticker.")
    st.stop()

try:
    with st.spinner("Downloading prices and computing attribution…"):
        res = att.run_attribution(
            tickers=tickers,
            weights=weights,
            benchmark_ticker=benchmark_ticker,
            **period_kwargs,
        )
except Exception as e:
    st.error(f"Could not complete attribution: {e}")
    st.stop()

for w in res.warnings:
    st.warning(w)

# ---------------------------------------------------------------------------
# Top-line metrics
# ---------------------------------------------------------------------------
m1, m2, m3 = st.columns(3)
m1.metric("Portfolio Return", _pct(res.portfolio_return))
m2.metric(f"Benchmark ({benchmark_ticker})", _pct(res.benchmark_return))
m3.metric("Active Return", _pct(res.active_return),
          delta=_pct(res.active_return))

tab_perf, tab_sector, tab_asset, tab_holdings = st.tabs(
    ["📈 Performance", "🏭 Sector", "🧱 Asset Class", "📋 Holdings"]
)

# --- Performance ---
with tab_perf:
    st.subheader("Cumulative growth of $1")
    if not res.cumulative.empty:
        st.line_chart(res.cumulative)
    st.subheader("Summary statistics")
    st.dataframe(
        _style_pct(res.stats, ["Total Return", "Annualised (CAGR)",
                               "Volatility (ann.)", "Max Drawdown"]).format(
            {"Sharpe": "{:.2f}"}),
        use_container_width=True,
    )

# --- Sector attribution ---
with tab_sector:
    st.subheader("Contribution to portfolio return by sector")
    st.caption("Contribution = Σ (weight × return) within each sector; "
               "contributions sum to the total portfolio return.")
    st.bar_chart(res.sector_table["Contribution"])
    st.dataframe(
        _style_pct(res.sector_table,
                   ["Weight", "Contribution", "Group Return", "% of Port Return"]),
        use_container_width=True,
    )

# --- Asset class attribution ---
with tab_asset:
    st.subheader("Contribution to portfolio return by asset class")
    st.bar_chart(res.asset_class_table["Contribution"])
    st.dataframe(
        _style_pct(res.asset_class_table,
                   ["Weight", "Contribution", "Group Return", "% of Port Return"]),
        use_container_width=True,
    )

# --- Holdings detail ---
with tab_holdings:
    st.subheader("Per-holding detail")
    st.dataframe(
        _style_pct(res.holdings, ["Weight", "Return", "Contribution"]),
        use_container_width=True,
    )
    csv = res.holdings.to_csv().encode("utf-8")
    st.download_button("Download holdings as CSV", csv,
                       file_name="attribution_holdings.csv", mime="text/csv")

st.caption("Data via Yahoo Finance (yfinance). Returns are price-based, "
           "dividend-adjusted. Sector/asset-class tags come from Yahoo metadata "
           "and may be missing for some funds.")
