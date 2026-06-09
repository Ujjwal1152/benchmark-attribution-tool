# Benchmark Attribution Tool

An interactive tool to compare a portfolio's returns against a global benchmark
and break the difference down by **sector** and **asset class**. Data comes
from Yahoo Finance via `yfinance`.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

A browser tab opens with the UI. In the sidebar:

1. Enter your **tickers and weights** in the table (add/remove rows freely — weights are renormalised to 100%).
2. Pick a **benchmark** — US (S&P 500, Nasdaq, Dow, Russell), India (Nifty 50, Sensex), China (Shanghai, CSI 300, Hang Seng), Japan (Nikkei, TOPIX), Europe (Euro Stoxx, DAX, CAC, FTSE), plus Korea, Brazil, Canada, Australia, EM, bonds, gold.
3. Choose a **period** preset (1mo → Max, or YTD) or a **custom date range**.
4. Click **Run attribution**.

## What you get

- **Performance** — cumulative growth-of-$1 chart for portfolio vs. benchmark, plus total return, CAGR, annualised volatility, Sharpe, and max drawdown.
- **Sector** — each sector's weight, return, and contribution to the portfolio's total return, as a table and bar chart.
- **Asset Class** — the same breakdown by asset class (Equity, ETF/Fund, Crypto, etc.).
- **Holdings** — per-position detail, downloadable as CSV.

## Methodology

Returns are price-based and dividend-adjusted (`auto_adjust=True`).

- Holding return over the window: `r_i = P_end / P_start − 1`
- Portfolio return (static buy-and-hold weights): `R_p = Σ wᵢ·rᵢ`
- Active return: `A = R_p − R_b`
- Per-group **contribution**: `C_g = Σ_{i∈g} wᵢ·rᵢ`. Contributions sum exactly to `R_p`, so they show how each sector / asset class built the portfolio's return. The cumulative chart uses a buy-and-hold value series, so its endpoint matches the headline return.

Sector and asset-class tags come from Yahoo metadata and may be missing for some
funds (shown as `Fund / Diversified` or `Other`).

### Optional: Brinson-Fachler decomposition

`attribution.run_attribution(..., bench_sector_weights={...})` returns a
Brinson-Fachler split of the active return into **allocation**, **selection**,
and **interaction** effects per sector. This requires you to supply the
benchmark's sector weights (e.g. published S&P 500 GICS weights), since index
constituents aren't reliably available through `yfinance`.

## Files

- `app.py` — Streamlit UI.
- `attribution.py` — data download + attribution engine (no UI dependencies; unit-testable).
- `requirements.txt` — dependencies.

## Notes

- Requires internet access to reach Yahoo Finance.
- Use Yahoo symbol conventions: Indian stocks `RELIANCE.NS`, indices `^NSEI`, `^N225`, crypto `BTC-USD`.
