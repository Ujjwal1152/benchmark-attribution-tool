"""
attribution.py
--------------
Core data + attribution engine for the Benchmark Attribution Tool.

This module is UI-agnostic (no Streamlit imports) so the logic can be unit
tested and reused. It pulls prices via yfinance, computes portfolio vs.
benchmark performance, and breaks the difference down by GICS sector and by
asset class.

Methodology (kept deliberately transparent):

  * Holding total return over the window:   r_i = P_end / P_start - 1
  * Portfolio total return:                 R_p = Σ w_i * r_i      (weights renormalised to 1)
  * Benchmark total return:                 R_b = single benchmark series
  * Active (excess) return:                 A   = R_p - R_b
  * Per-group contribution to the portfolio: C_g = Σ_{i in g} w_i * r_i
        -> contributions sum exactly to R_p, so they explain how each sector /
           asset class built the portfolio's return.
  * Optional Brinson-Fachler decomposition of the *active* return by sector,
    when benchmark sector weights and sector returns are supplied:
        Allocation_g = (w_p,g - w_b,g) * (r_b,g - R_b)
        Selection_g  =  w_b,g          * (r_p,g - r_b,g)
        Interaction_g= (w_p,g - w_b,g) * (r_p,g - r_b,g)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - allows importing the math without yfinance
    yf = None


# ---------------------------------------------------------------------------
# Benchmark catalogue (major global indices + common ETFs)
# ---------------------------------------------------------------------------
BENCHMARKS: Dict[str, str] = {
    # United States
    "S&P 500 (SPY)": "SPY",
    "S&P 500 Index (^GSPC)": "^GSPC",
    "Nasdaq 100 (QQQ)": "QQQ",
    "Dow Jones (DIA)": "DIA",
    "Total US Market (VTI)": "VTI",
    "Russell 2000 (IWM)": "IWM",
    # India
    "India - Nifty 50 (^NSEI)": "^NSEI",
    "India - Sensex (^BSESN)": "^BSESN",
    "India - Nifty Bank (^NSEBANK)": "^NSEBANK",
    # China / Hong Kong
    "China - Shanghai Composite (^SSEC)": "000001.SS",
    "China - CSI 300 (000300.SS)": "000300.SS",
    "China Large-Cap (FXI)": "FXI",
    "Hong Kong - Hang Seng (^HSI)": "^HSI",
    # Japan
    "Japan - Nikkei 225 (^N225)": "^N225",
    "Japan - TOPIX (^TPX)": "1306.T",
    # Europe / UK
    "Euro Stoxx 50 (^STOXX50E)": "^STOXX50E",
    "Germany - DAX (^GDAXI)": "^GDAXI",
    "France - CAC 40 (^FCHI)": "^FCHI",
    "UK - FTSE 100 (^FTSE)": "^FTSE",
    # Other regions / asset classes
    "South Korea - KOSPI (^KS11)": "^KS11",
    "Brazil - Bovespa (^BVSP)": "^BVSP",
    "Canada - TSX (^GSPTSE)": "^GSPTSE",
    "Australia - ASX 200 (^AXJO)": "^AXJO",
    "World ex-US (ACWX)": "ACWX",
    "Emerging Markets (EEM)": "EEM",
    "US Agg Bonds (AGG)": "AGG",
    "Gold (GLD)": "GLD",
}

# Period presets understood by yfinance's `period=` argument (plus "ytd").
PERIODS: Dict[str, str] = {
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "Year to Date": "ytd",
    "1 Year": "1y",
    "2 Years": "2y",
    "3 Years": "3y",
    "5 Years": "5y",
    "Max": "max",
}

# Map yfinance quoteType -> friendly asset class.
_QUOTETYPE_ASSET_CLASS = {
    "EQUITY": "Equity",
    "ETF": "ETF / Fund",
    "MUTUALFUND": "ETF / Fund",
    "CRYPTOCURRENCY": "Crypto",
    "CURRENCY": "Currency / FX",
    "FUTURE": "Commodity / Future",
    "INDEX": "Index",
}


@dataclass
class Holding:
    ticker: str
    weight: float
    sector: str = "Unknown"
    asset_class: str = "Unknown"
    name: str = ""


@dataclass
class AttributionResult:
    holdings: pd.DataFrame                  # per-holding weight, return, contribution, sector, asset_class
    portfolio_return: float
    benchmark_return: float
    active_return: float
    sector_table: pd.DataFrame              # grouped by sector
    asset_class_table: pd.DataFrame         # grouped by asset class
    cumulative: pd.DataFrame                # time series: Portfolio vs Benchmark (indexed to 1.0)
    stats: pd.DataFrame                     # summary statistics table
    brinson: Optional[pd.DataFrame] = None  # optional Brinson-Fachler sector decomposition
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Data download helpers
# ---------------------------------------------------------------------------
def _require_yf():
    if yf is None:
        raise RuntimeError(
            "yfinance is not installed. Run: pip install -r requirements.txt"
        )


def download_prices(tickers: List[str], period: str = "1y",
                    start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """Download adjusted close prices. Returns a DataFrame (cols = tickers)."""
    _require_yf()
    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    kwargs = dict(progress=False, auto_adjust=True, group_by="column")
    if start:
        data = yf.download(tickers, start=start, end=end, **kwargs)
    else:
        data = yf.download(tickers, period=period, **kwargs)

    # Normalise to a flat DataFrame of close prices.
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            close = data["Close"]
        else:  # group_by ticker fallback
            close = data.xs("Close", axis=1, level=-1)
    else:
        # single ticker -> Series of OHLC columns; pick Close
        close = data[["Close"]] if "Close" in data.columns else data
        close.columns = tickers[:1]
    close = close.dropna(how="all")
    return close


@lru_cache(maxsize=512)
def _ticker_info(ticker: str) -> Tuple[str, str, str]:
    """Return (sector, asset_class, long_name) for a ticker, cached."""
    _require_yf()
    sector, asset_class, name = "Unknown", "Unknown", ticker
    try:
        info = yf.Ticker(ticker).info or {}
        name = info.get("longName") or info.get("shortName") or ticker
        qt = (info.get("quoteType") or "").upper()
        asset_class = _QUOTETYPE_ASSET_CLASS.get(qt, "Other")
        sec = info.get("sector")
        if sec:
            sector = sec
        elif qt in ("ETF", "MUTUALFUND"):
            sector = "Fund / Diversified"
        elif qt == "CRYPTOCURRENCY":
            sector = "Crypto"
        else:
            sector = "Other"
    except Exception:
        pass
    return sector, asset_class, name


def classify_holdings(tickers: List[str]) -> Dict[str, Tuple[str, str, str]]:
    return {t.upper(): _ticker_info(t.upper()) for t in tickers}


# ---------------------------------------------------------------------------
# Core math (no network) -- unit testable
# ---------------------------------------------------------------------------
def total_return_from_prices(prices: pd.Series) -> float:
    prices = prices.dropna()
    if len(prices) < 2 or prices.iloc[0] == 0:
        return float("nan")
    return float(prices.iloc[-1] / prices.iloc[0] - 1.0)


def _annualise(total_ret: float, n_days: int) -> float:
    if n_days <= 0 or np.isnan(total_ret):
        return float("nan")
    years = n_days / 252.0
    if years <= 0:
        return float("nan")
    return float((1.0 + total_ret) ** (1.0 / years) - 1.0)


def _summary_stats(returns: pd.Series, label: str, rf: float = 0.0) -> dict:
    r = returns.dropna()
    if len(r) < 2:
        return {"Series": label}
    total = float((1 + r).prod() - 1)
    ann = _annualise(total, len(r))
    vol = float(r.std() * np.sqrt(252))
    sharpe = float((r.mean() * 252 - rf) / vol) if vol > 0 else float("nan")
    cum = (1 + r).cumprod()
    drawdown = float((cum / cum.cummax() - 1).min())
    return {
        "Series": label,
        "Total Return": total,
        "Annualised (CAGR)": ann,
        "Volatility (ann.)": vol,
        "Sharpe": sharpe,
        "Max Drawdown": drawdown,
    }


def brinson_fachler(port_sector: pd.DataFrame,
                    bench_weights: Dict[str, float],
                    bench_sector_returns: Dict[str, float],
                    benchmark_return: float) -> pd.DataFrame:
    """
    Brinson-Fachler attribution of active return by sector.

    port_sector: DataFrame indexed by sector with columns ['weight', 'return']
    bench_weights: benchmark weight per sector (sums ~1)
    bench_sector_returns: benchmark return per sector
    benchmark_return: total benchmark return R_b
    """
    sectors = sorted(set(port_sector.index) | set(bench_weights))
    rows = []
    for s in sectors:
        wp = float(port_sector["weight"].get(s, 0.0))
        rp = float(port_sector["return"].get(s, 0.0))
        wb = float(bench_weights.get(s, 0.0))
        rb = float(bench_sector_returns.get(s, 0.0))
        allocation = (wp - wb) * (rb - benchmark_return)
        selection = wb * (rp - rb)
        interaction = (wp - wb) * (rp - rb)
        rows.append({
            "Sector": s,
            "Port Weight": wp,
            "Bench Weight": wb,
            "Port Return": rp,
            "Bench Return": rb,
            "Allocation": allocation,
            "Selection": selection,
            "Interaction": interaction,
            "Total Effect": allocation + selection + interaction,
        })
    df = pd.DataFrame(rows).set_index("Sector")
    return df


def run_attribution(tickers: List[str], weights: List[float],
                    benchmark_ticker: str, period: str = "1y",
                    start: Optional[str] = None, end: Optional[str] = None,
                    bench_sector_weights: Optional[Dict[str, float]] = None,
                    ) -> AttributionResult:
    """End-to-end attribution. Downloads data, computes everything."""
    warnings: List[str] = []
    tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not tickers:
        raise ValueError("No tickers supplied.")
    if len(weights) != len(tickers):
        raise ValueError("Number of weights must match number of tickers.")

    w = np.array(weights, dtype=float)
    if w.sum() <= 0:
        raise ValueError("Weights must sum to a positive number.")
    if not np.isclose(w.sum(), 1.0):
        warnings.append(f"Weights summed to {w.sum():.3f}; renormalised to 1.0.")
    w = w / w.sum()

    # --- prices ---
    all_tickers = tickers + [benchmark_ticker.upper()]
    prices = download_prices(all_tickers, period=period, start=start, end=end)
    missing = [t for t in all_tickers if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        warnings.append(f"No data returned for: {', '.join(missing)} (check symbols).")
    prices = prices.ffill().dropna(how="all")

    # --- daily returns aligned ---
    rets = prices.pct_change().dropna(how="all")

    # --- holding total returns + contributions ---
    # Common window over which all available holdings have data, so the
    # buy-and-hold portfolio value series and the contribution sum agree exactly.
    held = [t for t in tickers if t in prices.columns]
    common = prices[held].dropna() if held else pd.DataFrame()

    info = classify_holdings(tickers)
    rows = []
    for tkr, wi in zip(tickers, w):
        sec, ac, name = info.get(tkr, ("Unknown", "Unknown", tkr))
        if tkr in common.columns and len(common) >= 2:
            tr = total_return_from_prices(common[tkr])
        else:
            tr = float("nan")
        rows.append({
            "Ticker": tkr, "Name": name, "Weight": wi, "Return": tr,
            "Contribution": (wi * tr) if not np.isnan(tr) else float("nan"),
            "Sector": sec, "Asset Class": ac,
        })
    holdings_df = pd.DataFrame(rows).set_index("Ticker")

    # --- buy-and-hold portfolio value series (static weights, drifting) ---
    if not common.empty:
        norm = common / common.iloc[0]                 # each holding indexed to 1.0
        w_held = np.array([wi for tkr, wi in zip(tickers, w) if tkr in common.columns])
        port_value = norm.mul(w_held, axis=1).sum(axis=1) / w_held.sum()
    else:
        port_value = pd.Series(dtype=float)
    port_daily = port_value.pct_change().dropna()

    # --- portfolio / benchmark total return ---
    portfolio_return = float(np.nansum(holdings_df["Contribution"].values))
    bench_col = benchmark_ticker.upper()
    benchmark_return = total_return_from_prices(prices[bench_col]) if bench_col in prices else float("nan")
    active_return = portfolio_return - benchmark_return

    # --- group tables ---
    def _group(by: str) -> pd.DataFrame:
        g = holdings_df.groupby(by).agg(
            Weight=("Weight", "sum"),
            Contribution=("Contribution", "sum"),
        )
        g["Group Return"] = g["Contribution"] / g["Weight"].replace(0, np.nan)
        g["% of Port Return"] = g["Contribution"] / portfolio_return if portfolio_return else np.nan
        return g.sort_values("Contribution", ascending=False)

    sector_table = _group("Sector")
    asset_class_table = _group("Asset Class")

    # --- cumulative time series (indexed to 1.0) ---
    bench_daily = rets[bench_col].dropna() if bench_col in rets.columns else pd.Series(dtype=float)
    bench_value = (prices[bench_col] / prices[bench_col].dropna().iloc[0]
                   ) if bench_col in prices and not prices[bench_col].dropna().empty else pd.Series(dtype=float)
    cum = pd.DataFrame({
        "Portfolio": port_value,
        "Benchmark": bench_value,
    }).dropna(how="all")

    # --- summary stats ---
    stats = pd.DataFrame([
        _summary_stats(port_daily, "Portfolio"),
        _summary_stats(bench_daily, "Benchmark"),
    ]).set_index("Series")

    # --- optional Brinson-Fachler decomposition of active return by sector ---
    brinson = None
    if bench_sector_weights:
        ps = sector_table.rename(
            columns={"Group Return": "return", "Weight": "weight"}
        )[["weight", "return"]]
        bench_sector_returns = {s: benchmark_return for s in bench_sector_weights}
        brinson = brinson_fachler(
            ps, bench_sector_weights, bench_sector_returns, benchmark_return
        )

    return AttributionResult(
        holdings=holdings_df,
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        active_return=active_return,
        sector_table=sector_table,
        asset_class_table=asset_class_table,
        cumulative=cum,
        stats=stats,
        brinson=brinson,
        warnings=warnings,
    )
