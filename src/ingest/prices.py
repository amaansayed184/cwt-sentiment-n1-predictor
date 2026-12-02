"""Price ingestion with yfinance (free, no API key).

We pull two datasets per ticker:

* **hourly** bars for the 10-day window - the bars posts are aligned to and the
  bars the n+1 target is defined on;
* **daily** bars for a longer history - used for context, volatility and the
  10-day / 20-day support & resistance levels.

Both are stored in UTC. yfinance returns exchange-local timestamps, so every
row is converted explicitly; a post is then assigned to the bar whose
``bar_start <= post_time < bar_end``.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from src.config import Config
from src.logutil import get_logger

log = get_logger("prices")

BAR_FREQ = {"1h": "1h", "30m": "30m", "1d": "1d"}
BAR_MINUTES = {"1h": 60, "30m": 30, "1d": 1440}


def _flatten(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalise yfinance's MultiIndex columns into a flat frame."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    df = df[keep].dropna(subset=["close"])
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "bar_start_utc"
    df["ticker"] = ticker
    return df.reset_index()


def download_prices(cfg: Config, period_days: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download hourly and daily bars for every configured ticker.

    Returns ``(hourly_df, daily_df)`` with a UTC ``bar_start_utc`` column and a
    ``bar_end_utc`` column. Failures for one ticker are logged and skipped.
    """
    symbols = [t.ticker for ex in cfg.exchanges for t in ex.tickers]
    days = period_days or cfg.lookback_days
    interval = cfg.bar_interval

    hourly_frames, daily_frames = [], []
    for sym in symbols:
        for attempt in (1, 2):
            try:
                raw = yf.download(
                    sym,
                    period=f"{max(days, 7)}d",
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                if raw is None or raw.empty:
                    raise ValueError("empty frame")
                hourly_frames.append(_flatten(raw, sym))
                break
            except Exception as exc:
                log.warning("hourly download %s attempt %d failed: %s", sym, attempt, exc)
                if attempt == 2:
                    log.error("giving up on hourly prices for %s", sym)
                time.sleep(2)

        try:
            raw_d = yf.download(sym, period="6mo", interval="1d", auto_adjust=True,
                                progress=False, threads=False)
            if raw_d is not None and not raw_d.empty:
                daily_frames.append(_flatten(raw_d, sym))
        except Exception as exc:
            log.warning("daily download %s failed: %s", sym, exc)

    hourly = pd.concat(hourly_frames, ignore_index=True) if hourly_frames else pd.DataFrame()
    daily = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()

    for frame, freq in ((hourly, interval), (daily, "1d")):
        if not frame.empty:
            minutes = BAR_MINUTES.get(freq, 60)
            frame["bar_end_utc"] = frame["bar_start_utc"] + pd.Timedelta(minutes=minutes)
            frame["exchange"] = frame["ticker"].str.extract(r"\.(HK|KS)$")[0].map(
                {"HK": "HKEX", "KS": "KRX"})

    log.info("prices: %d hourly bars, %d daily bars for %d symbols",
             len(hourly), len(daily), len(symbols))
    return hourly, daily


def window_start(days: int) -> datetime:
    """UTC timestamp of the start of the observation window."""
    return datetime.now(timezone.utc) - timedelta(days=days)
