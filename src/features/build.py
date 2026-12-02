"""Build the modelling table: one row per (ticker, hourly bar).

Every feature is computed from data that existed **at the bar's close**, so the
row can be used to predict the *next* bar without leakage:

* price features use the current and past closes only;
* sentiment features come from posts whose timestamp is before this bar closed
  (see ``align.py`` for the proof);
* support/resistance distances use rolling highs/lows up to and including this
  bar's high/low, which are known at its close.

The target is the return of the next bar: ``close[t+1] / close[t] - 1``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.logutil import get_logger
from src.sentiment.aggregate import aggregate_posts
from src.sentiment.scorer import score_text

log = get_logger("features")

# Feature groups. "sentiment" features are dropped for the without-sentiment
# comparison so the two runs differ *only* by sentiment.
PRICE_FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5",
    "vol_5", "vol_10", "volume_change", "hl_range",
    "dist_res_20", "dist_sup_20",
]
SENTIMENT_FEATURES = [
    "sent_1", "sent_lag1", "mentions_1", "mention_change", "bull_ratio",
    "sent_dispersion", "news_sent", "news_count",
]
ALL_FEATURES = PRICE_FEATURES + SENTIMENT_FEATURES


def news_features(news: pd.DataFrame, ticker: str, bar_ends: pd.Series,
                  window_days: int = 3) -> tuple[list[float], list[int]]:
    """Mean news sentiment / article count in the ``window_days`` before each bar close."""
    if news.empty:
        return [0.0] * len(bar_ends), [0] * len(bar_ends)
    sub = news[news["ticker"] == ticker].copy()
    if sub.empty:
        return [0.0] * len(bar_ends), [0] * len(bar_ends)
    sub["published_at"] = pd.to_datetime(sub["published_at"], utc=True, errors="coerce")
    sub = sub.dropna(subset=["published_at"]).sort_values("published_at")
    # Work in integer nanoseconds since the epoch: comparing tz-aware Timestamps
    # with naive datetime64 raises, and this also keeps the loop fast.
    times = sub["published_at"].astype("int64").to_numpy()
    scores = sub["sentiment"].fillna(0.0).to_numpy()
    window_ns = int(window_days * 24 * 3600 * 1_000_000_000)

    means, counts = [], []
    for end in pd.to_datetime(bar_ends, utc=True):
        end_ns = int(pd.Timestamp(end).value)
        start_ns = end_ns - window_ns
        mask = (times >= start_ns) & (times <= end_ns)
        counts.append(int(mask.sum()))
        means.append(float(scores[mask].mean()) if mask.any() else 0.0)
    return means, counts


def build_feature_table(bars: pd.DataFrame, posts_scored: pd.DataFrame,
                        news_scored: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Return the feature table used by every model."""
    frames: list[pd.DataFrame] = []

    sent_bars = aggregate_posts(posts_scored, cfg)

    for ticker, g in bars.groupby("ticker"):
        g = g.sort_values("bar_start_utc").reset_index(drop=True)
        if len(g) < 5:
            log.warning("%s: only %d bars, skipping", ticker, len(g))
            continue

        close = g["close"].astype(float)
        feat = pd.DataFrame({
            "ticker": ticker,
            "exchange": g.get("exchange"),
            "bar_start_utc": g["bar_start_utc"],
            "bar_end_utc": g["bar_end_utc"],
            "close": close,
            "high": g["high"].astype(float),
            "low": g["low"].astype(float),
            "volume": g.get("volume", pd.Series(np.nan, index=g.index)),
        })

        # --- price / volatility features (known at this bar's close) -------
        ret = close.pct_change()
        feat["ret_1"] = ret
        feat["ret_2"] = close.pct_change(2)
        feat["ret_3"] = close.pct_change(3)
        feat["ret_5"] = close.pct_change(5)
        feat["vol_5"] = ret.rolling(5, min_periods=3).std()
        feat["vol_10"] = ret.rolling(10, min_periods=5).std()
        feat["volume_change"] = np.log1p(feat["volume"]).diff()
        feat["hl_range"] = (feat["high"] - feat["low"]) / close
        feat["dist_res_20"] = (feat["high"].rolling(20, min_periods=3).max() - close) / close
        feat["dist_sup_20"] = (close - feat["low"].rolling(20, min_periods=3).min()) / close

        # --- sentiment features (aggregated per bar, then lagged) ----------
        s = sent_bars[sent_bars["ticker"] == ticker]
        feat = feat.merge(
            s[["bar_start_utc", "mentions", "weighted_sentiment", "bull_ratio",
               "sentiment_dispersion"]],
            on="bar_start_utc", how="left",
        )
        feat["mentions_1"] = feat["mentions"].fillna(0.0)
        feat["sent_1"] = feat["weighted_sentiment"].fillna(0.0)
        feat["bull_ratio"] = feat["bull_ratio"].fillna(0.5)
        feat["sent_dispersion"] = feat["sentiment_dispersion"].fillna(0.0)
        # Explicit lag of the sentiment score: the previous bar's opinion.
        feat["sent_lag1"] = feat["sent_1"].shift(1).fillna(0.0)
        mention_base = feat["mentions_1"].rolling(10, min_periods=3).mean()
        feat["mention_change"] = (feat["mentions_1"] - mention_base).fillna(0.0) / (
            mention_base.fillna(0.0) + 1.0)
        feat = feat.drop(columns=["mentions", "weighted_sentiment", "sentiment_dispersion"])

        # --- news features -------------------------------------------------
        news_mean, news_n = news_features(news_scored, ticker, feat["bar_end_utc"])
        feat["news_sent"] = news_mean
        feat["news_count"] = news_n

        # --- target ---------------------------------------------------------
        feat["next_close"] = close.shift(-1)
        feat["next_ret"] = close.shift(-1) / close - 1.0

        frames.append(feat)

    if not frames:
        return pd.DataFrame()

    table = pd.concat(frames, ignore_index=True)
    # Drop rows without a target (the final bar of each ticker) and the first
    # few warm-up rows where lagged returns do not exist yet.
    table = table.dropna(subset=["next_ret", "ret_5", "vol_5"])
    table = table.sort_values(["bar_start_utc", "ticker"]).reset_index(drop=True)
    log.info("feature table: %d rows, %d tickers, %d features",
             len(table), table["ticker"].nunique(), len(ALL_FEATURES))
    return table


def score_news(news: pd.DataFrame, backend: str = "lexicon") -> pd.DataFrame:
    """Add a ``sentiment`` column to the news frame (title + summary)."""
    if news.empty:
        return news.assign(sentiment=[])
    out = news.copy()
    out["sentiment"] = [score_text(t, backend) for t in out["sentiment_text"].fillna("")]
    return out
