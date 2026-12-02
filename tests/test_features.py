"""No-look-ahead test for feature building.

The strongest check in the project: if we corrupt every price *after* bar t and
the features at bar t do not change, then bar t's features cannot be using
future data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.features.build import build_feature_table


def _bars(n: int = 40, ticker: str = "0700.HK") -> pd.DataFrame:
    starts = pd.date_range("2026-11-20 01:30", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    close = 300 + np.cumsum(rng.normal(0, 1.5, n))
    return pd.DataFrame({
        "ticker": ticker,
        "exchange": "HKEX",
        "bar_start_utc": starts,
        "bar_end_utc": starts + pd.Timedelta(hours=1),
        "open": close,
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "volume": rng.integers(1000, 5000, n),
    })


def _posts(bars: pd.DataFrame) -> pd.DataFrame:
    """One post inside every bar, already aligned."""
    return pd.DataFrame({
        "ticker": bars["ticker"],
        "source": "lihkg",
        "post_id": [f"p{i}" for i in range(len(bars))],
        "timestamp_utc": bars["bar_start_utc"] + pd.Timedelta(minutes=10),
        "text": ["騰訊"] * len(bars),
        "sentiment": 0.5,
        "position": "long",
        "likes": 4,
        "reposts_or_replies": 1,
        "views": None,
        "author_followers": 100,
        "bar_start_utc": bars["bar_start_utc"],
        "bar_end_utc": bars["bar_end_utc"],
        "is_pending_bar": False,
    })


def test_features_ignore_future_prices():
    cfg = load_config()
    bars = _bars()
    posts = _posts(bars)
    news = pd.DataFrame(columns=["ticker", "published_at", "sentiment"])

    base = build_feature_table(bars, posts, news, cfg)
    assert not base.empty

    cutoff_time = bars["bar_start_utc"].iloc[20]
    corrupted = bars.copy()
    # Multiply every price from bar 20 onwards by 3 - a huge change.
    mask = corrupted["bar_start_utc"] >= cutoff_time
    corrupted.loc[mask, ["open", "high", "low", "close"]] *= 3

    after = build_feature_table(corrupted, posts, news, cfg)

    feature_cols = [c for c in base.columns
                    if c not in ("next_close", "next_ret", "close", "high", "low")]
    # Everything strictly before the corruption must be byte-for-byte identical.
    left = base[base["bar_start_utc"] < cutoff_time][feature_cols].reset_index(drop=True)
    right = after[after["bar_start_utc"] < cutoff_time][feature_cols].reset_index(drop=True)
    assert len(left) > 5
    pd.testing.assert_frame_equal(left, right)


def test_target_is_the_next_bar_return():
    cfg = load_config()
    bars = _bars(20)
    table = build_feature_table(bars, _posts(bars), pd.DataFrame(), cfg)
    assert len(table) > 0
    i = int(bars.index[bars["bar_start_utc"] == table["bar_start_utc"].iloc[0]][0])
    row = table.iloc[0]
    expected = bars["close"].iloc[i + 1] / bars["close"].iloc[i] - 1
    assert abs(float(row["next_ret"]) - expected) < 1e-9
    assert abs(float(row["next_close"]) - float(bars["close"].iloc[i + 1])) < 1e-9


def test_last_bar_has_no_target_and_is_dropped():
    cfg = load_config()
    bars = _bars(10)
    table = build_feature_table(bars, _posts(bars), pd.DataFrame(), cfg)
    assert len(table) > 0
    assert table["next_ret"].notna().all()
