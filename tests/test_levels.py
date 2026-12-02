"""Tests for support / resistance levels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.levels import floor_pivots, range_levels, support_resistance, swing_levels


def _bars(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    starts = pd.date_range("2026-11-20 01:30", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({
        "bar_start_utc": starts,
        "bar_end_utc": starts + pd.Timedelta(hours=1),
        "high": close + 1,
        "low": close - 1,
        "close": close,
    })


def test_supports_are_below_and_resistances_above_price():
    bars, daily = _bars(), _bars(10)
    price = float(bars["close"].iloc[-1])
    levels = support_resistance(bars, daily, price)
    assert all(level < price for level in levels["support"])
    assert all(level > price for level in levels["resistance"])


def test_at_most_two_levels_each_side_and_sorted_by_distance():
    bars, daily = _bars(), _bars(10)
    price = float(bars["close"].iloc[-1])
    levels = support_resistance(bars, daily, price, n_each=2)
    assert len(levels["support"]) <= 2
    assert len(levels["resistance"]) <= 2
    # Supports are returned nearest-first (descending), resistances ascending.
    assert levels["support"] == sorted(levels["support"], reverse=True)
    assert levels["resistance"] == sorted(levels["resistance"])


def test_floor_pivots_have_the_classic_ordering():
    daily = pd.DataFrame([{"high": 110.0, "low": 90.0, "close": 100.0}])
    p, r1, s1, r2, s2 = floor_pivots(daily)
    assert s2 < s1 < p < r1 < r2
    assert abs(p - 100.0) < 1e-9


def test_swing_levels_are_within_the_price_range():
    bars = _bars()
    levels = swing_levels(bars, k=3)
    assert levels
    assert all(bars["low"].min() <= v <= bars["high"].max() for v in levels)


def test_range_levels_use_recent_highs_and_lows():
    bars, daily = _bars(), _bars(12)
    levels = range_levels(bars, daily)
    assert float(bars["high"].tail(20).max()) in levels
    assert float(daily["low"].tail(10).min()) in levels


def test_no_levels_for_empty_data():
    empty = pd.DataFrame(columns=["high", "low", "close", "bar_start_utc", "bar_end_utc"])
    levels = support_resistance(empty, empty, 100.0)
    assert levels["support"] == [] and levels["resistance"] == []
