"""Tests for post -> price-bar alignment (the anti-look-ahead core)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.features.align import assert_no_lookahead, assign_posts_to_bars


def _bars(start: str, n: int, freq: str = "h") -> pd.DataFrame:
    start_ts = pd.Timestamp(start, tz="UTC")
    starts = pd.date_range(start_ts, periods=n, freq=freq)
    return pd.DataFrame({
        "bar_start_utc": starts,
        "bar_end_utc": starts + pd.Timedelta(hours=1),
        "close": range(100, 100 + n),
    })


def _posts(times: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "ticker": ["T"] * len(times),
        "timestamp_utc": pd.to_datetime(times, utc=True),
        "text": ["x"] * len(times),
    })


def test_post_inside_bar_is_assigned_to_that_bar():
    bars = _bars("2026-12-01 01:00", 5)
    posts = _posts(["2026-12-01 01:15", "2026-12-01 01:59"])
    out = assign_posts_to_bars(posts, bars)
    assert len(out) == 2
    assert (pd.to_datetime(out["bar_start_utc"], utc=True)
            == pd.Timestamp("2026-12-01 01:00", tz="UTC")).all()


def test_post_after_close_moves_to_next_bar():
    """A post at 08:30 UTC after the 08:00-09:00 HK close goes to the next bar."""
    bars = pd.DataFrame({
        "bar_start_utc": pd.to_datetime(
            ["2026-12-01 06:30", "2026-12-01 07:30", "2026-12-02 01:30"], utc=True),
        "bar_end_utc": pd.to_datetime(
            ["2026-12-01 07:30", "2026-12-01 08:30", "2026-12-02 02:30"], utc=True),
        "close": [1.0, 2.0, 3.0],
    })
    # Written overnight, after Monday's close and before Tuesday's open.
    posts = _posts(["2026-12-01 20:00"])
    out = assign_posts_to_bars(posts, bars)
    assert out["bar_start_utc"].iloc[0] == pd.Timestamp("2026-12-02 01:30", tz="UTC")


def test_weekend_post_is_assigned_to_monday_bar():
    bars = _bars("2026-11-30 01:30", 4)          # Monday onward
    posts = _posts(["2026-11-28 12:00"])          # Saturday
    out = assign_posts_to_bars(posts, bars)
    assert out["bar_start_utc"].iloc[0] == pd.Timestamp("2026-11-30 01:30", tz="UTC")


def test_post_after_last_bar_gets_pending_bar():
    bars = _bars("2026-12-01 01:00", 3)
    posts = _posts(["2026-12-01 10:00"])         # long after the last close
    out = assign_posts_to_bars(posts, bars)
    assert len(out) == 1
    assert bool(out["is_pending_bar"].iloc[0]) is True
    # It must not pretend to belong to an existing bar.
    assert out["bar_start_utc"].iloc[0] not in set(bars["bar_start_utc"])


def test_no_post_is_ever_at_or_after_its_bar_close():
    bars = _bars("2026-12-01 01:00", 24)
    posts = _posts([f"2026-12-{d:02d} {h:02d}:{m:02d}"
                    for d in (1, 2) for h in range(0, 24, 3) for m in (0, 30)])
    out = assign_posts_to_bars(posts, bars)
    assert_no_lookahead(out)                      # raises on violation
    ts = pd.to_datetime(out["timestamp_utc"], utc=True)
    ends = pd.to_datetime(out["bar_end_utc"], utc=True)
    assert (ts < ends).all()


def test_posts_before_price_history_go_to_the_first_bar():
    """A post older than the first bar was still known before that bar closed."""
    bars = _bars("2026-12-01 01:00", 3)
    posts = _posts(["2026-11-01 01:00"])
    out = assign_posts_to_bars(posts, bars)
    assert len(out) == 1
    assert out["bar_start_utc"].iloc[0] == pd.Timestamp("2026-12-01 01:00", tz="UTC")
    assert_no_lookahead(out)


def test_assert_no_lookahead_detects_a_violation():
    bad = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(["2026-12-01 10:00"], utc=True),
        "bar_end_utc": pd.to_datetime(["2026-12-01 09:00"], utc=True),
    })
    with pytest.raises(AssertionError):
        assert_no_lookahead(bad)
