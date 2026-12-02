"""Align social posts (and news) to price bars - the anti-look-ahead core.

Rule implemented here
---------------------
A post is assigned to the bar **in which it was published**. If the post was
published while the market was closed (overnight, weekend, lunch break), it is
assigned to the **next** bar that exists, because that is the first moment a
trader could act on it.

The important guarantee, which the unit tests check:

    for every post,  post_time < bar_end  of its assigned bar

So a feature built from the posts of bar *t* only uses information that existed
before bar *t* closed, and predicting bar *t+1* from bar *t* cannot leak.
"""
from __future__ import annotations

import pandas as pd

BAR_COLUMNS = ["bar_start_utc", "bar_end_utc"]


def assign_posts_to_bars(posts: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Attach ``bar_start_utc`` / ``bar_end_utc`` to each post.

    Parameters
    ----------
    posts : must contain ``timestamp_utc`` (UTC datetimes).
    bars  : must contain ``bar_start_utc`` and ``bar_end_utc`` (UTC datetimes).

    Returns the posts with extra bar columns; posts after the last bar are
    dropped (nothing to predict with yet).
    """
    if posts.empty or bars.empty:
        empty = posts.copy()
        empty["bar_start_utc"] = pd.NaT
        empty["bar_end_utc"] = pd.NaT
        empty["is_pending_bar"] = False
        return empty

    p = posts.copy()
    b = bars[BAR_COLUMNS].drop_duplicates().sort_values("bar_start_utc").reset_index(drop=True)
    p["timestamp_utc"] = pd.to_datetime(p["timestamp_utc"], utc=True)
    b["bar_start_utc"] = pd.to_datetime(b["bar_start_utc"], utc=True)
    b["bar_end_utc"] = pd.to_datetime(b["bar_end_utc"], utc=True)
    b["_next_bar_start"] = b["bar_start_utc"].shift(-1)

    p = p.sort_values("timestamp_utc").reset_index(drop=True)

    # Step 1: the bar that was open at the post time (or the previous one).
    merged = pd.merge_asof(
        p, b,
        left_on="timestamp_utc", right_on="bar_start_utc",
        direction="backward",
    )

    # Step 2: if that bar had already closed, move the post to the next bar.
    closed = merged["bar_end_utc"].notna() & (merged["timestamp_utc"] >= merged["bar_end_utc"])
    merged.loc[closed, "bar_start_utc"] = merged.loc[closed, "_next_bar_start"]
    merged = merged.drop(columns=["_next_bar_start"])

    # Step 3: posts written after the very last bar (typically today, after the
    # close) get a "pending" bar that starts when the last bar closed. They
    # carry no price yet, so they never enter the feature table, but they are
    # still shown in the signal cards as the freshest sentiment.
    bar_length = (b["bar_end_utc"] - b["bar_start_utc"]).iloc[0]
    last_end = b["bar_end_utc"].max()
    pending = merged["bar_start_utc"].isna() & (merged["timestamp_utc"] >= last_end)
    merged.loc[pending, "bar_start_utc"] = last_end
    # Give the pending bar a window wide enough to contain its newest post.
    newest = merged.loc[pending, "timestamp_utc"].max()
    pending_end = last_end + bar_length
    if pd.notna(newest) and newest >= pending_end:
        pending_end = newest + pd.Timedelta(minutes=1)

    # Step 4: posts written before the price history started belong to the first
    # bar (they were available before that bar's close).
    before = merged["bar_start_utc"].isna() & (merged["timestamp_utc"] < b["bar_start_utc"].min())
    merged.loc[before, "bar_start_utc"] = b["bar_start_utc"].min()

    merged["bar_end_utc"] = merged["bar_start_utc"] + bar_length
    merged.loc[pending, "bar_end_utc"] = pending_end
    merged["is_pending_bar"] = pending
    merged = merged[merged["bar_start_utc"].notna()]
    return merged


def assert_no_lookahead(posts_with_bars: pd.DataFrame) -> None:
    """Raise if any post sits at/after its assigned bar's close.

    Used by the pipeline and the unit tests: this is the single most important
    correctness property of the project.
    """
    if posts_with_bars.empty:
        return
    bad = posts_with_bars[
        pd.to_datetime(posts_with_bars["timestamp_utc"], utc=True)
        >= pd.to_datetime(posts_with_bars["bar_end_utc"], utc=True)
    ]
    if not bad.empty:
        raise AssertionError(
            f"{len(bad)} posts assigned to a bar that closed before they were written; "
            f"first offender: {bad.iloc[0][['timestamp_utc', 'bar_end_utc']].to_dict()}"
        )
