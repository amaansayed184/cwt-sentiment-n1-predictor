"""Engagement-weighted sentiment aggregation.

Two ideas matter here:

**Weighting.** A post with 5 likes should not count as much as a post with
5,000. We use ``log1p`` on each engagement signal (likes, replies, views,
author followers), cap each, and combine them into one weight. Log scaling and
a hard cap stop a single viral post from dominating a ticker's score.

**Per-bar aggregation.** Sentiment is aggregated per ticker per hourly bar so
the model sees *when* opinions changed, not just an average over 10 days.
"""
from __future__ import annotations

import math

import pandas as pd

from src.config import Config


def _num(value) -> float:
    """Coerce a possibly-missing engagement field to a non-negative float.

    Careful: pandas turns ``None`` into ``NaN``, and ``NaN`` is truthy, so
    ``value or 0`` would keep the NaN and silently poison every weight.
    """
    if value is None:
        return 0.0
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(v) or math.isinf(v):
        return 0.0
    return max(v, 0.0)


def post_weight(row: dict | pd.Series, cfg: Config) -> float:
    """Engagement weight for one post (>= 0, capped)."""
    s = cfg.sentiment_cfg
    w = 1.0
    w += float(s.get("weight_likes", 1.0)) * math.log1p(_num(row.get("likes")))
    w += float(s.get("weight_replies", 1.0)) * math.log1p(_num(row.get("reposts_or_replies")))
    w += float(s.get("weight_views", 0.15)) * math.log1p(_num(row.get("views")))
    w += float(s.get("weight_followers", 0.5)) * math.log1p(_num(row.get("author_followers")))
    return min(w, float(s.get("max_weight", 12.0)))


def weighted_sentiment(scores: pd.Series, weights: pd.Series) -> float:
    """Weighted mean of sentiment scores; 0 when there is no data."""
    if len(scores) == 0 or float(weights.sum()) == 0:
        return 0.0
    return float((scores * weights).sum() / weights.sum())


def direction_from_score(score: float, cfg: Config) -> str:
    """Map a weighted sentiment score to bullish / bearish / neutral."""
    s = cfg.sentiment_cfg
    if score >= float(s.get("bullish_threshold", 0.15)):
        return "bullish"
    if score <= float(s.get("bearish_threshold", -0.15)):
        return "bearish"
    return "neutral"


def aggregate_posts(posts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Collapse scored posts into one row per (ticker, bar_start_utc).

    ``posts`` must already contain a ``bar_start_utc`` column produced by
    ``src.features.align.assign_posts_to_bars`` and a ``sentiment`` column.
    """
    if posts.empty:
        return pd.DataFrame(columns=[
            "ticker", "bar_start_utc", "mentions", "mean_sentiment",
            "weighted_sentiment", "sentiment_dispersion", "bull_ratio",
            "bear_ratio", "total_weight", "mentions_lihkg", "mentions_naver",
            "mentions_telegram",
        ])

    df = posts.copy()
    df["weight"] = df.apply(lambda r: post_weight(r, cfg), axis=1)
    df["is_bull"] = (df["sentiment"] > 0).astype(int)
    df["is_bear"] = (df["sentiment"] < 0).astype(int)
    df["weighted_score"] = df["sentiment"] * df["weight"]

    grouped = df.groupby(["ticker", "bar_start_utc"], as_index=False).agg(
        mentions=("post_id", "count"),
        mean_sentiment=("sentiment", "mean"),
        sentiment_dispersion=("sentiment", "std"),
        bull_ratio=("is_bull", "mean"),
        bear_ratio=("is_bear", "mean"),
        total_weight=("weight", "sum"),
        weighted_score=("weighted_score", "sum"),
    )
    # Engagement-weighted sentiment = sum(score*weight) / sum(weight).
    # Computed with plain aggregation rather than a per-group lambda so the
    # behaviour is identical across pandas versions.
    grouped["weighted_sentiment"] = (
        grouped["weighted_score"] / grouped["total_weight"].replace(0, pd.NA)
    ).astype(float)
    grouped = grouped.drop(columns=["weighted_score"])

    # Per-source mention counts (wide) so the report can show source mix.
    per_source = (df.pivot_table(index=["ticker", "bar_start_utc"], columns="source",
                                 values="post_id", aggfunc="count", fill_value=0)
                    .add_prefix("mentions_")
                    .reset_index())
    grouped = grouped.merge(per_source, on=["ticker", "bar_start_utc"], how="left")
    grouped["sentiment_dispersion"] = grouped["sentiment_dispersion"].fillna(0.0)
    return grouped
